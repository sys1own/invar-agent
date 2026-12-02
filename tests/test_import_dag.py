"""Strict package import DAG gate (Section 5.2 & 7.3).

Enforces:
1. Every module under `invar_agent/**/*.py` obeys the 7-layer DAG (including lazy
   imports inside functions and string literals passed to `importlib.import_module`).
2. Zero imports resolve to any module in `DELETED_MODULES`.
3. Every `invar_agent.ir.*` and `invar_agent.nl.*` module imports cleanly in a
   fresh Python interpreter without pulling forbidden higher layers.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_ROOT = REPO_ROOT / "invar_agent"

LAYER_MAP: Dict[str, int] = {
    "_native": 0,
    "llm": 0,
    "schemas": 0,
    "config": 0,
    "redact": 0,
    "algorithms": 0,
    "latex_normalizer": 0,
    "ir": 1,
    "nl": 2,
    "runtime": 3,
    "transpiler": 3,
    "uast": 3,
    "compiler": 3,
    "research": 4,
    "builder": 5,
    "server": 6,
    "cli": 6,
    "__main__": 6,
}

# Allowed imported layers per source layer (Section 5.2)
ALLOWED_TARGET_LAYERS: Dict[int, Set[int]] = {
    0: {0},
    1: {0, 1},
    2: {0, 1, 2},
    3: {0, 1, 3},  # runtime/transpiler/uast/compiler never import nl/research/builder
    4: {0, 1, 2, 3, 4},
    5: {0, 1, 2, 3, 4, 5},
    6: {0, 1, 2, 3, 4, 5, 6},
}

DELETED_MODULES: frozenset[str] = frozenset({
    "invar_agent.copilot",
    "invar_agent.core",
    "invar_agent.overlay",
    "invar_agent.sandbox",
    "invar_agent.scheduler",
    "invar_agent.verification",
    "invar_agent.guards",
    "invar_agent.export",
    "invar_agent.context",
    "invar_agent.cache",
    "invar_agent.environment",
    "invar_agent.terminal",
    "invar_agent.healing",
    "invar_agent.orchestrator",
    "invar_agent.contracts",
    "invar_agent.context_compactor",
    "invar_agent.prompts",
    "invar_agent._fallback",
    "invar_agent.nl.engine",
    "invar_agent.research.planner",
    "invar_agent.research.formalization",
    "invar_agent.research.ihcg_derivation",
    "invar_agent.research.nl_shadow",
    "invar_agent.research.functionals",
    "invar_agent.research.literature",
    "invar_agent.ir.staged_synthesizer",
    "invar_agent.ir.prompt_templates",
    "invar_agent.uast.compiler",
    "invar_agent.uast.csel",
    "invar_agent.uast.bridge",
    "invar_agent.uast.healer",
    "invar_agent.transpiler.emitters.rust_emitter",
    "invar_agent.algorithms.math_core",
})


def _module_name_for_path(path: Path) -> str:
    rel = path.relative_to(REPO_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _top_package(mod: str) -> str:
    parts = mod.split(".")
    if len(parts) < 2 or parts[0] != "invar_agent":
        return ""
    return parts[1]


def _resolve_relative(cur_mod: str, is_pkg: bool, level: int, target: str | None) -> str:
    parts = cur_mod.split(".")
    base = parts if is_pkg else parts[:-1]
    up = level - 1
    prefix = base[: len(base) - up] if up > 0 else base
    return ".".join(prefix + ([target] if target else []))


def _collect_imports(path: Path, cur_mod: str) -> List[Tuple[str, int]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    is_pkg = path.name == "__init__.py"
    edges: List[Tuple[str, int]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("invar_agent"):
                    edges.append((alias.name, node.lineno))
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                resolved = _resolve_relative(cur_mod, is_pkg, node.level, node.module)
                if resolved.startswith("invar_agent"):
                    edges.append((resolved, node.lineno))
                    for alias in node.names:
                        if alias.name != "*":
                            edges.append((f"{resolved}.{alias.name}", node.lineno))
            elif node.module and node.module.startswith("invar_agent"):
                edges.append((node.module, node.lineno))
                for alias in node.names:
                    if alias.name != "*":
                        edges.append((f"{node.module}.{alias.name}", node.lineno))
        elif isinstance(node, ast.Call):
            fn = node.func
            is_imp_mod = (
                isinstance(fn, ast.Attribute)
                and fn.attr == "import_module"
                and isinstance(fn.value, ast.Name)
                and fn.value.id == "importlib"
            ) or (isinstance(fn, ast.Name) and fn.id == "import_module")
            if is_imp_mod and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                arg0 = node.args[0].value
                if arg0.startswith("."):
                    base = cur_mod if is_pkg else cur_mod.rsplit(".", 1)[0]
                    resolved = f"{base}.{arg0.lstrip('.')}"
                    edges.append((resolved, node.lineno))
                elif arg0.startswith("invar_agent"):
                    edges.append((arg0, node.lineno))
    return edges


def _all_package_files() -> List[Path]:
    return sorted(p for p in PKG_ROOT.rglob("*.py") if "__pycache__" not in p.parts)


def test_import_dag_no_upward_edges() -> None:
    violations: List[str] = []
    for path in _all_package_files():
        cur_mod = _module_name_for_path(path)
        src_pkg = _top_package(cur_mod)
        if not src_pkg:
            continue  # invar_agent/__init__.py
        assert src_pkg in LAYER_MAP, f"Unmapped top-level package {src_pkg!r} ({cur_mod})"
        src_layer = LAYER_MAP[src_pkg]
        allowed = ALLOWED_TARGET_LAYERS[src_layer]
        for target, lineno in _collect_imports(path, cur_mod):
            tgt_pkg = _top_package(target)
            if not tgt_pkg or tgt_pkg not in LAYER_MAP:
                continue
            tgt_layer = LAYER_MAP[tgt_pkg]
            if tgt_layer not in allowed:
                violations.append(
                    f"{cur_mod}:{lineno} (layer {src_layer}) -> {target} (layer {tgt_layer})"
                )
    assert not violations, "Import DAG layer violations:\n" + "\n".join(violations)


def test_no_imports_of_deleted_modules() -> None:
    violations: List[str] = []
    for path in _all_package_files():
        cur_mod = _module_name_for_path(path)
        for target, lineno in _collect_imports(path, cur_mod):
            for deleted in DELETED_MODULES:
                if target == deleted or target.startswith(deleted + "."):
                    violations.append(f"{cur_mod}:{lineno} imports deleted module {target!r}")
    assert not violations, "Deleted module import violations:\n" + "\n".join(violations)


def _ir_and_nl_modules() -> List[str]:
    mods: List[str] = []
    for sub in ("ir", "nl"):
        for p in sorted((PKG_ROOT / sub).rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            mods.append(_module_name_for_path(p))
    return mods


@pytest.mark.parametrize("mod_name", _ir_and_nl_modules())
def test_ir_and_nl_import_cleanly_in_fresh_interpreter(mod_name: str) -> None:
    forbidden = (
        ("invar_agent.research", "invar_agent.builder", "invar_agent.server", "invar_agent.cli")
        if mod_name.startswith("invar_agent.nl")
        else (
            "invar_agent.nl",
            "invar_agent.research",
            "invar_agent.builder",
            "invar_agent.runtime",
            "invar_agent.server",
            "invar_agent.cli",
        )
    )
    code = (
        f"import importlib, sys; importlib.import_module({mod_name!r}); "
        f"bad = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in {forbidden!r})]; "
        f"assert not bad, f'forbidden modules loaded: {{bad}}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"Fresh import failed for {mod_name}:\n{proc.stderr}\n{proc.stdout}"
