"""Layer DAG enforcement test (C14 / Section 3.2)."""
from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "invar_agent"

IR_LEAF_MODULES = (
    "units",
    "unit_algebra",
    "constants",
    "forcing",
    "provenance",
    "expr_ast",
    "function_registry",
    "schema",
    "ihcg_bridge",
    "typechecker",
    "state_family",
    "json_recovery",
)

FORBIDDEN_FOR_IR_LEAVES = ("invar_agent.research", "invar_agent.healing", "invar_agent.builder", "invar_agent.server")
FORBIDDEN_FOR_LLM = ("invar_agent.ir", "invar_agent.nl")
FORBIDDEN_FOR_NL = ("invar_agent.research", "invar_agent.builder", "invar_agent.healing", "invar_agent.server", "invar_agent.runtime")


def _top_level_imports(py_path: Path) -> list[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    found: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0:
                # Resolve relative import
                rel_parts = list(py_path.relative_to(REPO_ROOT).parts[:-node.level])
                if mod:
                    rel_parts.extend(mod.split("."))
                found.append(".".join(rel_parts))
            else:
                found.append(mod)
    return found


@pytest.mark.parametrize("leaf", ["invar_agent.ir.units", "invar_agent.ir.schema", "invar_agent.ir.unit_algebra", "invar_agent.ir.provenance"])
def test_fresh_interpreter_ir_leaf_loads_no_upper_layers(leaf: str) -> None:
    code = (
        f"import sys, importlib; importlib.import_module({leaf!r}); "
        "bad = [m for m in sys.modules if m.startswith(('invar_agent.research', 'invar_agent.healing', 'invar_agent.builder'))]; "
        "assert not bad, f'Forbidden modules loaded: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Import DAG violation for {leaf}:\n{proc.stderr}"


def test_ir_leaf_modules_have_no_forbidden_top_level_imports() -> None:
    for mod in IR_LEAF_MODULES:
        path = PKG_ROOT / "ir" / f"{mod}.py"
        if not path.exists():
            continue
        for imp in _top_level_imports(path):
            for bad in FORBIDDEN_FOR_IR_LEAVES:
                assert not (imp == bad or imp.startswith(bad + ".")), (
                    f"{path.name} has forbidden top-level import {imp!r}"
                )


def test_llm_layer_imports_no_ir_or_nl() -> None:
    llm_dir = PKG_ROOT / "llm"
    for path in sorted(llm_dir.glob("*.py")):
        for imp in _top_level_imports(path):
            for bad in FORBIDDEN_FOR_LLM:
                assert not (imp == bad or imp.startswith(bad + ".")), (
                    f"llm/{path.name} has forbidden top-level import {imp!r}"
                )


def test_nl_layer_imports_no_upper_layers_when_present() -> None:
    nl_dir = PKG_ROOT / "nl"
    if not nl_dir.exists():
        return
    for path in sorted(nl_dir.rglob("*.py")):
        for imp in _top_level_imports(path):
            for bad in FORBIDDEN_FOR_NL:
                assert not (imp == bad or imp.startswith(bad + ".")), (
                    f"nl/{path.name} has forbidden top-level import {imp!r}"
                )


def test_no_eval_or_raw_sympify_in_hardened_modules() -> None:
    sf_tree = ast.parse((PKG_ROOT / "ir" / "state_family.py").read_text(encoding="utf-8"))
    for node in ast.walk(sf_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "eval", "ir/state_family.py must not call eval()"

    fid_tree = ast.parse((PKG_ROOT / "research" / "fidelity.py").read_text(encoding="utf-8"))
    for node in ast.walk(fid_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            assert node.func.attr != "sympify", "research/fidelity.py must not call sympify() on strings"
