"""Static AST BFS wiring & reachability gate (Section 7.3).

Verifies:
1. Every Python module under `invar_agent/` is reachable via static imports
   (top-level, lazy, or `importlib.import_module` string literals) from the
   production entrypoints `{invar_agent.server, invar_agent.cli}`, except the
   explicitly allow-listed subprocess/oracle modules.
2. `invar_agent.nl.frontend` (`run_frontend`) is reachable from BOTH
   `invar_agent.research.plan` and `invar_agent.builder.ingestion.pipeline`.
"""

from __future__ import annotations

import ast
from collections import deque
from pathlib import Path
from typing import Dict, Set

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_ROOT = REPO_ROOT / "invar_agent"

ENTRY_MODULES: Set[str] = {"invar_agent.server", "invar_agent.cli"}

ALLOWLIST_UNREACHABLE: Set[str] = {
    # Subprocess entrypoints launched by filesystem path
    "invar_agent.runtime._smoke_worker",
    "invar_agent.builder._sandbox",
    # Test-exercised verification oracles
    "invar_agent.research.differential_check",
    # Model fidelity checker: a safety check deliberately kept although no production path calls it yet
    "invar_agent.research.fidelity",
    "invar_agent.compiler",
    "invar_agent.compiler.hole_verifier",
    # Package root / CLI runner
    "invar_agent",
    "invar_agent.__main__",
}


def _module_name(path: Path) -> str:
    rel = path.relative_to(REPO_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve_relative(cur_mod: str, is_pkg: bool, level: int, target: str | None) -> str:
    parts = cur_mod.split(".")
    base = parts if is_pkg else parts[:-1]
    up = level - 1
    prefix = base[: len(base) - up] if up > 0 else base
    return ".".join(prefix + ([target] if target else []))


def _build_import_graph() -> tuple[Set[str], Dict[str, Set[str]]]:
    all_mods: Set[str] = set()
    path_by_mod: Dict[str, Path] = {}
    for p in sorted(PKG_ROOT.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        mod = _module_name(p)
        all_mods.add(mod)
        path_by_mod[mod] = p

    graph: Dict[str, Set[str]] = {m: set() for m in all_mods}

    for cur_mod, path in path_by_mod.items():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        is_pkg = path.name == "__init__.py"
        candidates: Set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    candidates.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level and node.level > 0:
                    base = _resolve_relative(cur_mod, is_pkg, node.level, node.module)
                    candidates.add(base)
                    for alias in node.names:
                        if alias.name != "*":
                            candidates.add(f"{base}.{alias.name}")
                elif node.module:
                    candidates.add(node.module)
                    for alias in node.names:
                        if alias.name != "*":
                            candidates.add(f"{node.module}.{alias.name}")
            elif isinstance(node, ast.Call):
                fn = node.func
                is_imp = (
                    isinstance(fn, ast.Attribute)
                    and fn.attr in ("import_module", "files")
                ) or (isinstance(fn, ast.Name) and fn.id == "import_module")
                if is_imp and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    arg0 = node.args[0].value
                    if arg0.startswith("."):
                        base = cur_mod if is_pkg else cur_mod.rsplit(".", 1)[0]
                        candidates.add(f"{base}.{arg0.lstrip('.')}")
                    else:
                        candidates.add(arg0)

        for cand in candidates:
            if not cand.startswith("invar_agent"):
                continue
            # Also mark ancestor packages as reached (Python imports parent __init__.py)
            cur = cand
            while cur and cur.startswith("invar_agent"):
                if cur in all_mods:
                    graph[cur_mod].add(cur)
                if "." not in cur:
                    break
                cur = cur.rsplit(".", 1)[0]

    return all_mods, graph


def _bfs(graph: Dict[str, Set[str]], roots: Set[str]) -> Set[str]:
    seen: Set[str] = set()
    q = deque(r for r in roots if r in graph)
    while q:
        m = q.popleft()
        if m in seen:
            continue
        seen.add(m)
        for nxt in graph.get(m, ()):
            if nxt not in seen:
                q.append(nxt)
    return seen


def test_all_modules_reachable_from_entrypoints() -> None:
    all_mods, graph = _build_import_graph()
    reached = _bfs(graph, ENTRY_MODULES)
    unreachable = sorted(m for m in all_mods if m not in reached and m not in ALLOWLIST_UNREACHABLE)
    assert not unreachable, (
        "Dead / unwired modules unreachable from server/cli:\n" + "\n".join(unreachable)
    )


def test_nl_frontend_reachable_from_research_and_builder() -> None:
    _all_mods, graph = _build_import_graph()
    from_research = _bfs(graph, {"invar_agent.research.plan"})
    from_builder = _bfs(graph, {"invar_agent.builder.ingestion.pipeline"})
    assert "invar_agent.nl.frontend" in from_research, "nl.frontend not reachable from research.plan"
    assert "invar_agent.nl.frontend" in from_builder, "nl.frontend not reachable from builder.ingestion.pipeline"
