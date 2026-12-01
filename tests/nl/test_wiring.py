"""Static production-wiring guard (Section 8).

Fails if any public function or class created by the NL Compiler plan has no
production caller in `invar_agent/` outside its own module.
"""
from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "invar_agent"

# Current completed sprint milestone; updated as each sprint closes.
CURRENT_SPRINT = 0

# Public symbols temporarily allowed to await wiring in a later sprint:
# { "relative/module.py:SymbolName": target_sprint }
# Must be empty after Sprint 3.
PENDING: dict[str, int] = {
    "ir/constants.py:NL_AUTOBIND_CONSTANTS": 1,
    "ir/unit_algebra.py:UnitAlgebraError": 1,
    "ir/unit_algebra.py:NodeUnit": 1,
    "ir/unit_algebra.py:ScaleConversion": 1,
    "ir/unit_algebra.py:UnitRewriteResult": 1,
    "ir/unit_algebra.py:parse_unit_checked": 1,
    "ir/unit_algebra.py:build_symbol_unit_map": 1,
    "ir/unit_algebra.py:rewrite_expression_units": 1,
}

# Modules created by this plan whose public symbols must be wired in production.
TRACKED_MODULES: tuple[str, ...] = (
    "ir/forcing.py",
    "ir/constants.py",
    "ir/provenance.py",
    "ir/unit_algebra.py",
)


def _public_symbols(py_path: Path) -> list[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    names: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not node.name.startswith("_"):
                names.append(node.name)
    return names


def _all_production_identifiers(exclude_path: Path) -> set[str]:
    ids: set[str] = set()
    for path in PKG_ROOT.rglob("*.py"):
        if path.resolve() == exclude_path.resolve():
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                ids.add(node.id)
            elif isinstance(node, ast.Attribute):
                ids.add(node.attr)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    ids.add(alias.name)
    return ids


def test_pending_entries_not_overdue() -> None:
    overdue = [k for k, sprint in PENDING.items() if sprint <= CURRENT_SPRINT]
    assert not overdue, f"Overdue PENDING wiring entries for sprint {CURRENT_SPRINT}: {overdue}"


def test_all_tracked_public_symbols_have_production_callers() -> None:
    unwired: list[str] = []
    for rel in TRACKED_MODULES:
        path = PKG_ROOT / rel
        if not path.exists():
            continue
        prod_ids = _all_production_identifiers(path)
        for sym in _public_symbols(path):
            key = f"{rel}:{sym}"
            if key in PENDING:
                continue
            if sym not in prod_ids:
                unwired.append(key)
    assert not unwired, f"Public symbols with no production caller in invar_agent/: {unwired}"
