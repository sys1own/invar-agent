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
CURRENT_SPRINT = 1

# Public symbols temporarily allowed to await wiring in a later sprint:
# { "relative/module.py:SymbolName": target_sprint }
# Must be empty after Sprint 3.
PENDING: dict[str, int] = {
    # Sprint 2: Research orchestrator & frontend
    "nl/__init__.py:CompileResult": 2,
    "nl/__init__.py:compile_blueprint": 2,
    "nl/contracts.py:CompilerDiagnosticSlice": 2,
    "nl/contracts.py:BlueprintPatch": 2,
    "nl/contracts.py:PatchOp": 2,
    "nl/contracts.py:to_portable_wire_schema": 2,
    "nl/contracts.py:IntentAxis": 2,
    "nl/contracts.py:IntentFamily": 2,
    "nl/contracts.py:IntentPool": 2,
    "nl/contracts.py:IntentAnalysis": 2,
    "nl/contracts.py:BuilderIntentOverlay": 2,
    "nl/contracts.py:disabled_overlay": 2,
    "nl/engine.py:resolve_engine": 2,
    "nl/repair.py:FingerprintBreaker": 2,
    "nl/repair.py:PatchApplyResult": 2,
    "nl/repair.py:apply_blueprint_patch": 2,
    "nl/repair.py:build_diagnostic_slice": 2,
    "nl/repair.py:compute_diagnostic_fingerprint": 2,
    # Sprint 3: Builder adapter
    "nl/builder_payload.py:BuilderSymbolPayload": 3,
    "nl/builder_payload.py:BuilderEquationPayload": 3,
    "nl/builder_payload.py:BuilderRootBracket": 3,
}

# Modules created by this plan whose public symbols must be wired in production.
TRACKED_MODULES: tuple[str, ...] = (
    "ir/forcing.py",
    "ir/constants.py",
    "ir/provenance.py",
    "ir/unit_algebra.py",
    "nl/__init__.py",
    "nl/contracts.py",
    "nl/engine.py",
    "nl/expressions.py",
    "nl/normalize.py",
    "nl/structure.py",
    "nl/fidelity.py",
    "nl/lower_sciir.py",
    "nl/builder_payload.py",
    "nl/repair.py",
)


def _public_symbols(py_path: Path) -> list[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    names: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not node.name.startswith("_"):
                names.append(node.name)
    return names


def _index_production_identifiers() -> dict[Path, set[str]]:
    per_file: dict[Path, set[str]] = {}
    for path in PKG_ROOT.rglob("*.py"):
        ids: set[str] = set()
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
        per_file[path.resolve()] = ids
    return per_file


def test_pending_entries_not_overdue() -> None:
    overdue = [k for k, sprint in PENDING.items() if sprint <= CURRENT_SPRINT]
    assert not overdue, f"Overdue PENDING wiring entries for sprint {CURRENT_SPRINT}: {overdue}"


def test_all_tracked_public_symbols_have_production_callers() -> None:
    index = _index_production_identifiers()
    unwired: list[str] = []
    for rel in TRACKED_MODULES:
        path = (PKG_ROOT / rel).resolve()
        if not path.exists():
            continue
        prod_ids: set[str] = set()
        for p, ids in index.items():
            if p != path:
                prod_ids.update(ids)
        for sym in _public_symbols(path):
            key = f"{rel}:{sym}"
            if key in PENDING:
                continue
            if sym not in prod_ids:
                unwired.append(key)
    assert not unwired, f"Public symbols with no production caller in invar_agent/: {unwired}"


def test_nl_has_no_eval_or_raw_sympify() -> None:
    nl_dir = PKG_ROOT / "nl"
    for path in sorted(nl_dir.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    assert node.func.id != "eval", f"{path.name} must not call eval()"
                elif isinstance(node.func, ast.Attribute):
                    assert node.func.attr != "sympify", f"{path.name} must not call sympify()"
