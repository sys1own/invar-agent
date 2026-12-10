"""Structural LOC & FSM integrity gate (Plan Section 1.5 & 9)."""
from __future__ import annotations

from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_ROOT = REPO_ROOT / "invar_agent"

MAX_INVAR_AGENT_PY_LOC = 66_000
MAX_STATE_MACHINE_LOC = 500


def test_invar_agent_python_loc_budget() -> None:
    py_files = [
        p
        for p in sorted(PKG_ROOT.rglob("*.py"))
        if "__pycache__" not in p.parts
    ]
    total_loc = sum(
        len(p.read_text(encoding="utf-8", errors="replace").splitlines())
        for p in py_files
    )
    assert total_loc <= MAX_INVAR_AGENT_PY_LOC, (
        f"invar_agent/ Python LOC budget exceeded: {total_loc} > {MAX_INVAR_AGENT_PY_LOC}"
    )


def test_research_state_machine_loc_and_zero_heal() -> None:
    sm_path = PKG_ROOT / "research" / "state_machine.py"
    text = sm_path.read_text(encoding="utf-8", errors="replace")
    loc = len(text.splitlines())
    heal_hits = re.findall(r"heal", text, flags=re.IGNORECASE)
    assert loc <= MAX_STATE_MACHINE_LOC, (
        f"research/state_machine.py LOC budget exceeded: {loc} > {MAX_STATE_MACHINE_LOC}"
    )
    assert not heal_hits, (
        f"research/state_machine.py must contain 0 'heal' references, found {len(heal_hits)}"
    )
