"""Regression locks on captured Stage-2 payloads. They show nothing about unseen prompts."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from invar_agent.nl import compile_blueprint
from invar_agent.nl.normalize import pre_normalize_raw_blueprint

_CAPTURES = sorted((Path(__file__).parents[1] / "fixtures" / "nl" / "replay").glob("*.json"))


def test_captures_are_present() -> None:
    assert len(_CAPTURES) >= 10


@pytest.mark.parametrize("path", _CAPTURES, ids=lambda p: p.stem)
def test_captured_payload_still_compiles(path: Path) -> None:
    case = json.loads(path.read_text(encoding="utf-8"))
    result = compile_blueprint(pre_normalize_raw_blueprint(case["blueprint"]), mode=case["mode"], user_prompt=case["prompt"])
    assert result.ok, result.diagnostics
