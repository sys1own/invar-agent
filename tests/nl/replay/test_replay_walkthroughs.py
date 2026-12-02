"""Mock-LLM replay tests for Research Walkthroughs 1, 2, 2-repair, and 4."""
from __future__ import annotations

import copy
import json

import pytest

from invar_agent.llm.structured import StructuredResult
from invar_agent.research.plan import plan_research
from invar_agent.research.plan_errors import FormalizationError
from invar_agent.research.state_machine import ResearchStateMachine
from invar_agent.schemas.research import ResearchBlueprint
from tests.fixtures.nl.golden_blueprints import (
    REPAIR_PATCH,
    TRACE1,
    TRACE1_PROMPT,
    TRACE2,
    TRACE2_PROMPT,
    TRACE4,
    TRACE4_PROMPT,
)


def _make_mock_caller(stage2_payload: dict, *, repair_payload: dict | None = None):
    calls: list[str] = []

    async def _caller(stage: str, messages: list[dict[str, str]], schema: dict | None) -> StructuredResult:
        calls.append(stage)
        if stage == "nl_stage1":
            return StructuredResult(ok=True, raw_text="## 1. Problem Summary\nMock derivation.", tier_used="FREE_MARKDOWN")
        if stage in ("nl_stage2", "nl_stage2_reask"):
            return StructuredResult(
                ok=True,
                raw_text=json.dumps(stage2_payload),
                parsed=copy.deepcopy(stage2_payload),
                tier_used="A_STRICT_SCHEMA",
            )
        if stage.startswith("nl_repair") and repair_payload is not None:
            return StructuredResult(
                ok=True,
                raw_text=json.dumps(repair_payload),
                parsed=copy.deepcopy(repair_payload),
                tier_used="A_STRICT_SCHEMA",
            )
        return StructuredResult(ok=False, error="unexpected stage")

    return _caller, calls


@pytest.mark.asyncio
async def test_replay_trace1_casual_bioenergetics_claimless_and_no_shbt() -> None:
    caller, calls = _make_mock_caller(TRACE1)
    res = await plan_research(TRACE1_PROMPT, nl_caller=caller)
    assert res["source"] == "llm_nl_v2"
    assert res["blueprint"] is not None
    ev = res["blueprint"].ihcg_evidence["evidence"]
    assert ev.get("claimless") is True
    assert not getattr(res["blueprint"], "shbt_federation_enabled", False)
    assert calls == ["nl_stage1", "nl_stage2"]


@pytest.mark.asyncio
async def test_replay_trace2_piecewise_adenylate_reaches_verified_falsification_heal_zero(
    tmp_path,
) -> None:
    caller, _ = _make_mock_caller(TRACE2)
    plan = await plan_research(TRACE2_PROMPT, nl_caller=caller)
    assert plan["source"] == "llm_nl_v2"
    assert plan["blueprint"] is not None
    assert plan["compile_repair_count"] == 0

    bp = ResearchBlueprint.model_validate(plan["blueprint"])
    machine = ResearchStateMachine(tmp_path / "scratch", workspace_root=tmp_path, nl_caller=caller)
    state = await machine.run(bp)
    assert state.epistemic_verdict == "VERIFIED_FALSIFICATION", (
        f"Expected VERIFIED_FALSIFICATION, got {state.epistemic_verdict} (status={state.status})"
    )


@pytest.mark.asyncio
async def test_replay_trace2_repair_and_dropped_branch_rejection() -> None:
    broken = copy.deepcopy(TRACE2)
    for s in broken["symbols"]:
        if s["name"] == "u":
            s["unit"] = "mM"
    caller_rep, calls_rep = _make_mock_caller(broken, repair_payload=REPAIR_PATCH)
    res = await plan_research(TRACE2_PROMPT, nl_caller=caller_rep)
    assert res["source"] == "llm_nl_v2"
    assert res["compile_repair_count"] == 1
    assert "nl_repair_1" in calls_rep

    dropped = copy.deepcopy(TRACE2)
    dropped["equations"] = [e for e in dropped["equations"] if e["id"] != "eq_u2"]
    caller_drop, _ = _make_mock_caller(dropped)
    with pytest.raises(FormalizationError):
        await plan_research(TRACE2_PROMPT, nl_caller=caller_drop)


@pytest.mark.asyncio
async def test_replay_trace4_de_sitter_claimless_and_no_shbt() -> None:
    caller, _ = _make_mock_caller(TRACE4)
    res = await plan_research(TRACE4_PROMPT, nl_caller=caller)
    assert res["source"] == "llm_nl_v2"
    assert res["blueprint"] is not None
    ev = res["blueprint"].ihcg_evidence["evidence"]
    assert ev.get("claimless") is True
    assert not getattr(res["blueprint"], "shbt_federation_enabled", False)
