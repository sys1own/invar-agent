"""Fault injection, anti-gaming, and SMT contradiction replays."""
from __future__ import annotations

import copy
import json

import pytest

from invar_agent.llm.structured import StructuredResult
from invar_agent.research.plan import plan_research
from invar_agent.research.plan_errors import FormalizationError
from tests.fixtures.nl.golden_blueprints import (
    TRACE1,
    TRACE1_PROMPT,
    TRACE2,
    TRACE2_PROMPT,
    claim,
    doc,
    eq,
    sym,
)


@pytest.mark.asyncio
async def test_replay_provider_refusal_returns_refused_unsuitable() -> None:
    async def refusal_caller(stage, messages, schema):
        return StructuredResult(ok=False, refused=True, refusal_reason="out of scope")

    res = await plan_research(
        "Write a poem about cats.",
        nl_caller=refusal_caller,
    )
    assert res["blueprint"] is None
    assert res["feasibility"].verdict.value == "REFUSED_UNSUITABLE"


@pytest.mark.asyncio
async def test_replay_invented_claim_demoted_never_certified() -> None:
    inv = copy.deepcopy(TRACE1)
    inv["intent_items"].append(
        claim("c_inv", "HYPOTHESIS_CLAIM", "net_drive_half < 0", TRACE1_PROMPT, "point_eval")
    )

    async def caller(stage, messages, schema):
        if stage == "nl_stage1":
            return StructuredResult(ok=True, raw_text="derivation")
        return StructuredResult(ok=True, raw_text=json.dumps(inv), parsed=inv)

    res = await plan_research(TRACE1_PROMPT, nl_caller=caller)
    assert res["blueprint"].ihcg_evidence["evidence"]["claimless"] is True


@pytest.mark.asyncio
async def test_replay_step_count_offered_as_claim_is_rerouted() -> None:
    tr = copy.deepcopy(TRACE2)
    # Misclassify N_steps >= 2000 as HYPOTHESIS_CLAIM
    tr["intent_items"][1]["role"] = "HYPOTHESIS_CLAIM"

    async def caller(stage, messages, schema):
        if stage == "nl_stage1":
            return StructuredResult(ok=True, raw_text="derivation")
        return StructuredResult(ok=True, raw_text=json.dumps(tr), parsed=tr)

    res = await plan_research(TRACE2_PROMPT, nl_caller=caller)
    assert res["blueprint"] is not None
    obs = res["blueprint"].ihcg_evidence["evidence"]["obligations"]
    assert all("N_steps" not in str(o.get("expression", "")) for o in obs)


@pytest.mark.asyncio
async def test_replay_smt_contradiction_overrides_model_verdict() -> None:
    prompt = "Require x >= 10 and x <= 2. Compute y = x."
    bp_contra = doc(
        "COMPUTE", "PHYSICS_THERMO", "Contradictory bounds.",
        [sym("x", "constant", "1", "5"), sym("y", "output_metric", "1", prov="derived")],
        [eq("eq_y", "algebraic_explicit", "y", "x")],
        items=[
            claim("c1", "OPERATING_DOMAIN", "x >= 10", "x >= 10"),
            claim("c2", "OPERATING_DOMAIN", "x <= 2", "x <= 2"),
        ],
    )

    async def caller(stage, messages, schema):
        if stage == "nl_stage1":
            return StructuredResult(ok=True, raw_text="derivation")
        return StructuredResult(ok=True, raw_text=json.dumps(bp_contra), parsed=bp_contra)

    res = await plan_research(prompt, nl_caller=caller)
    assert res["blueprint"] is None
    assert res["feasibility"].verdict.value == "REFUSED_IMPOSSIBLE"


@pytest.mark.asyncio
async def test_replay_tautology_blocked_by_shared_gate() -> None:
    prompt = "Given x = 5.0, claim: x >= 2.0."
    bp_taut = doc(
        "UNIVERSAL", "PHYSICS_THERMO", "Tautological constant claim.",
        [sym("x", "constant", "1", "5.0"), sym("y", "output_metric", "1", prov="derived")],
        [eq("eq_y", "algebraic_explicit", "y", "x * 2.0")],
        items=[claim("c1", "HYPOTHESIS_CLAIM", "x >= 2.0", "claim: x >= 2.0", "point_eval")],
    )

    async def caller(stage, messages, schema):
        if stage == "nl_stage1":
            return StructuredResult(ok=True, raw_text="derivation")
        return StructuredResult(ok=True, raw_text=json.dumps(bp_taut), parsed=bp_taut)

    with pytest.raises(FormalizationError) as exc_info:
        await plan_research(prompt, nl_caller=caller)
    assert any(a.get("code") == "TAUTOLOGICAL_TARGET" for a in exc_info.value.validation_attempts)
