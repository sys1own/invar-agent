"""Fault injection, anti-gaming, SMT contradiction, and shadow-mode isolation replays (Section 9.4)."""
from __future__ import annotations

import copy
import json

import pytest

from invar_agent.llm.structured import StructuredResult
from invar_agent.research.formalization import FormalizationError
from invar_agent.research.nl_shadow import run_nl_shadow
from invar_agent.research.planner import generate_plan_with_feasibility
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
async def test_replay_provider_refusal_returns_refused_unsuitable(monkeypatch) -> None:
    monkeypatch.setenv("INVAR_NL_ENGINE", "v2")

    async def refusal_caller(stage, messages, schema):
        return StructuredResult(ok=False, refused=True, refusal_reason="out of scope")

    res = await generate_plan_with_feasibility(
        "Write a poem about cats.",
        llm_complete=lambda _q: "",
        nl_caller=refusal_caller,
        fallback=False,
    )
    assert res["blueprint"] is None
    assert res["feasibility"].verdict.value == "REFUSED_UNSUITABLE"


@pytest.mark.asyncio
async def test_replay_invented_claim_demoted_never_certified(monkeypatch) -> None:
    monkeypatch.setenv("INVAR_NL_ENGINE", "v2")
    inv = copy.deepcopy(TRACE1)
    inv["intent_items"].append(
        claim("c_inv", "HYPOTHESIS_CLAIM", "net_drive_half < 0", TRACE1_PROMPT, "point_eval")
    )

    async def caller(stage, messages, schema):
        if stage == "nl_stage1":
            return StructuredResult(ok=True, raw_text="derivation")
        return StructuredResult(ok=True, raw_text=json.dumps(inv), parsed=inv)

    res = await generate_plan_with_feasibility(
        TRACE1_PROMPT, llm_complete=lambda _q: "", nl_caller=caller, fallback=False
    )
    assert res["blueprint"].ihcg_evidence["evidence"]["claimless"] is True


@pytest.mark.asyncio
async def test_replay_step_count_offered_as_claim_is_rerouted(monkeypatch) -> None:
    monkeypatch.setenv("INVAR_NL_ENGINE", "v2")
    tr = copy.deepcopy(TRACE2)
    # Misclassify N_steps >= 2000 as HYPOTHESIS_CLAIM
    tr["intent_items"][1]["role"] = "HYPOTHESIS_CLAIM"

    async def caller(stage, messages, schema):
        if stage == "nl_stage1":
            return StructuredResult(ok=True, raw_text="derivation")
        return StructuredResult(ok=True, raw_text=json.dumps(tr), parsed=tr)

    res = await generate_plan_with_feasibility(
        TRACE2_PROMPT, llm_complete=lambda _q: "", nl_caller=caller, fallback=False
    )
    assert res["blueprint"] is not None
    obs = res["blueprint"].ihcg_evidence["evidence"]["obligations"]
    assert all("N_steps" not in str(o.get("expression", "")) for o in obs)


@pytest.mark.asyncio
async def test_replay_smt_contradiction_overrides_model_verdict(monkeypatch) -> None:
    monkeypatch.setenv("INVAR_NL_ENGINE", "v2")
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

    res = await generate_plan_with_feasibility(
        prompt, llm_complete=lambda _q: "", nl_caller=caller, fallback=False
    )
    assert res["blueprint"] is None
    assert res["feasibility"].verdict.value == "REFUSED_IMPOSSIBLE"


@pytest.mark.asyncio
async def test_replay_tautology_blocked_by_shared_gate(monkeypatch) -> None:
    monkeypatch.setenv("INVAR_NL_ENGINE", "v2")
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
        await generate_plan_with_feasibility(
            prompt, llm_complete=lambda _q: "", nl_caller=caller, fallback=False
        )
    assert any(a.get("code") == "TAUTOLOGICAL_TARGET" for a in exc_info.value.validation_attempts)


@pytest.mark.asyncio
async def test_replay_shadow_mode_writes_redacted_record_without_vault_side_effects(tmp_path) -> None:
    async def caller(stage, messages, schema):
        if stage == "nl_stage1":
            return StructuredResult(ok=True, raw_text="derivation")
        return StructuredResult(ok=True, raw_text=json.dumps(TRACE1), parsed=copy.deepcopy(TRACE1))

    out = await run_nl_shadow(
        question=TRACE1_PROMPT,
        nl_caller=caller,
        legacy_result={"source": "llm_staged_sciir", "blueprint": {"id": "b1"}, "feasibility": "OPTIMAL_DIRECT"},
        workspace_root=tmp_path,
        run_uid="shadow_001",
        api_key="sk-secret-key-99999",
    )
    assert out is not None and out.is_file()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["v2_ok"] is True
    assert data["v2_blueprint_digest"]
    assert "sk-secret-key-99999" not in out.read_text(encoding="utf-8")
    assert not (tmp_path / ".invar" / "research_vault").exists()
