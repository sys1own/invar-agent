import json

import pytest
from fastapi.testclient import TestClient

from invar_agent import server
from invar_agent.llm.telemetry import record_llm_call
from invar_agent.research.claims import ClaimSet
from invar_agent.research.epistemic import compile_blueprint_ihcg
from invar_agent.research.planner import generate_plan_with_feasibility
from invar_agent.research.vault import ResearchVaultManager, verify_vault_manifest


def staged_responses(obligation, *, symbol="y", formula="2 * x", value=1.0, bounds=(0.0, 4.0)):
    return iter((
        {"ir_id": "staged_scalar", "archetype": "PARAM_SWEEP", "domain": "MATHEMATICS",
         "symbols": [
             {"name": "x", "role": "CONTROL_PARAM", "initial_or_default": 1.0, "domain": {"lo": 0.0, "hi": 2.0}},
             {"name": symbol, "role": "DERIVED_OBSERVABLE", "initial_or_default": value,
              "domain": {"lo": bounds[0], "hi": bounds[1]}},
         ]},
        {"observables": [{"target": symbol, "expr_text": formula}], "obligations": [obligation],
         "config": {"kind": "param_sweep"}},
    ))


def fake_staged_llm(responses):
    async def complete(messages, max_tokens, tier):
        return json.dumps(next(responses))
    return complete


async def test_real_staged_planner_returns_a_grounded_blueprint():
    quote = "y >= 3"
    question = f"For the model y = 2*x, does {quote} hold?"
    start = question.index(quote)
    replies = staged_responses({
        "id": "target", "lhs_text": "y", "comparator": ">=", "rhs_text": "3",
        "provenance": {"origin": "USER_PROMPT", "span": [start, start + len(quote)],
                       "quote": quote, "thresholds": ["3"]},
    })

    async def interpreter(_prompt):
        return json.dumps({"question_kind": "POLAR", "blueprint": None})

    planned = await generate_plan_with_feasibility(
        question, llm_complete=interpreter, staged_llm_call=fake_staged_llm(replies), fallback=False,
    )
    assert planned["source"] == "llm_staged_sciir"
    graph = compile_blueprint_ihcg(planned["blueprint"])
    assert not graph.claimless and graph.obligations[0].obligation_class == "HYPOTHESIS_TARGET"
    assert graph.obligations[0].provenance.quote == quote


async def test_contradictory_interpreter_claims_refuse_before_staged_synthesis():
    question = "Require P >= 25 MPa and P <= 12 MPa simultaneously."
    records = []
    for idx, (op, value) in enumerate(((">=", "25"), ("<=", "12")), 1):
        quote = f"P {op} {value} MPa"
        start = question.index(quote)
        records.append({"id": f"c{idx}", "subject": "P", "role": "OPERATING_DOMAIN",
                        "modality": "REQUIREMENT", "relation": op, "value": value, "unit": "MPa",
                        "span": {"start": start, "end": start + len(quote), "quote": quote}})
    claim_set = ClaimSet(question_kind="DESIGN", records=records)

    async def interpreter(_prompt):
        return json.dumps({"claim_set": claim_set.model_dump(mode="json"), "blueprint": None})

    result = await generate_plan_with_feasibility(
        question, llm_complete=interpreter, staged_llm_call=fake_staged_llm(iter(())), fallback=False,
    )
    assert result["feasibility"].verdict.value == "REFUSED_IMPOSSIBLE"
    assert len(result["feasibility"].smt_unsat_core_items) == 2
    assert result["blueprint"] is None


def test_planning_internal_fault_persists_scoped_bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_STATE", None)

    async def retrieval(*_args, **_kwargs):
        return [], "", "offline"

    async def unexpected(*_args, **_kwargs):
        record_llm_call(model="offline-test")
        raise NameError("undefined at runtime")

    monkeypatch.setattr("invar_agent.research.search.retrieve_before_sealing", retrieval)
    monkeypatch.setattr(server, "generate_plan_with_feasibility", unexpected)
    with TestClient(server.create_app(workspace_root=tmp_path)) as client:
        response = client.post("/api/v1/research/run", json={"question": "Compute a scalar output", "async_plan": True})
        assert response.status_code == 202
    directory = ResearchVaultManager(tmp_path).run_dir(response.json()["run_uid"])
    manifest = verify_vault_manifest(directory)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["created_at"].endswith("Z")
    assert metadata["failure_reason"] == "INTERNAL_FAULT"
    assert metadata["diagnostics"]["receipt"]["terminal_state"] == "INTERNAL_FAULT"
    assert manifest["epistemic_verdict"] == "INCONCLUSIVE_UNVERIFIED"
    assert manifest["llm_telemetry"] == metadata["llm_telemetry"]
    assert metadata["llm_telemetry"]["total_calls"] == 1
