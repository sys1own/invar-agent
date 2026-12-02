"""Offline replays of the DeepSeek checkpoint."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from invar_agent.research.sciir_blueprint import sciir_to_research_blueprint
from invar_agent.research import meaningfulness as m
from invar_agent.research.blueprint_compiler import compile_and_preflight_blueprint
from invar_agent.research.claim_ledger import (
    extract_claim_ledger,
    reconcile_question_kind,
    verify_claim_fidelity,
)
from invar_agent.research.epistemic import compile_blueprint_ihcg
from invar_agent.research.plan_errors import FormalizationError
from invar_agent.research.formal_evidence import classify_evidence_provenance
from invar_agent.research.state_machine import ResearchStateMachine
from invar_agent.research.uniqueness import (
    CanonicalSignatureEngine,
    find_archived_duplicate,
    load_verified_vault_entries,
)
from invar_agent.research.vault import ResearchVaultManager, write_vault_manifest


def captured(case):
    path = Path(__file__).parent / "fixtures" / "round5" / f"{case}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def staged_provider(capture, seen):
    replies = iter(item for item in capture["responses"] if item["phase"].startswith("sciir_"))

    async def complete(messages, max_tokens, tier):
        item = next(replies)
        assert item["request"]["max_tokens"] == max_tokens
        assert item["request"]["messages"][0]["role"] == messages[0]["role"]
        seen.append((messages, item["phase"]))
        return item["response"]

    return complete




def test_r5_2_unbound_or_zero_divisor_still_blocks():
    ledger = extract_claim_ledger("My claim is y <= 1.05.")
    obligations = [{"expression": "y <= 1.05"}]
    equations = {"y": {"kind": "ALGEBRAIC", "expression": "(x/r)**2 / ((x/r)**2 + 1)"}}
    for constants in ({}, {"r": 0.0}):
        result = verify_claim_fidelity(ledger, obligations, [], {}, equations=equations, locked_constants=constants)
        assert [violation.code for violation in result] == ["NONTRIVIALITY_UNDECIDED"]






@pytest.mark.parametrize(("case", "reply"), [("1", 1), ("3", 3)])
def test_r5_9a_captured_free_mechanism_becomes_control(case, reply):
    replay = captured("r5-9a-checkpoint")[case]
    interpreter = json.loads(replay["responses"][0]["response"])
    pack = json.loads(replay["responses"][reply]["response"])
    parameter, = pack["evidence"]["mechanism_parameters"]
    assert next(s["role"] for s in interpreter["blueprint"]["typed_slots"] if s["symbol"] == parameter) == "DYNAMIC_STATE"
    result = compile_and_preflight_blueprint(
        interpreter["blueprint"], pack, question=replay["prompt"],
        question_kind=interpreter["question_kind"], run_z3_preflight=False,
    )
    assert result.ok, result.diagnostics
    slots = result.compiled_ihcg_pack["evidence"]["slots"]
    assert next(s["role"] for s in slots if s["symbol"] == parameter) == "CONTROL_PARAM"
    assert result.compiled_ihcg_pack["domain"][parameter] == [0.0, 0.5]












@pytest.mark.parametrize("kind", ["COMPUTE", "EXISTENTIAL", "MIXED", "DESIGN"])
def test_r5_4b_rate_at_which_is_boundary_intent(kind):
    assert reconcile_question_kind("Find the decay rate k at which C(100)=2.5.", kind) == "DESIGN"
    assert reconcile_question_kind("Compute C(100) for the given k.", kind) == kind


def test_r5_4b_captured_expanded_predicate_cannot_bind():
    replay = captured("r5-4b-checkpoint")["2"]
    pack = json.loads(replay["responses"][0]["response"])
    evidence = classify_evidence_provenance(replay["prompt"], pack, question_kind="DESIGN")["evidence"]
    assert evidence["claimless"]
    assert all(ob["obligation_class"] == "AUXILIARY" for ob in evidence["obligations"])
    assert evidence["obligations"][0]["provenance"]["quote"] in replay["prompt"]
