"""Offline replays of the DeepSeek checkpoint."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from invar_agent.ir.staged_synthesizer import StagedSciIRSynthesizer
from invar_agent.research import meaningfulness as m
from invar_agent.research.claim_ledger import (
    extract_claim_ledger,
    verify_claim_fidelity,
)
from invar_agent.research.epistemic import compile_blueprint_ihcg
from invar_agent.research.formalization import FormalizationError
from invar_agent.research.planner import generate_plan_with_feasibility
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


@pytest.mark.parametrize("reconstructed_compute_kind", [False, True])
async def test_r5_2_captured_divisor_and_explicit_claim(reconstructed_compute_kind):
    capture = captured("r5-2-1")

    async def interpreter(_prompt):
        raw = capture["responses"][0]["response"]
        if not reconstructed_compute_kind:
            return raw
        # The earlier claimless run did not retain its interpreter response.
        return json.dumps({**json.loads(raw), "question_kind": "COMPUTE"})

    with pytest.raises(FormalizationError, match="TAUTOLOGICAL_TARGET") as failure:
        await generate_plan_with_feasibility(
            capture["prompt"], llm_complete=interpreter,
            staged_llm_call=staged_provider(capture, []), fallback=False,
        )
    diagnostics = failure.value.validation_attempts[0]["diagnostics"]
    audit = diagnostics[0]["detail"]["locked_constant_query_audit"]
    assert audit["claim_bounds"]["V_s"] == (5.0, 5.0)


def test_r5_2_unbound_or_zero_divisor_still_blocks():
    ledger = extract_claim_ledger("My claim is y <= 1.05.")
    obligations = [{"expression": "y <= 1.05"}]
    equations = {"y": {"kind": "ALGEBRAIC", "expression": "(x/r)**2 / ((x/r)**2 + 1)"}}
    for constants in ({}, {"r": 0.0}):
        result = verify_claim_fidelity(ledger, obligations, [], {}, equations=equations, locked_constants=constants)
        assert [violation.code for violation in result] == ["NONTRIVIALITY_UNDECIDED"]


async def test_r5_4b_captured_unit_repair_is_attempted_once():
    replay = captured("r5-4b-1")
    seen = []
    staged = await StagedSciIRSynthesizer(staged_provider(replay, seen), check_dimensions=True).synthesize(replay["prompt"])
    repairs = [
        messages for messages, _ in seen
        if "One bounded Pass-1 unit-only repair" in messages[-1]["content"]
    ]
    assert len(repairs) == 1
    assert "DIMENSIONAL_INCONSISTENCY" in repairs[0][-2]["content"]
    assert staged.ok, staged.diagnostics


@pytest.mark.parametrize("case", ["r5-9a-1", "r5-9a-2"])
async def test_r5_9a_captured_threshold_reaches_mode1(tmp_path, case):
    replay = captured(case)

    async def interpreter(_prompt):
        return replay["responses"][0]["response"]

    planned = await generate_plan_with_feasibility(
        replay["prompt"], llm_complete=interpreter,
        staged_llm_call=staged_provider(replay, []), fallback=False,
    )
    assert planned["source"] == "llm_staged_sciir"
    result = await ResearchStateMachine(tmp_path).run(planned["blueprint"])
    assert result.epistemic_verdict == "VERIFIED_FALSIFICATION"
    assert result.meaningfulness_certificate.falsification_certificate.mode == "MODE1_DEDUCTIVE_MUS"


async def test_r5_9b_composite_extremum_requests_repair_before_falling_back():
    replay = captured("r5-9b-1")
    body = json.loads(replay["responses"][2]["response"])
    body["observables"].append({"target": "auxiliary_peak", "expr_text": "abs(v_C)",
                                "semantics": "ASSIGN", "reduction": "TRAJECTORY_MAX"})
    replay["responses"].insert(2, {**replay["responses"][2], "response": json.dumps(body)})
    seen = []
    staged = await StagedSciIRSynthesizer(staged_provider(replay, seen), check_dimensions=True).synthesize(replay["prompt"])
    assert staged.ok, staged.diagnostics
    assert staged.pass2_attempts == 2
    assert "TRAJECTORY_EXPRESSION_UNSUPPORTED" in seen[-1][0][-1]["content"]
    assert staged.sealed.ir.obligations[0].provenance.quote in replay["prompt"]


async def test_r5_9b_shared_capture_reaches_gate7_duplicate(tmp_path):
    replay = captured("r5-9b-shared")
    prior = replay["prior"]
    verdict = m.EpistemicVerdict.VERIFIED_FALSIFICATION
    vault = ResearchVaultManager(tmp_path)
    run_id = prior["certificate"]["run_id"]
    directory = vault.run_dir(run_id)
    directory.mkdir(parents=True)
    for filename, contents in (
        ("blueprint.json", prior["blueprint"]),
        ("meaningfulness_certificate.json", prior["certificate"]),
        ("metadata.json", {"run_id": run_id, "canonical_signature": prior["signature"],
                           "meaningfulness_certificate": prior["certificate"], "status": verdict.value}),
    ):
        (directory / filename).write_text(json.dumps(contents), encoding="utf-8")
    (directory / "report.md").write_text("# Archived trial", encoding="utf-8")
    (directory / "unified_module.py").write_text("", encoding="utf-8")
    write_vault_manifest(directory, run_id=run_id, epistemic_verdict=verdict.value, status=verdict.value)
    entries = load_verified_vault_entries(vault)
    assert [entry.run_id for entry in entries] == [run_id]

    async def interpreter(_prompt):
        return replay["responses"][0]["response"]

    plan = await generate_plan_with_feasibility(
        replay["prompt"], llm_complete=interpreter,
        staged_llm_call=staged_provider(replay, []), fallback=False,
    )
    blueprint = plan["blueprint"]
    graph = compile_blueprint_ihcg(blueprint)
    signature = CanonicalSignatureEngine().compute_cds(graph, {"equation_form": "assignment"}, verdict)
    assert signature.model_hash != prior["signature"]["model_hash"]
    result = await ResearchStateMachine(tmp_path).run(blueprint)
    assert result.epistemic_verdict == "INCONCLUSIVE_UNVERIFIED"
    audit = result.meaningfulness_certificate.uniqueness_audit
    assert not audit.passed
    assert audit.vault_class == "EXACT_ALGEBRAIC_DUPLICATE"
    assert audit.related_run_id == f"@research:{run_id}"

    formal = {"equation_form": "assignment"}
    assert find_archived_duplicate(graph, formal, signature, verdict, vault, ()) is None
    pack = deepcopy(blueprint.ihcg_evidence)
    pack["evidence"]["environmental_assumptions"].append("R >= 0.3")
    restricted = compile_blueprint_ihcg(blueprint.model_copy(update={"ihcg_evidence": pack}))
    restricted_signature = CanonicalSignatureEngine().compute_cds(restricted, formal, verdict)
    assert find_archived_duplicate(restricted, formal, restricted_signature, verdict, vault, entries) is None
    (directory / "blueprint.json").write_text("{}", encoding="utf-8")
    assert find_archived_duplicate(graph, formal, signature, verdict, vault, entries) is None


async def test_r5_4b_captured_boundary_survives_compute_misclassification():
    replay = captured("r5-4b-1")

    async def interpreter(_prompt):
        return replay["responses"][0]["response"]

    planned = await generate_plan_with_feasibility(
        replay["prompt"], llm_complete=interpreter,
        staged_llm_call=staged_provider(replay, []), fallback=False,
    )
    assert planned["source"] == "llm_staged_sciir"
    evidence = planned["blueprint"].ihcg_evidence["evidence"]
    assert evidence["quantifier_mode"] == "BOUNDARY"
    assert not evidence["claimless"]
    assert evidence["forcing_schedule"]["segments"]
