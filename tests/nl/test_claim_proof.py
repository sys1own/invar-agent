"""A claim the enclosure proved on its stated domain: when it is promoted, what it asserts, and what it never outranks."""
from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

from invar_agent.research.claim_proof import NO_MECHANISM_REASONS, refusal_reason
from invar_agent.research.claims import verify_claim_proof_certificate
from invar_agent.research.epistemic import parse_run_certificate
from invar_agent.research.vault import ResearchVaultManager
from invar_agent.research.uniqueness import load_verified_vault_entries
from tests.nl.test_claim_cover import _rotation
from tests.nl.test_query_execution import _run

_PROVED = {"quantifier": "FORALL", "engine": "validated_flow", "status": "PROVED_ON_DOMAIN", "margin": [0.2, 0.3],
           "domain": {}, "boxes": 1, "calls": 1, "digest": "ab" * 32}


def _state(**changes):
    graph = SimpleNamespace(claimless=False, search=None, quantifier_mode="FORALL")
    fields = dict(ihcg=graph, claim_evaluation=dict(_PROVED), epistemic_verdict="INCONCLUSIVE_UNVERIFIED",
                  meaningfulness_certificate=None, preserved_vs_enforced={}, reason_code=next(iter(NO_MECHANISM_REASONS)))
    return SimpleNamespace(**{**fields, **changes})


def test_a_pinned_proof_certificate_round_trips_and_an_edit_breaks_it(tmp_path: Path) -> None:
    state = _run(*_rotation("the final x_q is below 0.5", "x_q < 0.5", ranged=False), tmp_path)
    assert state.status == "PROVED_ON_DOMAIN", state.reason_code
    certificate = state.meaningfulness_certificate
    raw = certificate.model_dump(mode="json")
    assert verify_claim_proof_certificate(parse_run_certificate(raw))
    assert certificate.cover["engine"] == "validated_flow" and certificate.quantifier == "FORALL"
    for edit in ({"margin_lo": raw["margin_lo"] * 2}, {"claim": ["x_q < 5"]}, {"quantifier": "EXISTS"}, {"conditions": ["holds for w = 9"]}):
        with pytest.raises(ValueError, match="receipt mismatch"):
            parse_run_certificate({**copy.deepcopy(raw), **edit})
    # A proof is a bound on the proving side of zero: the same receipt over a margin of zero does not verify as one.
    assert not verify_claim_proof_certificate(certificate.model_copy(update={"margin_lo": 0.0}))


def test_a_false_pinned_claim_is_falsified_and_never_proved(tmp_path: Path) -> None:
    state = _run(*_rotation("the final x_q is above 0.5", "x_q > 0.5", ranged=False), tmp_path)  # x_q(9) = cos(3.6) = -0.8968, so the claim is false
    assert state.status != "PROVED_ON_DOMAIN"
    assert state.status == "VERIFIED_FALSIFICATION", state.reason_code


def test_a_value_the_request_did_not_state_is_a_condition_of_the_proof(tmp_path: Path) -> None:
    prompt, document = _rotation("the final x_q is below 0.5", "x_q < 0.5", ranged=False)
    document["symbols"][3]["provenance"] = "assumed_default"
    state = _run(prompt, document, tmp_path)
    assert state.status == "PROVED_ON_DOMAIN", state.reason_code
    certificate = state.meaningfulness_certificate
    assert [a.provenance for a in certificate.domain if a.name == "w"] == ["assumed"]
    assert any("w = 0.4" in c and "did not state" in c for c in certificate.conditions)
    assert "Conditions of this proof" in state.report


def test_a_proof_is_not_a_vault_entry_that_can_suppress_a_later_discovery(tmp_path: Path) -> None:
    state = _run(*_rotation("the final x_q is below 0.5", "x_q < 0.5", ranged=False), tmp_path)
    assert state.status == "PROVED_ON_DOMAIN"
    vault = ResearchVaultManager(tmp_path)
    assert vault.get_run(state.blueprint.blueprint_id)["meaningfulness_certificate"]["epistemic_verdict"] == "PROVED_ON_DOMAIN"
    assert load_verified_vault_entries(vault) == ()


def test_a_run_that_stopped_for_any_other_reason_is_not_promoted() -> None:
    assert refusal_reason(_state(), {}) is None
    for reason in ("PURITY_VIOLATION", "EXECUTION_VIOLATES_ENVIRONMENT", "EXECUTION_OUTSIDE_OMEGA", "T_CONST_PARAM_WRITE",
                   "NULL_BASELINE_OUTSIDE_DECLARED_DOMAIN", "CONTRACT_AUDIT_FAILED:VACUOUS", None, ""):
        assert refusal_reason(_state(reason_code=reason), {}).startswith("STOP_REASON_NOT_PROMOTABLE"), reason


@pytest.mark.parametrize("record, expected", [
    (None, "NO_PROOF"),
    ({**_PROVED, "status": "UNDECIDED"}, "NO_PROOF"),
    ({**_PROVED, "status": "REFUTED"}, "NO_PROOF"),
    ({**_PROVED, "engine": "grid"}, "NO_PROOF"),
    ({**_PROVED, "margin": [0.0, 0.3]}, "PROOF_MARGIN_NOT_ON_THE_PROVING_SIDE"),  # a tie proves nothing
    ({**_PROVED, "margin": [-0.1, 0.3]}, "PROOF_MARGIN_NOT_ON_THE_PROVING_SIDE"),
    ({**_PROVED, "margin": [None, 0.3]}, "PROOF_MARGIN_NOT_ON_THE_PROVING_SIDE"),
    ({**_PROVED, "digest": ""}, "PROOF_MARGIN_NOT_ON_THE_PROVING_SIDE"),
])
def test_only_a_complete_enclosure_proof_with_a_positive_margin_is_promoted(record, expected) -> None:
    assert refusal_reason(_state(claim_evaluation=record), {}) == expected


def test_a_claimless_run_a_searched_claim_and_a_discovery_are_left_alone() -> None:
    assert refusal_reason(_state(ihcg=SimpleNamespace(claimless=True, search=None, quantifier_mode="FORALL")), {}) == "NO_CLAIM"
    assert refusal_reason(_state(ihcg=SimpleNamespace(claimless=False, search={"level_set": {}}, quantifier_mode="FORALL")), {}) == "CLAIM_SHAPE_NOT_PROVABLE"
    for verdict in ("VERIFIED_DISCOVERY", "VERIFIED_BOUNDARY_DISCOVERY", "VERIFIED_FALSIFICATION"):
        assert refusal_reason(_state(epistemic_verdict=verdict), {}) == "ALREADY_VERIFIED"
    assert refusal_reason(_state(preserved_vs_enforced={"d": SimpleNamespace(passed=False)}), {}) == "PURITY_NOT_PASSED"


def test_an_existential_claim_that_holds_at_the_stated_point_is_proved_there(tmp_path: Path) -> None:
    prompt, document = _rotation("the final x_q is below 0.5 for some w", "x_q < 0.5", ranged=False)
    document["intent_items"][0]["quantifier"] = "exists_domain"
    state = _run(prompt, document, tmp_path)
    assert state.status == "PROVED_ON_DOMAIN", state.reason_code
    certificate = state.meaningfulness_certificate
    assert certificate.quantifier == "EXISTS" and certificate.margin_lo > 0 and verify_claim_proof_certificate(certificate)
    assert "For some value" in state.report


@pytest.mark.parametrize("wording,low,high", [
    ("w = 0.4 per second +/- 50%", "0.2", "0.6"),
    ("w = 0.4 per second, 50% higher or lower", "0.2", "0.6"),
    ("w = 0.4 per second and it varies between 0.1 and 1", "0.1", "1"),
    ("w = 0.4 per second, in the range 0.1 to 1", "0.1", "1"),
    ("w = 0.4 per second, uncertain by a factor of 2", "0.2", "0.8"),
])
def test_a_range_the_request_states_is_never_proved_at_the_nominal_value_alone(wording: str, low: str, high: str, tmp_path: Path) -> None:
    prompt, document = _rotation("for every w the final x_q is below 0.5", "x_q < 0.5", wording=wording)  # true at w = 0.4, false at the top of every range
    document["symbols"][3].update(domain_low=low, domain_high=high)
    state = _run(prompt, document, tmp_path)
    assert state.status == "VERIFIED_FALSIFICATION", (state.status, state.reason_code)


def test_a_range_in_another_sentence_that_no_axis_realizes_refuses_the_proof() -> None:
    state = _state(blueprint=SimpleNamespace(research_prompt="A decay with k = 0.5 per day. The rate may be anywhere between 0.4 and 0.6 per day. Show P is below 10."))
    state.ihcg.obligations = []
    state.claim_evaluation = {**_PROVED, "domain": {}}
    assert refusal_reason(state, {}).startswith("STATED_RANGE_NOT_COVERED")
    state.claim_evaluation = {**_PROVED, "domain": {"k": [0.4, 0.6]}}
    assert refusal_reason(state, {}) is None
    state.blueprint = SimpleNamespace(research_prompt="A decay with k = 0.5 per day over 5 to 10 days. Show P is between 5 and 10.")
    state.ihcg.obligations = [SimpleNamespace(expression="P >= 5 and P <= 10")]  # a range the claim states is the claim, not a domain
    state.claim_evaluation = {**_PROVED, "domain": {}}
    assert refusal_reason(state, {}) is None


def test_a_proof_lists_an_assumed_initial_value_and_a_law_the_request_never_wrote(tmp_path: Path) -> None:
    prompt, document = _rotation("the final x_q is below 0.5", "x_q < 0.5", ranged=False)
    document["symbols"][1]["provenance"] = "assumed_default"
    document["equations"][0]["provenance"] = "derived"
    state = _run(prompt, document, tmp_path)
    assert state.status == "PROVED_ON_DOMAIN", state.reason_code
    conditions = " | ".join(state.meaningfulness_certificate.conditions)
    assert "initial value x = 1" in conditions and "law d(x)/dt = w*y" in conditions


def test_a_value_labelled_stated_that_the_request_never_wrote_is_a_condition() -> None:
    from invar_agent.research.claim_proof import _axes
    intent = {"symbols": [{"name": "k", "role": "parameter", "value_expr": "0.45", "provenance": "user_explicit"}]}
    axes, conditions = _axes({"domain": {}}, intent, "A decay with k = 0.5 per day.")
    assert [a.provenance for a in axes] == ["assumed"] and any("k = 0.45" in c for c in conditions)
    axes, conditions = _axes({"domain": {}}, intent, "A decay with k = 0.45 per day.")
    assert [a.provenance for a in axes] == ["stated"] and not conditions
    axes, _ = _axes({"domain": {}}, {"symbols": [{**intent["symbols"][0], "value_expr": "0.05"}]}, "A decay at 5 percent per day.")
    assert [a.provenance for a in axes] == ["stated"]


def test_a_proof_certificate_is_bound_to_the_module_and_the_blueprint_it_was_proved_for(tmp_path: Path) -> None:
    from invar_agent.research.epistemic import validate_certificate_artifacts
    state = _run(*_rotation("the final x_q is below 0.5", "x_q < 0.5", ranged=False), tmp_path)
    assert state.status == "PROVED_ON_DOMAIN", state.reason_code
    raw = state.meaningfulness_certificate.model_dump(mode="json")
    blueprint = state.blueprint.model_dump(mode="json")
    assert validate_certificate_artifacts(raw, state.blueprint.unified_module_code, blueprint).epistemic_verdict == "PROVED_ON_DOMAIN"
    with pytest.raises(ValueError, match="executable digest mismatch"):
        validate_certificate_artifacts(raw, state.blueprint.unified_module_code + "\n# edited", blueprint)
