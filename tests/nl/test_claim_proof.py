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
