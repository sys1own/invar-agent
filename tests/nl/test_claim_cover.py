"""Offline end-to-end universal claims over trajectories (mock model): the cover, the gates, the record."""
from __future__ import annotations

import math

import pytest
from pathlib import Path

from invar_agent.research.claims import verify_claim_proof_certificate
from invar_agent.research.epistemic import validate_certificate_artifacts
from invar_agent.research.meaningfulness import meaningfulness_gates, verify_certificate_receipt
from tests.fixtures.nl.golden_blueprints import asm, claim, doc, eq, sym
from tests.nl.test_query_execution import _functional, _run

_PREAMBLE = "Two coupled signals rotate with dx/dt = w*y and dy/dt = -w*x, starting at x = 1 and y = 0, for 9 s, {}. "


def _rotation(statement: str, predicate: str, op: str = "final", ranged: bool = True,
              wording: str = "w from 0.1 to 1 per second"):
    low, high = ("0.1", "1") if ranged else ("", "")
    document = doc(
        "UNIVERSAL", "ENGINEERING_CTRL", "Rotating pair.",
        [sym("t", "independent", "s", "0"), sym("x", "state", "1", "1", "-2", "2"), sym("y", "state", "1", "0", "-2", "2"),
         sym("w", "parameter" if ranged else "constant", "1/s", "0.4", low, high)],
        [eq("eq_x", "ode", "d(x)/dt", "w*y"), eq("eq_y", "ode", "d(y)/dt", "-w*x")],
        items=[claim("c1", "HYPOTHESIS_CLAIM", predicate, statement, "forall_domain",
                     "at_end" if op == "final" else "always", "1")],
        functionals=[_functional("x_q", op, "x")], ledger=[asm("a1", "w", "nominal rate", "prompt")],
        indep="t", lo="0", hi="9",
    )
    where = wording if ranged else "with w = 0.4 per second"
    return _PREAMBLE.format(where) + f"Verify that {statement}.", document


def test_a_true_claim_over_a_range_passes_every_gate_on_a_complete_cover(tmp_path: Path) -> None:
    state = _run(*_rotation("for every w the final x_q is below 1.5", "x_q < 1.5"), tmp_path)
    assert state.status == "VERIFIED_DISCOVERY", state.reason_code
    certificate = state.meaningfulness_certificate
    assert all(meaningfulness_gates(certificate).values())
    record = certificate.computed_evidence["claim_evaluation"]
    assert record["status"] == "PROVED_ON_DOMAIN" and record["domain"] == {"w": [0.1, 1.0]}
    assert 0.0 < record["margin"][0] <= 0.5 + 1e-12  # the final value reaches 1 at w = 2 pi / 9
    assert verify_certificate_receipt(certificate)
    assert not verify_certificate_receipt(certificate.model_copy(update={"computed_evidence": None}))
    replayed = validate_certificate_artifacts(
        certificate.model_dump(mode="json"), state.blueprint.unified_module_code, state.blueprint.model_dump(mode="json"))
    assert replayed.computed_evidence == certificate.computed_evidence
    assert "### Claim on its declared domain" in state.report and "PROVED_ON_DOMAIN" in state.report


def test_a_switched_off_rate_outside_the_declared_range_is_no_counterexample(tmp_path: Path) -> None:
    # Worded so that no environmental assumption restates the range: the null point w = 0 gives x = 1.
    prompt, document = _rotation("for every w the final x_q is below 0.5", "x_q < 0.5",
                                 wording="where the rate w can be anywhere from 0.3 to 0.4 per second")
    document["symbols"][3].update(domain_low="0.3", domain_high="0.4", value_expr="0.35")
    state = _run(prompt, document, tmp_path)
    assert state.status == "VERIFIED_DISCOVERY", (state.reason_code, state.meaningfulness_certificate.failure_reason)
    assert state.ihcg.environmental_assumptions == ()
    assert state.meaningfulness_certificate.computed_evidence["claim_evaluation"]["status"] == "PROVED_ON_DOMAIN"


def test_a_violation_between_satisfying_ends_is_falsified_at_a_witness(tmp_path: Path) -> None:
    state = _run(*_rotation("for every w the final x_q is below 0.99", "x_q < 0.99"), tmp_path)
    assert state.status == "VERIFIED_FALSIFICATION", state.reason_code
    certificate = state.meaningfulness_certificate
    witness = certificate.falsification_certificate.counterexample_theta["w"]
    assert math.cos(9 * witness) > 0.99 and abs(witness - 2 * math.pi / 9) < 0.016
    assert certificate.computed_evidence["claim_evaluation"]["status"] == "REFUTED"
    assert all(meaningfulness_gates(certificate).values()) and verify_certificate_receipt(certificate)


def test_a_true_pinned_claim_is_proved_without_being_called_a_discovery(tmp_path: Path) -> None:
    state = _run(*_rotation("the final x_q is below 0.5", "x_q < 0.5", ranged=False), tmp_path)
    assert state.status == "PROVED_ON_DOMAIN", state.reason_code
    certificate = state.meaningfulness_certificate
    assert certificate.epistemic_verdict.value == "PROVED_ON_DOMAIN" and verify_claim_proof_certificate(certificate)
    assert certificate.margin_lo <= 0.5 - math.cos(3.6) <= certificate.margin_hi + 1e-12
    assert "Claim Proved on the Stated Domain" in state.report and "makes no claim of novelty or of a mechanism" in state.report


@pytest.mark.parametrize("statement, quantifier, flagged", [
    ("for every w the final x_q is below 1.5", "exists_domain", True),
    ("for some w the final x_q is below 0.5", "forall_domain", True),
    ("for every w the final x_q is below 1.5", "forall_domain", False),
    ("for some w the final x_q is below 0.5", "exists_domain", False),
    ("the final x_q is below 1.5", "forall_domain", False),
])
def test_the_quantifier_must_say_what_the_quoted_sentence_says(statement: str, quantifier: str, flagged: bool) -> None:
    from invar_agent.nl import compile_blueprint
    prompt, document = _rotation(statement, "x_q < 1.5")
    document["intent_items"][0]["quantifier"] = quantifier
    codes = [d.error_code for d in compile_blueprint(document, mode="research", user_prompt=prompt).diagnostics]
    assert ("E_PREDICATE_DRIFT" in codes) is flagged, codes
