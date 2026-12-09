"""Offline end-to-end claims about trajectory query results (mock model): seal, enclosure, gates, verdict."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from invar_agent import _native
from invar_agent.research.epistemic import validate_certificate_artifacts
from invar_agent.research.meaningfulness import meaningfulness_gates, verify_certificate_receipt
from invar_agent.research.plan_errors import FormalizationError
from invar_agent.research.uniqueness import CanonicalSignatureEngine
from tests.fixtures.nl.golden_blueprints import asm, claim, doc, eq, sym
from tests.nl.test_query_execution import _functional, _run

_PREAMBLE = "A cooling excess u starts at 8 and decays at fractional rate g per minute for 5 minutes, {}. "


def _case(statement: str, predicate: str, op: str, body: str = "u", window=("", ""), quantifier="forall_domain",
          ranged: bool = True, scope: str = "window", given: str = "", extra=()):
    document = doc(
        "EXISTENTIAL" if quantifier == "exists_domain" else "UNIVERSAL", "ENGINEERING_CTRL", "Cooling excess.",
        [sym("t", "independent", "min", "0"), sym("u", "state", "1", "8", "0", "9"),
         sym("g", "parameter" if ranged else "constant", "1/min", "0.5", *(("0.2", "0.9") if ranged else ("", ""))), *extra],
        [eq("eq_u", "ode", "d(u)/dt", "-g*u")],
        items=[claim("c1", "HYPOTHESIS_CLAIM", predicate, statement, quantifier, scope)],
        functionals=[_functional("u_q", op, body) | {"window_low": window[0], "window_high": window[1]}],
        ledger=[asm("a1", "g", "nominal rate", "prompt")], indep="t", lo="0", hi="5",
    )
    where = "g from 0.2 to 0.9 per minute" if ranged else "with g = 0.5 per minute"
    return _PREAMBLE.format(where) + given + f"Verify that {statement}.", document


def _area(rate: float) -> float:
    return 8.0 * (1.0 - math.exp(-5.0 * rate)) / rate


def test_a_true_integral_claim_passes_every_gate_on_the_enclosed_flow(tmp_path: Path) -> None:
    state = _run(*_case("for every g the integral of u is below 30", "u_q < 30", "integral"), tmp_path)
    assert state.status == "VERIFIED_DISCOVERY", (state.reason_code, state.meaningfulness_certificate.failure_reason)
    certificate = state.meaningfulness_certificate
    assert all(meaningfulness_gates(certificate).values()) and verify_certificate_receipt(certificate)
    record = certificate.computed_evidence["claim_evaluation"]
    assert record["status"] == "PROVED_ON_DOMAIN" and record["margin"][0] <= 30 - _area(0.2)
    assert state.ihcg.queries["u_q"]["op"] == "integral" and state.ihcg.omega["u_q"] == (0.0, pytest.approx(45.0))
    replayed = validate_certificate_artifacts(
        certificate.model_dump(mode="json"), state.blueprint.unified_module_code, state.blueprint.model_dump(mode="json"))
    assert replayed.computed_evidence == certificate.computed_evidence
    shorter = state.ihcg.model_copy(update={"queries": {"u_q": {**state.ihcg.queries["u_q"], "t_end": "3"}}, "h_ihcg": ""})
    with pytest.raises(ValueError, match="IHCG_SEAL_MISMATCH"):
        shorter.assert_sealed()
    resealed = shorter.model_copy(update={"h_ihcg": _native.py_compute_ihcg_digest(shorter.model_dump_json())})
    signatures = [CanonicalSignatureEngine().compute_cds(g, {}, certificate.epistemic_verdict) for g in (state.ihcg, resealed)]
    assert signatures[0].model_hash != signatures[1].model_hash  # the vault must not take one window for another


def test_an_existential_claim_is_shown_at_an_example_away_from_the_nominal_rate(tmp_path: Path) -> None:
    statement = "there exists a g for which the integral of u exceeds 25"
    state = _run(*_case(statement, "u_q > 25", "integral", quantifier="exists_domain"), tmp_path)
    assert state.status == "VERIFIED_DISCOVERY", (state.reason_code, state.meaningfulness_certificate.failure_reason)
    record = state.meaningfulness_certificate.computed_evidence["claim_evaluation"]
    assert _area(0.5) < 25 < _area(record["witness"]["g"])
    assert all(meaningfulness_gates(state.meaningfulness_certificate).values())


def test_an_existential_claim_is_refuted_only_by_a_complete_cover(tmp_path: Path) -> None:
    statement = "there exists a g for which the integral of u exceeds 35"
    state = _run(*_case(statement, "u_q > 35", "integral", quantifier="exists_domain"), tmp_path)
    assert state.status == "VERIFIED_FALSIFICATION", (state.reason_code, state.meaningfulness_certificate.failure_reason)
    certificate = state.meaningfulness_certificate
    proof = certificate.falsification_certificate
    assert proof.mode == "MODE2B_EXHAUSTIVE_ENCLOSURE" and proof.enclosure_method == "VALIDATED_FLOW_COVER"
    assert _area(0.2) - 35 <= proof.certified_sup_upper_bound < -proof.epsilon_total
    assert all(meaningfulness_gates(certificate).values()) and verify_certificate_receipt(certificate)


def test_a_false_window_claim_is_falsified_at_a_rate_that_breaks_it(tmp_path: Path) -> None:
    statement = "for every g the largest u from minute 2 onward is below 4"
    state = _run(*_case(statement, "u_q < 4", "max", window=("2", "5")), tmp_path)
    assert state.status == "VERIFIED_FALSIFICATION", (state.reason_code, state.meaningfulness_certificate.failure_reason)
    rate = state.meaningfulness_certificate.falsification_certificate.counterexample_theta["g"]
    assert 8.0 * math.exp(-2.0 * rate) > 4.0


def test_a_true_pinned_query_claim_shows_what_was_proven_while_the_gate_stands(tmp_path: Path) -> None:
    state = _run(*_case("the value of 2*u + 1 at 3 minutes is below 6", "u_q < 6", "point", "2*u + 1", ("3", ""),
                        ranged=False, scope="none"), tmp_path)
    assert state.status == "INCONCLUSIVE_UNVERIFIED"
    certificate = state.meaningfulness_certificate
    assert "no declared mechanism" in certificate.failure_reason, certificate.failure_reason
    record = certificate.diagnostics["claim_evaluation"]
    assert record["status"] == "PROVED_ON_DOMAIN"
    assert record["margin"][0] <= 6 - (16 * math.exp(-1.5) + 1) <= record["margin"][1] + 1e-9


def test_a_claim_that_follows_from_a_stated_range_is_still_rejected(tmp_path: Path) -> None:
    case = _case("for every g the integral of u is below 100", "u_q < 100", "integral", given="Take u between 0 and 9. ")
    with pytest.raises(FormalizationError, match="TAUTOLOGICAL_TARGET"):  # 5 minutes of at most 9 is at most 45
        _run(*case, tmp_path)


def test_an_event_that_misses_its_deadline_everywhere_is_recorded_but_not_certified(tmp_path: Path) -> None:
    statement = "for every g the time at which u first falls below 0.01 is under 2 minutes"
    state = _run(*_case(statement, "u_q < 2", "first_time", "u < 0.01", scope="none"), tmp_path)
    assert state.status == "INCONCLUSIVE_UNVERIFIED"
    certificate = state.meaningfulness_certificate
    assert "EVENT_NOT_REACHED_IN_HORIZON" in certificate.failure_reason
    assert certificate.diagnostics["claim_evaluation"]["status"] == "REFUTED"
    assert "unbounded" in state.report


def test_a_constant_that_only_the_query_reads_is_kept_in_the_model(tmp_path: Path) -> None:
    statement = "for every g the time at which u first falls under the floor of 4 is below 2 minutes"
    state = _run(*_case(statement, "u_q < 2", "first_time", "u < floor_level", scope="none",
                        given="The floor is 4. ", extra=(sym("floor_level", "constant", "1", "4"),)), tmp_path)
    assert state.status == "VERIFIED_FALSIFICATION", (state.reason_code, state.meaningfulness_certificate.failure_reason)
    rate = state.meaningfulness_certificate.falsification_certificate.counterexample_theta["g"]
    assert math.log(2.0) / rate > 2.0
    assert "floor_level" in {slot.symbol for slot in state.ihcg.slots}


def _bisect(function, level: float, low: float, high: float) -> float:
    for _ in range(80):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if (function(middle) > level) == (function(low) > level) else (low, middle)
    return low


def _filling_case(level: float):
    """A level fed at a constant inflow s and drained at fractional rate k: a monotone family unlike the decay above."""
    document = doc(
        "UNIVERSAL", "ENGINEERING_CTRL", "Filling level.",
        [sym("t", "independent", "min", "0"), sym("h", "state", "1", "0", "0", "5"), sym("s", "constant", "1/min", "1"),
         sym("k", "parameter", "1/min", "0.5", "0.2", "0.9")],
        [eq("eq_h", "ode", "d(h)/dt", "s - k*h")],
        items=[claim("c1", "HYPOTHESIS_CLAIM", f"h_q >= {level}", f"the final level is at least {level}", "boundary_threshold", "window")],
        functionals=[_functional("h_q", "final", "h") | {"window_low": "", "window_high": ""}],
        ledger=[asm("a1", "k", "nominal rate", "prompt")], indep="t", lo="0", hi="5",
    )
    prompt = ("A level h starts at 0 and is fed at the constant inflow s = 1 per minute and drained at fractional rate k "
              f"per minute for 5 minutes, k from 0.2 to 0.9. Verify that the final level is at least {level}.")
    return prompt, document


@pytest.mark.serial
@pytest.mark.parametrize("name", ["decay_final", "decay_integral", "filling_final"])
def test_an_asserted_boundary_on_a_flow_is_certified_with_its_valid_domain(name: str, tmp_path: Path) -> None:
    if name == "filling_final":
        level, prompt_document = 1.7, _filling_case(1.7)
        truth = _bisect(lambda k: (1.0 - math.exp(-5.0 * k)) / k, level, 0.2, 0.9)
        side = 0  # the claim holds below the boundary
    else:
        op, level = ("final", 1.7) if name == "decay_final" else ("integral", 23.0)
        function = (lambda g: 8.0 * math.exp(-5.0 * g)) if op == "final" else _area
        prompt_document = _case(f"the {op} of u is at most {level}", f"u_q <= {level}", op, quantifier="boundary_threshold")
        truth, side = _bisect(function, level, 0.2, 0.9), 1  # the claim holds above it
    state = _run(*prompt_document, tmp_path)
    certificate = state.meaningfulness_certificate
    assert state.status == "VERIFIED_BOUNDARY_DISCOVERY", (state.reason_code, certificate.failure_reason)
    assert all(meaningfulness_gates(certificate).values()) and verify_certificate_receipt(certificate)
    boundary = certificate.boundary_certificate
    ends = sorted((boundary.valid_witness_theta[boundary.boundary_parameter], boundary.falsified_witness_theta[boundary.boundary_parameter]))
    assert ends[0] <= truth <= ends[1]  # the proven bracket holds the root of the closed form
    safe = certificate.certified_valid_domain[boundary.boundary_parameter]
    assert (truth <= safe[0]) if side else (safe[1] <= truth)  # nothing outside the root is called valid
    assert certificate.domain_compression_bits > 0


@pytest.mark.serial
def test_a_boundary_that_never_flips_in_the_range_is_refused_with_its_reason(tmp_path: Path) -> None:
    state = _run(*_case("the final value of u is at most 7", "u_q <= 7", "final", quantifier="boundary_threshold"), tmp_path)
    assert state.status == "INCONCLUSIVE_UNVERIFIED"  # 8*exp(-5g) stays under 7 on all of [0.2, 0.9]
    assert "OPPOSING_CERTIFIED_WITNESSES_REQUIRED" in state.meaningfulness_certificate.failure_reason
