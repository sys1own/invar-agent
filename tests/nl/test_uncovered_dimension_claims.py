"""Offline end-to-end claims whose mass appears only in quantities that may be zero (mock model)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from tests.fixtures.nl.golden_blueprints import asm, claim, doc, eq, sym
from tests.nl.test_query_execution import _functional, _run


def _case(symbols, equations, quote, predicate, target, unit, horizon):
    document = doc(
        "UNIVERSAL", "ENGINEERING_CTRL", "Washout of a dissolved load.",
        [sym("t", "independent", "min", "0"), *symbols], equations,
        items=[claim("c1", "HYPOTHESIS_CLAIM", predicate, quote, "forall_domain", "at_end", unit)],
        functionals=[_functional("end_load", "final", target)],
        ledger=[asm("a1", equations[0]["id"], "perfectly mixed vessel", "implicit in the stated balance")],
        indep="t", lo="0", hi=horizon,
    )
    return document


def _two_cells():
    quote = "for every transfer rate r from 0.1 to 3 per minute the load v after 5 minutes is less than 3 g"
    prompt = ("Dye passes between two cells with du/dt = -r*u and dv/dt = r*u - s*v, where u starts at 35 g, v starts at 0 g "
              f"and s = 0.8 per minute. Verify that {quote}.")
    document = _case(
        [sym("u", "state", "g", "35", "0", "35", pos="nonnegative"), sym("v", "state", "g", "0", "0", "", pos="nonnegative"),
         sym("r", "parameter", "1/min", "0.3", "0.1", "3", pos="positive"), sym("s", "parameter", "1/min", "0.8", pos="positive")],
        [eq("eq_u", "ode", "d(u)/dt", "-r*u"), eq("eq_v", "ode", "d(v)/dt", "r*u - s*v")],
        quote, "end_load < 3", "v", "g", "5",
    )
    return prompt, document, 0.3 * 35.0 / 0.5 * (math.exp(-1.5) - math.exp(-4.0))


def _drum():
    quote = "for every flow F from 2 to 12 L/min the salt n after 20 minutes is less than 2 g"
    prompt = f"A drum of volume W = 150 L holds salt n, starting at 7 g, with dn/dt = -(F/W)*n. Verify that {quote}."
    document = _case(
        [sym("n", "state", "g", "7", "0", "7", pos="nonnegative"), sym("F", "parameter", "L/min", "3", "2", "12", pos="positive"),
         sym("W", "parameter", "L", "150", pos="positive")],
        [eq("eq_n", "ode", "d(n)/dt", "-(F/W)*n")],
        quote, "end_load < 2", "n", "g", "20",
    )
    return prompt, document, 7.0 * math.exp(-0.4)


@pytest.mark.parametrize("build", [_two_cells, _drum])
def test_a_false_claim_is_sealed_when_mass_is_only_in_nonnegative_quantities(build, tmp_path: Path) -> None:
    prompt, document, nominal_end = build()
    state = _run(prompt, document, tmp_path)
    assert state.status == "VERIFIED_FALSIFICATION", state.reason_code
    certificate = state.meaningfulness_certificate
    assert certificate.falsification_certificate.passed
    assert certificate.uniqueness_audit.passed
    signature = state.canonical_signature
    assert json.loads(signature.pi_domain.coordinate_system)["si_references"] == [0]
    assert certificate.uniqueness_audit.cds_model_hash == signature.model_hash
    assert nominal_end > float(document["intent_items"][0]["predicate_expr"].split("<")[1])
