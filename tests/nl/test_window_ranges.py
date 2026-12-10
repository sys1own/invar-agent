"""A prose range written in a duration or independent-variable unit is a window, not the values of a quantity."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from invar_agent.ir.schema import SiDimension, SlotRole, SymbolDecl
from invar_agent.ir.units import parse_unit
from invar_agent.research.claim_ledger import extract_claim_ledger
from tests.fixtures.nl.golden_blueprints import asm, claim, doc, eq, sym
from tests.nl.test_query_execution import _run


def _symbol(name: str, unit: str, role: SlotRole = SlotRole.STATE) -> SymbolDecl:
    exponents = tuple((e.numerator, e.denominator) for e in parse_unit(unit).dim)
    return SymbolDecl(name=name, role=role, dimension=SiDimension(exponents=exponents, unit_label=unit))


def _model(clock_unit: str, *symbols: SymbolDecl) -> list[SymbolDecl]:
    return [_symbol("s_ind", clock_unit, SlotRole.INDEPENDENT_VAR), *symbols]


_QUANTITIES = (
    _symbol("w", "1"), _symbol("c", "mol/L"), _symbol("q", "K"), _symbol("v", "m/s"),
    _symbol("k", "1/s", SlotRole.CONTROL_PARAM), _symbol("lag", "min", SlotRole.CONTROL_PARAM),
    _symbol("span", "m", SlotRole.CONTROL_PARAM),
)


@pytest.mark.parametrize("clock_unit, sentence", [
    ("s", "Is the highest w between 3 and 8 seconds under 11?"),
    ("min", "The mean c from 10 to 20 min stays under 3 mol/L."),
    ("h", "Report the lowest q between 0.5 and 1.5 hours."),
    ("s", "Show that w from 100 to 300 ms never exceeds 9."),
    ("d", "Integrate c from 1 to 4 days."),
    ("time", "Find the peak w between 6 and 7 time units."),
    ("1", "Find the peak w between 6 and 7 weeks."),
    ("s", "Average v from 2 to 4 s."),
    ("s", "How large is k between 40 and 90 s?"),
    ("m", "Is the largest c between 0.2 and 0.7 m below 4?"),
    ("cm", "Report the mean q from 12 to 18 mm."),
])
def test_a_range_in_the_unit_of_the_evolution_does_not_bound_the_quantity(clock_unit: str, sentence: str) -> None:
    assert extract_claim_ledger(sentence, _model(clock_unit, *_QUANTITIES)).intervals == {}


@pytest.mark.parametrize("clock_unit, sentence, expected", [
    ("s", "Take w between 3 and 8.", {"w": (3.0, 8.0)}),
    ("s", "Take w between 3 and 8, then report its peak.", {"w": (3.0, 8.0)}),
    ("s", "Hold q from 280 to 310 K.", {"q": (280.0, 310.0)}),
    ("s", "Sweep c between 1 and 2 mol/L.", {"c": (1.0, 2.0)}),
    ("min", "Vary lag from 2 to 9 minutes.", {"lag": (2.0, 9.0)}),
    ("h", "Vary lag between 30 and 90 s.", {"lag": (30.0, 90.0)}),
    ("s", "Vary k from 0.1 to 0.6 min^-1.", {"k": (0.1, 0.6)}),
    ("s", "Vary k from 0.1 to 0.6 s⁻¹.", {"k": (0.1, 0.6)}),
    ("s", "Vary k from 0.1 to 0.6 per second.", {"k": (0.1, 0.6)}),
    ("m", "Vary v between 1 and 3 m/s.", {"v": (1.0, 3.0)}),
    ("m", "Vary v between 1 and 3 m per s.", {"v": (1.0, 3.0)}),
    ("m", "Vary span from 4 to 6 cm.", {"span": (4.0, 6.0)}),
    ("s", "Watch w between 3 and 8 as the run proceeds.", {"w": (3.0, 8.0)}),
    ("s", "Watch w from 3 to 8 everywhere.", {"w": (3.0, 8.0)}),
    ("s", "Take w from 1 to 2 and k from 3 to 4 per hour.", {"w": (1.0, 2.0), "k": (3.0, 4.0)}),
    ("s", "Look at s_ind between 4 and 12 s.", {"s_ind": (4.0, 12.0)}),
    ("s", "Look at other between 4 and 12 s.", {"other": (4.0, 12.0)}),
])
def test_stated_ranges_of_states_and_parameters_are_kept(clock_unit, sentence, expected) -> None:
    assert extract_claim_ledger(sentence, _model(clock_unit, *_QUANTITIES)).intervals == expected


def test_without_declarations_a_prose_range_is_read_as_before() -> None:
    assert extract_claim_ledger("Is the highest w between 3 and 8 seconds under 11?").intervals == {"w": (3.0, 8.0)}


def _falling_level(sentence: str):
    quote = sentence[len("Report "):-1]
    document = doc(
        "COMPUTE", "ENGINEERING_CTRL", "Draining reservoir.",
        [sym("t", "independent", "s", "0"), sym("z", "state", "1", "6", "0", "12"),
         sym("r", "parameter", "1/s^2", "0.4", "0.1", "1")],
        [eq("eq_z", "ode", "d(z)/dt", "-r*z*t")],
        items=[claim("q1", "REQUESTED_QUANTITY", "top", quote)],
        functionals=[{"id": "top", "op": "max", "target": "z", "window_low": "2", "window_high": "5"}],
        ledger=[asm("a1", "r", "nominal rate", "prompt")], indep="t", lo="0", hi="9",
    )
    document["analyses"] = []
    return "A level z starts at 6 and obeys dz/dt = -r*z*t for 9 s, r from 0.1 to 1. " + sentence, document


@pytest.mark.parametrize("sentence", [
    "Report the largest z between 2 and 5 seconds.",
    "Report the largest z from 2 to 5 s.",
    "Report the largest z for t between 2 and 5 seconds.",
    "Report the largest z as t goes from 2 to 5 s.",
])
def test_a_windowed_maximum_leaves_domains_and_initial_values_alone(sentence: str, tmp_path: Path) -> None:
    state = _run(*_falling_level(sentence), tmp_path)
    assert state.status == "COMPUTED_NO_CLAIM", state.reason_code
    domain = state.blueprint.ihcg_evidence["domain"]
    assert domain["z"] == [0.0, 12.0] and domain["r"] == [0.1, 1.0]
    initial, slots = state.blueprint.contracts[0].initial_state, state.blueprint.variable_map
    assert (initial[slots["z"]], initial[slots["t"]]) == (6.0, 0.0)
    top = {quantity.name: quantity for quantity in state.meaningfulness_certificate.quantities}["top"]
    assert top.lo - 1e-9 <= 6.0 * math.exp(-0.2 * 2.0 ** 2) <= top.hi + 1e-9


def test_a_clock_range_that_holds_the_start_stays_the_clock_domain(tmp_path: Path) -> None:
    state = _run(*_falling_level("Report the largest z for t from 0 to 9 s."), tmp_path)
    assert state.status == "COMPUTED_NO_CLAIM", state.reason_code
    assert state.blueprint.ihcg_evidence["domain"]["t"] == [0.0, 9.0]
    assert state.blueprint.contracts[0].initial_state[state.blueprint.variable_map["t"]] == 0.0
