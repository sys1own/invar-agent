"""Claims about trajectory queries: what the enclosures may prove or refute, for either quantifier."""
from __future__ import annotations

import math
from types import SimpleNamespace

from hypothesis import given, settings, strategies as st
import pytest

from invar_agent.ir.query import TrajectoryQuery
from invar_agent.research.enclosure import EVENT_ABSENT, FlowAnswer, evaluate_claim, seal_claim_queries, widen_fidelity
from invar_agent.research.meaningfulness import FidelityAudit, _parse
from tests.test_threshold_search_properties import _DECAY, _SETTINGS, _graph

_ROTATION = [("x", "DYNAMIC_STATE"), ("v", "DYNAMIC_STATE"), ("w", "CONTROL_PARAM")]


def _query(op, body, start="", end=""):
    return {"op": op, "body": body, "t_start": start, "t_end": end, "clock": ""}


def _evaluate(graph, initial, span, margin, queries, quantifier="FORALL", environment=()):
    graph.queries, graph.quantifier_mode, graph.environmental_assumptions = queries, quantifier, tuple(environment)
    return evaluate_claim(graph, SimpleNamespace(initial_state=initial, dt=span / 200, steps=200), {}, _parse(margin))


def _decay_case(op, z0, slow, span):
    """A query of `z' = -r z` and its closed form, which falls as the rate rises."""
    level = z0 * math.exp(-0.8 * slow * span)  # reached before the horizon at every rate of the range
    at = round(0.5 * span, 3)
    return {
        "integral": (_query("integral", "z"), lambda r: z0 * (1 - math.exp(-r * span)) / r),
        "point": (_query("point", "z", repr(at), repr(at)), lambda r: z0 * math.exp(-r * at)),
        "window": (_query("max", "z", repr(at), repr(round(span - 0.1, 3))), lambda r: z0 * math.exp(-r * at)),
        "derived": (_query("final", "2*z + 1"), lambda r: 2 * z0 * math.exp(-r * span) + 1),
        "event": (_query("first_time", f"z < {level!r}"), lambda r: math.log(z0 / level) / r),
    }[op]


@_SETTINGS
@given(z0=st.floats(2.0, 9.0), slow=st.floats(0.1, 0.4), spread=st.floats(1.6, 3.0), span=st.floats(2.0, 5.0),
       off=st.floats(0.08, 0.4), truthful=st.booleans(), existential=st.booleans(),
       op=st.sampled_from(["integral", "point", "window", "derived", "event"]))
def test_query_claims_are_judged_as_the_closed_form_says(z0, slow, spread, span, off, truthful, existential, op) -> None:
    query, value = _decay_case(op, z0, slow, span)
    fast = slow * spread
    # `q < level`: all rates must meet it at the largest value (slowest rate), one rate at the smallest
    decisive = value(fast if existential else slow)
    level = decisive * (1 + off if truthful else 1 - off)
    graph = _graph(_DECAY, {"z": "-r * z"}, omega={"r": (slow, fast)})
    record = _evaluate(graph, [z0, slow], span, f"{level!r} - q", {"q": query}, "EXISTS" if existential else "FORALL")
    assert record["status"] == ("PROVED_ON_DOMAIN" if truthful else "REFUTED"), (record, decisive, level)
    if "witness" in record:
        assert truthful is existential  # an example proves existence, a counterexample refutes universality
        assert (value(record["witness"]["r"]) < level) is truthful
    else:
        low, high = record["margin"]
        worst, best = sorted((level - value(slow), level - value(fast)))
        assert (low is None or low <= worst + 1e-9) and high >= best - 1e-9


@settings(_SETTINGS, max_examples=6)
@given(cap=st.floats(0.55, 0.69))
def test_a_witness_lies_where_the_claim_is_stated(cap) -> None:
    graph = _graph(_ROTATION, {"x": "v", "v": "-w * w * x"}, omega={"w": (0.1, 1.0)})
    # x(9) = cos(9w) exceeds 0.99 only for w in (0.6824, 0.7139)
    outside = _evaluate(graph, [1.0, 0.0, 0.4], 9.0, "0.99 - x", {}, environment=[f"w <= {cap!r}"])
    assert outside["status"] == "PROVED_ON_DOMAIN", outside
    straddling = _evaluate(graph, [1.0, 0.0, 0.4], 9.0, "0.99 - x", {}, environment=["w <= 0.695"])
    assert straddling["status"] == "REFUTED" and straddling["witness"]["w"] <= 0.695
    assert math.cos(9 * straddling["witness"]["w"]) > 0.99


@settings(_SETTINGS, max_examples=4)
@given(z0=st.floats(2.0, 9.0), deadline=st.floats(0.5, 3.0))
def test_an_event_that_never_happens_refutes_a_deadline_and_proves_no_delay(z0, deadline) -> None:
    queries = {"q": _query("first_time", f"z < {z0 * 1e-4!r}")}
    graph = _graph(_DECAY, {"z": "-r * z"}, omega={"r": (0.1, 0.5)})
    missed = _evaluate(graph, [z0, 0.3], 4.0, f"{deadline!r} - q", queries)
    assert missed["status"] == "REFUTED", missed
    some = _evaluate(graph, [z0, 0.3], 4.0, f"{deadline!r} - q", queries, "EXISTS")
    assert some["status"] == "REFUTED" and some["margin"][0] is None and some["margin"][1] < 0, some
    delay = _evaluate(graph, [z0, 0.3], 4.0, f"q - {deadline!r}", queries)
    assert delay["status"] == "UNDECIDED", delay


def test_a_value_where_the_event_is_proven_absent_fails_fidelity() -> None:
    audit = FidelityAudit(passed=True, algebraic_equiv_passed=True, si_and_semantic_tag_passed=True, convergence_passed=True,
                          physical_checks_passed=True, epsilon_disc=1e-6, epsilon_total=1e-6)
    for answer in (FlowAnswer(EVENT_ABSENT), FlowAnswer("ENCLOSED", lo=-math.inf, hi=-1.0)):
        assert widen_fidelity(audit, -1.5, answer).failure_reason == "ENCLOSURE_EXECUTABLE_MISMATCH"


@settings(_SETTINGS, max_examples=40)
@given(top=st.floats(1.0, 20.0), span=st.floats(0.5, 12.0), rate=st.floats(0.05, 1.0), start=st.floats(0.1, 1.0))
def test_the_range_of_a_query_follows_from_the_declared_boxes_alone(top, span, rate, start) -> None:
    z0 = start * top
    domain = {"z": [0.0, top], "r": [rate, rate]}
    queries = [TrajectoryQuery(output="area", op="integral", body="z"),
               TrajectoryQuery(output="swing", op="peak_abs", body="z - 1"),
               TrajectoryQuery(output="hit", op="first_time", body="z < 1")]
    sealed = seal_claim_queries(queries, {}, domain, "", 0.0, span)
    assert domain["area"][0] <= 0.0 <= top * span <= domain["area"][1] <= top * span * (1 + 1e-9)
    assert domain["area"][0] <= z0 * (1 - math.exp(-rate * span)) / rate <= domain["area"][1]
    assert domain["swing"][0] == 0.0 and domain["swing"][1] >= max(1.0, top - 1) and domain["hit"] == [0.0, span]
    assert sealed["area"]["op"] == "integral" and set(sealed) == {"area", "swing", "hit"}


@pytest.mark.parametrize("query", [
    TrajectoryQuery(output="q", op="final", body="1 / z"),  # unbounded on the declared state box
])
def test_a_query_without_a_certifiable_meaning_is_refused(query) -> None:
    with pytest.raises((ValueError, ArithmeticError)):
        seal_claim_queries([query], {}, {"z": [0.0, 5.0]}, "", 0.0, 3.0)


def test_a_period_is_sealed_with_a_range_of_the_window_width() -> None:
    sealed = seal_claim_queries([TrajectoryQuery(output="q", op="period", body="z")], {}, {"z": [0.0, 5.0]}, "", 0.0, 3.0)
    assert sealed["q"]["op"] == "period"
