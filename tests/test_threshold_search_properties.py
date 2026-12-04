"""Certified threshold searches: what the exclusion cover may claim, and what it may not."""
from __future__ import annotations

import math
from types import SimpleNamespace

from hypothesis import HealthCheck, given, settings, strategies as st
import pytest

from invar_agent.research.enclosure import ENCLOSED, EnclosureDeclined, FlowAnswer, parameter_probe, threshold_truth
from invar_agent.research.level_set import certify_level_set
from invar_agent.research.query_algebra import QueryEvaluationError
from invar_agent.research.query_runner import _certified_search

_SETTINGS = settings(derandomize=True, deadline=None, max_examples=12, suppress_health_check=[HealthCheck.too_slow])
_SEEDED = settings(derandomize=True, deadline=None, max_examples=150)


def _graph(slots, evolution, definitions=None, archetype="ODE_PDE", omega=None):
    equations = {f"d_{n}": SimpleNamespace(kind="ODE_RHS", state_symbol=n, expression=e) for n, e in evolution.items()}
    equations |= {n: SimpleNamespace(kind="ALGEBRAIC", state_symbol=None, expression=e) for n, e in (definitions or {}).items()}
    return SimpleNamespace(
        archetype=archetype, equations=equations, forcing_schedule=None, assert_sealed=lambda: None, omega=omega or {},
        slots=[SimpleNamespace(symbol=n, slot_idx=i, role=role) for i, (n, role) in enumerate(slots)],
    )


def _search(parameter, op, body, comparator, threshold, want="min"):
    return {"level_set": {"parameter": parameter, "query_output": "y", "comparator": comparator, "threshold": threshold, "want": want},
            "query": {"output": "y", "op": op, "body": body}, "symbols": []}


def _certify(graph, initial, span, search, p_min, p_max, **budget):
    probe = parameter_probe(graph, search, SimpleNamespace(initial_state=initial, dt=span / 200, steps=200), {})
    spec = search["level_set"]
    return certify_level_set(
        probe.at, lambda a: threshold_truth(a, spec["comparator"], spec["threshold"]), p_min=p_min, p_max=p_max,
        want=spec["want"], continuous=search["query"]["op"] != "first_time", **budget,
    )


def _contains(found, truth):
    assert found.status == "BOUNDARY_CERTIFIED", (found.status, found.reason, truth)
    low, high = sorted((found.excluded_to, found.satisfied[0]))
    assert low <= truth <= high, (low, truth, high)


_DECAY = [("z", "DYNAMIC_STATE"), ("r", "CONTROL_PARAM")]


@_SETTINGS
@given(z0=st.floats(2.0, 9.0), ratio=st.floats(0.08, 0.6), span=st.floats(1.0, 6.0))
def test_monotone_families_are_bracketed_from_either_end(z0, ratio, span) -> None:
    graph = _graph(_DECAY, {"z": "-r * z"})
    level = z0 * ratio
    critical = math.log(z0 / level) / span
    low, high = 0.3 * critical, 2.5 * critical
    _contains(_certify(graph, [z0, low], span, _search("r", "final", "z", "<=", level), low, high), critical)
    _contains(_certify(graph, [z0, low], span, _search("r", "final", "z", ">=", level, "max"), low, high), critical)


@settings(_SETTINGS, max_examples=3)  # an undecided event over a wide box costs about a second
@given(z0=st.floats(2.0, 9.0), ratio=st.floats(0.08, 0.6), span=st.floats(1.0, 6.0))
def test_event_time_searches_are_bracketed(z0, ratio, span) -> None:
    level = z0 * ratio
    critical = math.log(z0 / level) / span
    low, high = 0.3 * critical, 2.5 * critical
    event = _search("r", "first_time", f"z < {level!r}", "<=", span)  # reached in time exactly from `critical` on
    _contains(_certify(_graph(_DECAY, {"z": "-r * z"}), [z0, low], 2 * span, event, low, high), critical)


@_SETTINGS
@given(level=st.floats(-0.85, 0.85), span=st.floats(2.0, 4.0))
def test_non_monotone_families_report_the_first_boundary_seen_from_the_chosen_end(level, span) -> None:
    graph = _graph([("x", "DYNAMIC_STATE"), ("v", "DYNAMIC_STATE"), ("w", "CONTROL_PARAM")], {"x": "v", "v": "-w * w * x"})
    low, high = 0.05, 10.0 / span  # the phase at the upper end passes more than one period
    turn = math.acos(level)  # cos(w * span) <= level for phases in [turn, 2 pi - turn], repeating
    smallest = turn / span
    phases = [(turn + k * math.tau, math.tau - turn + k * math.tau) for k in range(2)]
    largest = max(min(b, high * span) for a, b in phases if a <= high * span) / span
    search = _search("w", "final", "x", "<=", level)
    _contains(_certify(graph, [1.0, 0.0, low], span, search, low, high), smallest)
    from_above = _certify(graph, [1.0, 0.0, low], span, _search("w", "final", "x", "<=", level, "max"), low, high)
    if largest == high:
        assert from_above.status == "SATISFIED_AT_RANGE_END"
    else:
        _contains(from_above, largest)


@_SETTINGS
@given(centre=st.floats(0.15, 0.85), width=st.floats(1e-3, 4e-3))
def test_a_satisfying_window_between_scan_samples_is_found(centre, width) -> None:
    graph = _graph([("z", "DYNAMIC_STATE"), ("p", "CONTROL_PARAM"), ("u", "DERIVED_OBSERVABLE")],
                   {"z": "exp(-u * u)"}, {"u": f"(p - {centre!r}) / {width!r}"})
    edge = centre - width * math.sqrt(-math.log(0.9))
    _contains(_certify(graph, [0.0, 0.0], 1.0, _search("p", "final", "z", ">=", 0.9), 0.0, 1.0), edge)


def test_a_condition_no_value_meets_is_proven_absent() -> None:
    graph = _graph(_DECAY, {"z": "-r * z"})
    found = _certify(graph, [4.0, 0.5], 2.0, _search("r", "max", "z", ">", 4.5), 0.1, 3.0)
    assert found.status == "NOT_SATISFIABLE_IN_RANGE" and found.excluded_to == 3.0
    never = _certify(graph, [4.0, 0.5], 2.0, _search("r", "first_time", "z > 5", "<", 1.0), 0.1, 3.0)
    assert never.status == "NOT_SATISFIABLE_IN_RANGE", never.reason


def test_a_searched_initial_value_is_a_box_of_the_flow() -> None:
    graph = _graph(_DECAY, {"z": "-r * z"})
    found = _certify(graph, [4.0, 0.5], 2.0, _search("z", "final", "z", ">=", 3.0), 1.0, 20.0)
    _contains(found, 3.0 * math.e)


@_SETTINGS
@given(gain=st.floats(0.5, 5.0), level=st.floats(0.05, 0.4))
def test_algebraic_models_are_covered_without_an_integrator(gain, level) -> None:
    graph = _graph([("h", "CONTROL_PARAM"), ("a", "CONTROL_PARAM"), ("s", "DERIVED_OBSERVABLE")], {},
                   {"s": "a * h**3"}, archetype="PARAM_SWEEP")
    search = _search("h", "final", "s", ">=", level)
    _contains(_certify(graph, [0.5, gain, 0.0], 1.0, search, 0.01, 1.0), (level / gain) ** (1 / 3))


@pytest.mark.parametrize("archetype, expression, code", [
    ("PARAM_SWEEP", "h if h > 0.5 else 0", "ENCLOSURE_NONSMOOTH_SWITCH"),
    ("PARAM_SWEEP", "h + rand_normal01(1)", "ENCLOSURE_UNSUPPORTED_OPERATOR"),
    ("MONTE_CARLO", "h", "ENCLOSURE_NOT_AN_ODE"),
])
def test_models_without_a_certified_extension_are_declined(archetype, expression, code) -> None:
    graph = _graph([("h", "CONTROL_PARAM"), ("s", "DERIVED_OBSERVABLE")], {}, {"s": expression}, archetype=archetype)
    with pytest.raises((EnclosureDeclined, ValueError)) as error:
        parameter_probe(graph, _search("h", "final", "s", ">", 0.1), SimpleNamespace(initial_state=[0.5, 0.0], dt=1.0, steps=1), {})
    assert getattr(error.value, "code", code) == code


# -- the cover itself, on a quantity whose interval image is exact ------------------------------

def _wave(frequency):
    """Exact range of cos(frequency * p) over a box, widened a little."""
    def at(a, b):
        x, y = frequency * a, frequency * b
        values = [math.cos(x), math.cos(y)]
        values += [math.cos(k * math.pi) for k in range(math.ceil(x / math.pi), math.floor(y / math.pi) + 1)]
        return FlowAnswer(ENCLOSED, lo=min(values) - 1e-12, hi=max(values) + 1e-12)

    return at


@_SEEDED
@given(frequency=st.floats(0.5, 40.0), level=st.floats(-1.3, 1.3), calls=st.integers(1, 120), want=st.sampled_from(["min", "max"]))
def test_no_budget_makes_the_cover_claim_something_false(frequency, level, calls, want) -> None:
    found = certify_level_set(_wave(frequency), lambda a: threshold_truth(a, ">", level), p_min=0.0, p_max=1.0,
                              want=want, continuous=True, max_calls=calls)
    samples = [k / 4000 for k in range(4001)]
    inside = [p for p in samples if math.cos(frequency * p) > level + 1e-9]
    if found.status == "NOT_SATISFIABLE_IN_RANGE":
        assert not inside
    if inside:  # nothing the cover excluded holds a satisfying value
        first = min(inside) if want == "min" else max(inside)
        assert (found.excluded_to <= first) if want == "min" else (found.excluded_to >= first)
        if found.status == "BOUNDARY_CERTIFIED":
            low, high = sorted((found.excluded_to, found.satisfied[0]))
            assert low <= first + 2.5e-4 and first - 2.5e-4 <= high  # `first` is known to the sample spacing
    if found.status in ("BOUNDARY_CERTIFIED", "SATISFIED_AT_RANGE_END"):
        assert math.cos(frequency * found.satisfied[0]) > level


def test_a_crossing_beyond_an_unproven_stretch_claims_no_minimality() -> None:
    def at(a, b):
        if a < 0.2:  # nothing can be enclosed at the starting end
            return FlowAnswer("ENCLOSURE_DOMAIN_UNPROVEN")
        return FlowAnswer(ENCLOSED, lo=a - 0.6, hi=b - 0.6)

    found = certify_level_set(at, lambda a: threshold_truth(a, ">", 0.0), p_min=0.0, p_max=1.0, want="min", continuous=True)
    assert found.status == "BOUNDARY_MINIMALITY_NOT_CERTIFIED" and found.excluded_to == 0.0, found
    assert found.crossing[0] <= 0.6 <= found.crossing[1]
    jumps = certify_level_set(at, lambda a: threshold_truth(a, ">", 0.0), p_min=0.0, p_max=1.0, want="min", continuous=False)
    assert jumps.status == "BOUNDARY_NOT_CERTIFIED" and jumps.crossing is None


def test_a_stated_threshold_is_not_decided_by_its_rounding() -> None:
    on_it = FlowAnswer(ENCLOSED, lo=0.1, hi=0.1)
    assert {threshold_truth(on_it, op, 0.1) for op in ("<", "<=", ">", ">=")} == {"UNKNOWN"}
    whole = FlowAnswer(ENCLOSED, lo=2.0, hi=2.0)
    assert [threshold_truth(whole, op, 2.0) for op in ("<", "<=", ">", ">=")] == ["FALSE", "TRUE", "FALSE", "TRUE"]


# -- the record a run keeps ---------------------------------------------------------------------

def _runner(evaluate, expression="-r * z"):
    graph = _graph(_DECAY, {"z": expression}, omega={"r": (0.1, 1.0), "z": (0.0, 9.0)})
    return SimpleNamespace(graph=graph, slots={"z": 0, "r": 1}, contract=SimpleNamespace(initial_state=[6.0, 0.4], dt=0.045, steps=200),
                           families={}, evaluate=evaluate)


def test_the_executable_cross_checks_both_ends_of_a_certified_bracket() -> None:
    search = _search("r", "final", "z", "<=", 1.0)
    honest = _certified_search(_runner(lambda q, o: (6.0 * math.exp(-9.0 * o["r"]), 1e-9)), search)
    assert honest["status"] == "BOUNDARY_CERTIFIED" and honest["bracket"][0] <= math.log(6.0) / 9.0 <= honest["bracket"][1]
    assert honest["excluded"]["from"] == 0.1 and honest["excluded"]["boxes"] > 0 and honest["held"] == {"z": "6.0"}
    assert honest["satisfied"]["value"][1] <= 1.0 < honest["unsatisfied"]["value"][0]
    with pytest.raises(QueryEvaluationError) as error:
        _certified_search(_runner(lambda q, o: (6.0 * math.exp(-8.0 * o["r"]), 1e-9)), search)
    assert error.value.code == "ENCLOSURE_EXECUTABLE_MISMATCH"


def test_a_model_the_engine_declines_keeps_only_a_labelled_scan() -> None:
    search = _search("r", "final", "z", "<=", 1.0)
    record = _certified_search(_runner(lambda q, o: (6.0 * math.exp(-9.0 * o["r"]), 1e-9), "-r * abs(z)"), search)
    assert (record["status"], record["reason"]) == ("BOUNDARY_NOT_CERTIFIED", "ENCLOSURE_UNSUPPORTED_OPERATOR")
    assert record["bracket"] is None and record["scan"]["status"] == "SCAN_CROSSING_BRACKETED"
    with pytest.raises(QueryEvaluationError, match="BOUNDARY_PARAMETER_UNBOUND"):
        _certified_search(_runner(lambda q, o: (0.0, 0.0)), _search("k", "final", "z", "<=", 1.0))
