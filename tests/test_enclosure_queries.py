"""Building the validated system from sealed equations, and how its proofs decide reported queries."""
from __future__ import annotations

import math
from types import SimpleNamespace

from hypothesis import HealthCheck, given, settings, strategies as st
import pytest

from invar_agent.ir.forcing import ForcingSchedule
from invar_agent.research.enclosure import ENCLOSED, EVENT_ABSENT, FlowAnswer, enclose_queries
from invar_agent.research.query_algebra import QueryEvaluationError
from invar_agent.research.query_runner import _checked_value

_SETTINGS = settings(derandomize=True, deadline=None, max_examples=25, suppress_health_check=[HealthCheck.too_slow])


def _graph(slots, evolution, definitions=None, schedule=None, archetype="ODE_PDE"):
    equations = {f"d_{n}": SimpleNamespace(kind="ODE_RHS", state_symbol=n, expression=e) for n, e in evolution.items()}
    equations |= {n: SimpleNamespace(kind="ALGEBRAIC", state_symbol=None, expression=e) for n, e in (definitions or {}).items()}
    return SimpleNamespace(
        archetype=archetype, equations=equations, forcing_schedule=schedule, assert_sealed=lambda: None,
        slots=[SimpleNamespace(symbol=n, slot_idx=i, role=role) for i, (n, role) in enumerate(slots)],
    )


def _contract(initial, span, steps=200):
    return SimpleNamespace(initial_state=initial, dt=span / steps, steps=steps)


_CLOCK = {"symbols": [{"name": "t", "role": "INDEPENDENT_VAR"}]}
_SLOTS = [("t", "CONTROL_PARAM"), ("z", "DYNAMIC_STATE"), ("a", "CONTROL_PARAM"), ("b", "CONTROL_PARAM"),
          ("pull", "DERIVED_OBSERVABLE"), ("gap", "DERIVED_OBSERVABLE")]


def _relaxation(z0, a, b, span, queries, start=0.0, **graph):
    """z' = pull = a * gap, gap = b - z: definitions that have to be substituted twice."""
    built = _graph(_SLOTS, {"z": "pull"}, {"pull": "a * gap", "gap": "b - z"}, **graph)
    return enclose_queries(built, _CLOCK, _contract([start, z0, a, b, 0.0, 0.0], span), {}, queries)


@_SETTINGS
@given(z0=st.floats(-4, 4), a=st.floats(0.05, 2.0), b=st.floats(-3, 3), span=st.sampled_from([1.0, 2.5, 10 / 3, 7.0]),
       start=st.sampled_from([0.0, 1.5]))
def test_substituted_systems_contain_the_closed_form(z0, a, b, span, start) -> None:
    middle = start + span / 2
    queries = [{"op": "final", "body": "z"}, {"op": "point", "body": "gap", "t_start": repr(middle)},
               {"op": "integral", "body": "z"}, {"op": "max", "body": "pi * z"}]
    answers = _relaxation(z0, a, b, span, queries, start)
    assert [q.status for q in answers] == [ENCLOSED] * 4, answers
    z = lambda s: b + (z0 - b) * math.exp(-a * s)
    truths = [z(span), b - z(middle - start), b * span + (z0 - b) * (1 - math.exp(-a * span)) / a,
              math.pi * max(z0, z(span))]
    for truth, answer in zip(truths, answers):
        slack = 1e-12 * (1 + abs(truth))  # the closed forms themselves are rounded
        assert answer.lo - slack <= truth <= answer.hi + slack and answer.hi - answer.lo < 1e-9, (truth, answer)


def test_events_are_enclosed_or_proven_absent() -> None:
    found, absent = _relaxation(6.0, 0.4, 0.0, 9.0, [{"op": "first_time", "body": "z <= 2"},
                                                     {"op": "first_time", "body": "z > 11"}])
    truth = math.log(3.0) / 0.4
    assert found.status == ENCLOSED and found.lo <= truth <= found.hi
    assert absent.status == EVENT_ABSENT and absent.lo is None


def test_a_forcing_schedule_switches_at_its_exact_breakpoint() -> None:
    schedule = ForcingSchedule(symbols=("u",), segments=(
        {"t_start": "0", "t_end": "7/3", "values": {"u": "2"}}, {"t_start": "7/3", "t_end": "6", "values": {"u": "0"}}))
    graph = _graph([("x", "DYNAMIC_STATE"), ("u", "CONTROL_PARAM")], {"x": "u - x / 2"}, schedule=schedule)
    peak, end = enclose_queries(graph, {}, _contract([1.0, 2.0], 6.0), {},
                                [{"op": "max", "body": "x"}, {"op": "final", "body": "x"}])
    top = 4 - 3 * math.exp(-7 / 6)
    for truth, answer in ((top, peak), (top * math.exp(-(6 - 7 / 3) / 2), end)):
        assert answer.status == ENCLOSED and answer.lo - 1e-12 <= truth <= answer.hi + 1e-12


@pytest.mark.parametrize("rhs, code", [
    ("1.0 if z > 1 else -z", "ENCLOSURE_NONSMOOTH_SWITCH"),
    ("-abs(z)", "ENCLOSURE_UNSUPPORTED_OPERATOR"),
    ("-log(z - 7)", "ENCLOSURE_DOMAIN_UNPROVEN"),
    ("z * z", "ENCLOSURE_STEP_UNDERFLOW"),
    ("-loop", "ENCLOSURE_DEFINITION_CYCLE"),
])
def test_systems_that_cannot_be_enclosed_are_declined_with_a_reason(rhs, code) -> None:
    graph = _graph([("z", "DYNAMIC_STATE"), ("loop", "DERIVED_OBSERVABLE")], {"z": rhs}, {"loop": "loop + z"})
    [answer] = enclose_queries(graph, {}, _contract([6.0, 0.0], 3.0), {}, [{"op": "final", "body": "z"}])
    assert answer.status == code and answer.lo is None


def test_discretized_fields_ensembles_and_other_archetypes_are_not_enclosed() -> None:
    graph = _graph([("z", "DYNAMIC_STATE")], {"z": "-z"})
    contract, plain = _contract([1.0], 1.0), {"op": "final", "body": "z"}
    [field] = enclose_queries(graph, {}, contract, {"c": {}}, [plain])
    probed, ensemble, periodic, fine = enclose_queries(graph, {}, contract, {}, [
        {**plain, "probes": [{"family": "c", "coords": ["0"]}]}, {**plain, "aggregator": "MEAN"},
        {"op": "period", "body": "z"}, plain])
    assert field.status == probed.status == "ENCLOSURE_MODEL_IS_SEMIDISCRETE"
    assert ensemble.status == "QUERY_ENSEMBLE_NOT_EXECUTABLE"
    assert periodic.status == "PERIOD_NOT_ESTABLISHED" and fine.status == ENCLOSED  # a decay has no cycle to time
    sampled = _graph([("z", "DYNAMIC_STATE")], {"z": "-z"}, archetype="MONTE_CARLO")
    assert enclose_queries(sampled, {}, contract, {}, [plain])[0].status == "ENCLOSURE_NOT_AN_ODE"


def test_more_integrals_than_one_engine_call_takes_are_all_answered() -> None:
    queries = [{"op": "integral", "body": f"{k} * z"} for k in range(1, 20)]
    answers = _relaxation(1.0, 1.0, 0.0, 2.0, queries)
    for k, answer in enumerate(answers, start=1):
        assert answer.status == ENCLOSED and answer.lo <= k * (1 - math.exp(-2.0)) <= answer.hi


def _runner(outcome):
    def evaluate(query):
        if isinstance(outcome, str):
            raise QueryEvaluationError(outcome, "grid")
        return outcome

    return SimpleNamespace(evaluate=evaluate)


_QUERY = {"output": "y", "op": "final", "body": "y"}
_PROOF = FlowAnswer(ENCLOSED, lo=1.0, hi=1.5)


def test_the_enclosure_decides_and_the_grid_estimate_cross_checks_it() -> None:
    assert _checked_value(_runner((1.2, 0.01)), _QUERY, _PROOF) == (1.25, 1.0, 1.5, "VALIDATED_FLOW")
    assert _checked_value(_runner("QUERY_NOT_GRID_CONVERGED"), _QUERY, _PROOF)[3] == "VALIDATED_FLOW"
    declined = FlowAnswer("ENCLOSURE_BUDGET_EXHAUSTED")
    assert _checked_value(_runner((1.2, 0.01)), _QUERY, declined) == (1.2, 1.19, 1.21, "TRAJECTORY_FUNCTIONAL")


@pytest.mark.parametrize("estimate, proof, code", [
    ((2.0, 0.1), _PROOF, "ENCLOSURE_EXECUTABLE_MISMATCH"),
    ((2.0, 0.1), FlowAnswer(EVENT_ABSENT), "ENCLOSURE_EXECUTABLE_MISMATCH"),
    ((2.0, 0.1), FlowAnswer("EVENT_UNDECIDED", proven_negative_until=3.0), "ENCLOSURE_EXECUTABLE_MISMATCH"),
    ("EVENT_NOT_REACHED_IN_HORIZON", FlowAnswer(EVENT_ABSENT), "EVENT_NOT_REACHED_IN_HORIZON"),
    ("QUERY_NOT_GRID_CONVERGED", FlowAnswer("ENCLOSURE_STEP_UNDERFLOW"), "QUERY_NOT_GRID_CONVERGED"),
    ("NONFINITE_EXECUTABLE_RESULT", _PROOF, "NONFINITE_EXECUTABLE_RESULT"),
])
def test_disagreement_and_unbounded_queries_fail_closed(estimate, proof, code) -> None:
    with pytest.raises(QueryEvaluationError) as error:
        _checked_value(_runner(estimate), _QUERY, proof)
    assert error.value.code == code
