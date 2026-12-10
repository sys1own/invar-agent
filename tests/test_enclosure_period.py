"""The period of a trajectory over the validated flow: proven where the cycles settle, otherwise not established."""
from __future__ import annotations

import math

from hypothesis import HealthCheck, given, settings, strategies as st
import pytest

from invar_agent.research.enclosure import ENCLOSED, NOT_ESTABLISHED, enclose_queries
from tests.test_enclosure_queries import _CLOCK, _contract, _graph

_SLOTS = [("t", "CONTROL_PARAM"), ("x", "DYNAMIC_STATE"), ("v", "DYNAMIC_STATE"), ("w", "CONTROL_PARAM"), ("c", "CONTROL_PARAM")]
_SETTINGS = settings(max_examples=12, deadline=None, derandomize=True, suppress_health_check=list(HealthCheck))


def _period(w: float, damping: float, x0: float, span: float, **window):
    graph = _graph(_SLOTS, {"x": "v", "v": "-w*w*x - c*v"})
    query = {"op": "period", "body": "x", **window}
    return enclose_queries(graph, _CLOCK, _contract([0.0, x0, 0.0, w, damping], span), {}, [query])[0]


@pytest.mark.serial
@_SETTINGS
@given(w=st.floats(0.5, 4.0), x0=st.floats(0.2, 5.0), cycles=st.sampled_from([3.8, 5.3, 7.2]))
def test_a_settled_oscillation_has_its_period_enclosed(w, x0, cycles) -> None:
    answer = _period(w, 0.0, x0, cycles * 2.0 * math.pi / w)
    assert answer.status == ENCLOSED, answer
    assert answer.lo <= 2.0 * math.pi / w <= answer.hi and answer.hi - answer.lo < 1e-6


@pytest.mark.serial
@_SETTINGS
@given(w=st.floats(0.5, 4.0), skip=st.sampled_from([0.4, 1.3]))
def test_a_window_reads_the_period_of_its_own_cycles(w, skip) -> None:
    period = 2.0 * math.pi / w
    answer = _period(w, 0.0, 1.0, 8.2 * period, t_start=repr(skip * period))
    assert answer.status == ENCLOSED and answer.lo <= period <= answer.hi, answer


@pytest.mark.parametrize("damping, cycles, why", [
    (1.0, 7.2, "decaying amplitudes"),      # the cycles shrink by a factor e^-pi: not settled
    (0.0, 2.5, "fewer than three upward crossings"),
    (0.0, 0.4, "no full cycle"),
])
def test_an_oscillation_that_is_not_settled_has_no_period(damping, cycles, why) -> None:
    answer = _period(1.0, damping, 1.0, cycles * 2.0 * math.pi)
    assert answer.status == NOT_ESTABLISHED and answer.lo is None, (why, answer)


def test_a_signal_without_a_cycle_has_no_period() -> None:
    graph = _graph([("t", "CONTROL_PARAM"), ("x", "DYNAMIC_STATE")], {"x": "-x"})
    [answer] = enclose_queries(graph, _CLOCK, _contract([0.0, 1.0], 8.0), {}, [{"op": "period", "body": "x"}])
    assert answer.status == NOT_ESTABLISHED and answer.lo is None


@pytest.mark.parametrize("width, settled", [(2e-3, True), (4e-1, False)])
def test_a_box_of_stiffnesses_is_timed_only_where_the_cycles_stay_apart(width, settled) -> None:
    from invar_agent.research import enclosure as E
    slots = [("t", "CONTROL_PARAM"), ("x", "DYNAMIC_STATE"), ("v", "DYNAMIC_STATE"), ("k", "CONTROL_PARAM")]
    system = E.build_flow_system(_graph(slots, {"x": "v", "v": "-k*x"}), _CLOCK, _contract([0.0, 1.0, 0.0, 2.0], 26.0), {})
    request = {**system.request, "order": 10, "parameters": {**system.request["parameters"], "k": [repr(2.0 - width / 2), repr(2.0 + width / 2)]}}
    answer = E._call(E.FlowSystem(request, system.definitions, system.horizon), [system.query("p", {"op": "period", "body": "x"})])["p"]
    if not settled:  # the boxes of two stiffnesses overlap in time: no crossing is isolated
        assert answer.status == NOT_ESTABLISHED and answer.lo is None
    else:
        low, high = (2.0 * math.pi / math.sqrt(2.0 + sign * width / 2) for sign in (1, -1))
        assert answer.status == ENCLOSED and answer.lo <= low and high <= answer.hi and answer.hi - answer.lo < 6 * (high - low)
