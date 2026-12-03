"""Seeded properties of the spatial-probe and temporal-reducer error bounds."""
from __future__ import annotations

import math

from hypothesis import given, settings, strategies as st
import pytest

from invar_agent.research.query_algebra import QueryEvaluationError, eval_spatial_probe, eval_temporal_query

SEEDED = settings(max_examples=60, deadline=None, derandomize=True)


def _heat(n: int, length: float, diffusivity: float, t: float, modes: list[tuple[int, float]]) -> list[float]:
    """Exact solution of the method-of-lines heat equation on `n` Dirichlet nodes."""
    h = length / (n - 1)
    out = []
    for i in range(n):
        x = i * h
        out.append(sum(
            amp * math.sin(k * math.pi * x / length)
            * math.exp(-diffusivity * (4.0 / h**2) * math.sin(k * math.pi * h / (2.0 * length)) ** 2 * t)
            for k, amp in modes
        ))
    return out


def _heat_exact(x: float, length: float, diffusivity: float, t: float, modes: list[tuple[int, float]]) -> float:
    return sum(
        amp * math.sin(k * math.pi * x / length) * math.exp(-diffusivity * (k * math.pi / length) ** 2 * t)
        for k, amp in modes
    )


@SEEDED
@given(
    n=st.sampled_from([13, 17, 24, 32]), length=st.floats(0.2, 3.0), diffusivity=st.floats(1e-3, 0.1),
    fraction=st.floats(0.0, 1.0), horizon=st.floats(0.0, 1.0), second=st.floats(-0.4, 0.4),
)
def test_probe_bound_contains_the_continuum_solution(n, length, diffusivity, fraction, horizon, second) -> None:
    modes = [(1, 1.0), (2, second)]
    t = horizon * length**2 / (diffusivity * math.pi**2)
    x = fraction * length
    coarse_n = (n + 1) // 2
    value, bound = eval_spatial_probe(
        _heat(n, length, diffusivity, t, modes), [n], [length], [x],
        coarse_values=_heat(coarse_n, length, diffusivity, t, modes), coarse_shape=[coarse_n],
    )
    assert abs(value - _heat_exact(x, length, diffusivity, t, modes)) <= bound + 1e-12


def test_probe_interpolation_is_second_order() -> None:
    errors = []
    for n in (9, 17, 33, 65):
        h = 1.0 / (n - 1)
        values = [math.sin(math.pi * i * h) for i in range(n)]
        probes = [0.0137 + 0.0719 * k for k in range(13)]
        errors.append(max(abs(eval_spatial_probe(values, [n], [1.0], [x])[0] - math.sin(math.pi * x)) for x in probes))
    for coarse, fine in zip(errors, errors[1:]):
        assert 1.5 <= math.log2(coarse / fine) <= 2.6


@pytest.mark.parametrize("x", [-1e-9, 1.0000001, 7.0, float("nan")])
def test_probe_outside_the_domain_never_evaluates(x) -> None:
    with pytest.raises(QueryEvaluationError) as error:
        eval_spatial_probe([0.0, 1.0, 0.0], [3], [1.0], [x])
    assert error.value.code == "E_PROBE_OUT_OF_DOMAIN"


def _trace(fn, horizon: float, n: int):
    times = [horizon * k / n for k in range(n + 1)]
    return times, [{"x": fn(t)} for t in times]


@SEEDED
@given(
    period=st.floats(0.5, 8.0), amplitude=st.floats(0.1, 50.0), phase=st.floats(0.0, 6.28),
    harmonic=st.floats(-0.15, 0.15), offset=st.floats(-20.0, 20.0),
)
def test_period_bound_contains_truth(period, amplitude, phase, harmonic, offset) -> None:
    def signal(t: float) -> float:
        w = 2.0 * math.pi * t / period + phase
        return offset + amplitude * (math.sin(w) + harmonic * math.sin(2.0 * w))

    horizon = 7.3 * period
    query = {"op": "period", "body": "x"}
    coarse = _trace(signal, horizon, 800)
    value, bound = eval_temporal_query(query, *_trace(signal, horizon, 1600), coarse_times=coarse[0], coarse_rows=coarse[1])
    assert abs(value - period) <= bound + 1e-9 * period


@SEEDED
@given(rate=st.floats(0.05, 3.0), start=st.floats(1.0, 100.0))
def test_monotone_signals_have_no_period(rate, start) -> None:
    with pytest.raises(QueryEvaluationError) as error:
        eval_temporal_query({"op": "period", "body": "x"}, *_trace(lambda t: start * math.exp(-rate * t), 10.0, 400))
    assert error.value.code == "PERIOD_NOT_ESTABLISHED"


@SEEDED
@given(rate=st.floats(0.2, 2.0), level=st.floats(0.05, 0.9))
def test_first_time_and_integral_bounds_contain_truth(rate, level) -> None:
    horizon = 4.0 / rate
    fine, coarse = _trace(lambda t: math.exp(-rate * t), horizon, 800), _trace(lambda t: math.exp(-rate * t), horizon, 400)
    for query, truth in (
        ({"op": "first_time", "body": f"x < {level!r}"}, -math.log(level) / rate),
        ({"op": "integral", "body": "x"}, (1.0 - math.exp(-rate * horizon)) / rate),
    ):
        value, bound = eval_temporal_query(query, *fine, coarse_times=coarse[0], coarse_rows=coarse[1])
        assert abs(value - truth) <= bound + 1e-12


@SEEDED
@given(rate=st.floats(0.3, 3.0), scale=st.floats(0.5, 40.0), sign=st.sampled_from([1.0, -1.0]))
def test_extremum_bounds_contain_truth(rate, scale, sign) -> None:
    def signal(t: float) -> float:
        return sign * scale * t * math.exp(-rate * t)

    horizon = 6.0 / rate
    fine, coarse = _trace(signal, horizon, 800), _trace(signal, horizon, 400)
    peak = scale / (rate * math.e)
    for op, truth in (("max" if sign > 0 else "min", sign * peak), ("peak_abs", peak)):
        value, bound = eval_temporal_query({"op": op, "body": "x"}, *fine, coarse_times=coarse[0], coarse_rows=coarse[1])
        assert abs(value - truth) <= bound + 1e-10 * scale


@pytest.mark.parametrize("start", [0.3, 0.7, 2.1])
def test_window_edge_on_a_rounded_node_keeps_the_extremum(start) -> None:
    times = [k * 0.1 for k in range(31)]
    rows = [{"x": t * t} for t in times]
    value, bound = eval_temporal_query({"op": "min", "body": "x", "t_start": repr(start)}, times, rows)
    assert value == pytest.approx(start * start, abs=bound + 1e-9)


def test_unreached_event_is_never_reported_as_the_horizon() -> None:
    with pytest.raises(QueryEvaluationError) as error:
        eval_temporal_query({"op": "first_time", "body": "x < 0"}, *_trace(lambda t: 1.0 + t, 3.0, 30))
    assert error.value.code == "EVENT_NOT_REACHED_IN_HORIZON"


@settings(max_examples=40, deadline=None, derandomize=True)
@given(settled=st.floats(2.0, 9.0), offset=st.floats(-0.009, 0.009), ratio=st.floats(0.05, 0.8), cycles=st.integers(5, 12))
def test_period_bound_contains_the_settled_period_despite_a_start_up_transient(settled, offset, ratio, cycles) -> None:
    """Cycle k lasts settled*(1 + offset*ratio**k); the reported bound must reach the settled value."""
    edges = [0.0]
    for k in range(cycles):
        edges.append(edges[-1] + settled * (1.0 + offset * ratio ** k))
    times, values = [], []
    for k in range(cycles):
        for j in range(400):
            frac = j / 400.0
            times.append(edges[k] + frac * (edges[k + 1] - edges[k]))
            values.append(-math.cos(2.0 * math.pi * frac))
    value, bound = eval_temporal_query(
        {"output": "p", "op": "period", "body": "y"}, times, [{"y": v} for v in values])
    assert abs(value - settled) <= bound
    assert bound <= settled * abs(offset) + 1e-3 * settled
