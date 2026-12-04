"""Containment properties of the native validated flow integrator (point parameters, final state).

Every reference value is computed independently at 40 digits, either from a closed form or by
the small Taylor integrator below, and must lie inside the native enclosure with no tolerance.
"""

from __future__ import annotations

import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from mpmath import mp, mpf

from invar_agent import _native
from invar_agent.research.meaningfulness import _csel, _parse

DIGITS = 40
PROPERTY = settings(max_examples=20, derandomize=True, deadline=None)


def _enclose(states, rhs, initial, horizon, **extra):
    request = {
        "states": list(states),
        "rhs": [_csel(_parse(text)) for text in rhs],
        "initial": [str(value) for value in initial],
        "horizon": str(horizon),
        **extra,
    }
    return json.loads(_native.py_enclose_flow(json.dumps(request)))


def _assert_contains(report, exact, width=1e-9):
    assert report["status"] == "ENCLOSED", report
    for name, value in exact.items():
        lo, hi = report["final"][name]
        assert mpf(lo) <= value <= mpf(hi), (name, lo, mp.nstr(value, 25), hi)
        assert hi - lo <= width, (name, hi - lo)


def _decimals(low, high, places=3):
    scale = 10**places
    return st.integers(round(low * scale), round(high * scale)).map(lambda n: f"{n / scale:.{places}f}")


@PROPERTY
@given(rate=_decimals(-2.0, 1.0), x0=_decimals(0.1, 3.0), horizon=_decimals(0.2, 4.0))
def test_linear_flow_contains_closed_form(rate, x0, horizon):
    report = _enclose(["x"], ["k * x"], [x0], horizon, parameters={"k": rate})
    with mp.workdps(DIGITS):
        _assert_contains(report, {"x": mpf(x0) * mp.exp(mpf(rate) * mpf(horizon))}, width=1e-8)


@PROPERTY
@given(rate=_decimals(0.1, 2.0), capacity=_decimals(1.0, 8.0), x0=_decimals(0.05, 0.9), horizon=_decimals(0.5, 8.0))
def test_logistic_flow_contains_closed_form(rate, capacity, x0, horizon):
    report = _enclose(["x"], ["r * x * (1 - x / K)"], [x0], horizon, parameters={"r": rate, "K": capacity})
    with mp.workdps(DIGITS):
        k, start = mpf(capacity), mpf(x0)
        value = k / (1 + (k - start) / start * mp.exp(-mpf(rate) * mpf(horizon)))
        _assert_contains(report, {"x": value})


@PROPERTY
@given(omega=_decimals(0.3, 3.0), x0=_decimals(-2.0, 2.0), v0=_decimals(-2.0, 2.0), horizon=_decimals(0.5, 5.0))
def test_harmonic_oscillator_contains_closed_form(omega, x0, v0, horizon):
    report = _enclose(["x", "v"], ["v", "-(w * w) * x"], [x0, v0], horizon, parameters={"w": omega})
    with mp.workdps(DIGITS):
        w, t, a, b = (mpf(v) for v in (omega, horizon, x0, v0))
        _assert_contains(report, {
            "x": a * mp.cos(w * t) + b / w * mp.sin(w * t),
            "v": b * mp.cos(w * t) - a * w * mp.sin(w * t),
        }, width=1e-4)


@PROPERTY
@given(decay=_decimals(0.2, 2.0), gain=_decimals(-2.0, 2.0), omega=_decimals(0.2, 1.5), x0=_decimals(-1.0, 1.0),
       horizon=_decimals(0.5, 5.0))
def test_time_dependent_forcing_contains_closed_form(decay, gain, omega, x0, horizon):
    report = _enclose(["x"], ["g * sin(w * t) - a * x"], [x0], horizon, time_symbol="t",
                      parameters={"a": decay, "g": gain, "w": omega})
    with mp.workdps(DIGITS):
        a, g, w, start, end = (mpf(v) for v in (decay, gain, omega, x0, horizon))
        norm = a * a + w * w
        value = (start + g * w / norm) * mp.exp(-a * end) + g * (a * mp.sin(w * end) - w * mp.cos(w * end)) / norm
        _assert_contains(report, {"x": value})


_ELEMENTARY = {
    "reciprocal": ("-x * x", lambda a, t: a / (1 + a * t)),
    "square_root": ("sqrt(x)", lambda a, t: (mp.sqrt(a) + t / 2) ** 2),
    "exponential": ("exp(-x)", lambda a, t: mp.log(mp.exp(a) + t)),
    "quotient": ("1 / x", lambda a, t: mp.sqrt(a * a + 2 * t)),
    "real_power": ("-x ** 1.5", lambda a, t: (1 / mp.sqrt(a) + t / 2) ** -2),
    "negative_power": ("x ** -2", lambda a, t: mp.cbrt(a**3 + 3 * t)),
    "hyperbolic_tangent": ("-tanh(x)", lambda a, t: mp.asinh(mp.sinh(a) * mp.exp(-t))),
    "hyperbolic_sine": ("-sinh(x)", lambda a, t: 2 * mp.atanh(mp.tanh(a / 2) * mp.exp(-t))),
    "tangent": ("-tan(x)", lambda a, t: mp.asin(mp.sin(a) * mp.exp(-t))),
    "cosine": ("cos(x)", lambda a, t: 2 * mp.atan(mp.tanh((t + 2 * mp.atanh(mp.tan(a / 2))) / 2))),
    "logarithm": ("-x * log(x)", lambda a, t: mp.exp(mp.log(a) * mp.exp(-t))),
}


@pytest.mark.parametrize("family", sorted(_ELEMENTARY))
@PROPERTY
@given(x0=_decimals(0.3, 1.3), horizon=_decimals(0.2, 2.0))
def test_elementary_operators_contain_closed_form(family, x0, horizon):
    expression, closed = _ELEMENTARY[family]
    report = _enclose(["x"], [expression], [x0], horizon)
    with mp.workdps(DIGITS):
        _assert_contains(report, {"x": closed(mpf(x0), mpf(horizon))})


def _reference_polynomial(system, initial, horizon, order=28):
    """High-precision Taylor integration of ``x_i' = sum(c * prod(x_j ** e_j))``."""
    x = [mpf(v) for v in initial]
    t, end = mpf(0), mpf(horizon)
    while t < end:
        series = [[value] for value in x]
        for k in range(order):
            rows = []
            for monomials in system:
                total = mpf(0)
                for coefficient, exponents in monomials:
                    product = [mpf(1)] + [mpf(0)] * k
                    for state, power in enumerate(exponents):
                        for _ in range(power):
                            product = [mp.fsum(product[j] * series[state][n - j] for j in range(n + 1))
                                       for n in range(k + 1)]
                    total += mpf(coefficient) * product[k]
                rows.append(total / (k + 1))
            for state, value in enumerate(rows):
                series[state].append(value)
        size = max(max(abs(row[order]), abs(row[order - 1]), mpf("1e-30")) for row in series)
        step = min(end - t, mpf("0.5") * (mpf("1e-32") / size) ** (mpf(1) / order))
        x = [mp.polyval(row[::-1], step) for row in series]
        t += step
    return x


def _monomial_text(coefficient, exponents):
    factors = [f"x{i}" for i, power in enumerate(exponents) for _ in range(power)]
    return " * ".join([f"({coefficient})", *factors])


def _polynomial_systems(dimension):
    exponents = st.lists(st.integers(0, dimension), min_size=0, max_size=2).map(
        lambda picks: tuple(sum(1 for p in picks if p == i + 1) for i in range(dimension)))
    monomial = st.tuples(_decimals(-0.8, 0.8, 2), exponents)
    rows = st.lists(monomial, min_size=1, max_size=3)
    return st.tuples(st.lists(rows, min_size=dimension, max_size=dimension),
                     st.lists(_decimals(-0.6, 0.6, 2), min_size=dimension, max_size=dimension),
                     _decimals(0.2, 1.2, 2))


@pytest.mark.serial
@pytest.mark.parametrize("dimension", [2, 3])
@settings(max_examples=12, derandomize=True, deadline=None)
@given(data=st.data())
def test_random_polynomial_systems_contain_high_precision_reference(dimension, data):
    system, initial, horizon = data.draw(_polynomial_systems(dimension))
    states = [f"x{i}" for i in range(dimension)]
    rhs = [" + ".join(_monomial_text(c, e) for c, e in monomials) for monomials in system]
    report = _enclose(states, rhs, initial, horizon)
    with mp.workdps(DIGITS):
        exact = _reference_polynomial(system, initial, horizon)
        _assert_contains(report, dict(zip(states, exact)))


@PROPERTY
@given(omega=_decimals(1.0, 3.0), horizon=_decimals(10.0, 40.0), x0=_decimals(-1.0, 1.0))
def test_long_forcing_horizon_keeps_trigonometric_arguments_tight(omega, horizon, x0):
    report = _enclose(["x"], ["sin(w * t) - x"], [x0], horizon, time_symbol="t", parameters={"w": omega})
    with mp.workdps(DIGITS):
        w, end, start = mpf(omega), mpf(horizon), mpf(x0)
        norm = 1 + w * w
        value = (start + w / norm) * mp.exp(-end) + (mp.sin(w * end) - w * mp.cos(w * end)) / norm
        _assert_contains(report, {"x": value})


def test_decimal_initial_state_and_horizon_are_enclosed_not_rounded():
    still = _enclose(["x"], ["0"], ["0.1"], "1")
    moving = _enclose(["x"], ["1"], ["0"], "0.3")
    with mp.workdps(DIGITS):
        _assert_contains(still, {"x": mpf("0.1")}, width=1e-15)
        _assert_contains(moving, {"x": mpf("0.3")}, width=1e-15)


def test_enclosure_is_deterministic():
    arguments = (["s", "i"], ["-b * s * i", "b * s * i - g * i"], ["0.9", "0.1"], "6")
    first = _enclose(*arguments, parameters={"b": "1.3", "g": "0.4"})
    assert first == _enclose(*arguments, parameters={"b": "1.3", "g": "0.4"})


@pytest.mark.parametrize("states, rhs, initial, horizon, codes", [
    (["x"], ["x * x"], ["1"], "2", {"ENCLOSURE_STEP_UNDERFLOW"}),
    (["x", "y"], ["-1", "log(x)"], ["1", "0"], "2", {"ENCLOSURE_DOMAIN_UNPROVEN"}),
    (["x", "y"], ["-1", "1 / x"], ["1", "0"], "2", {"ENCLOSURE_DOMAIN_UNPROVEN"}),
    (["x"], ["-sqrt(x)"], ["1"], "3", {"ENCLOSURE_DOMAIN_UNPROVEN"}),
    (["x"], ["log(x)"], ["-1"], "1", {"ENCLOSURE_DOMAIN_UNPROVEN"}),
    (["x"], ["abs(x)"], ["1"], "1", {"ENCLOSURE_UNSUPPORTED_OPERATOR"}),
    (["x"], ["min(x, 1)"], ["1"], "1", {"ENCLOSURE_UNSUPPORTED_OPERATOR"}),
])
def test_failures_are_typed_and_return_no_bounds(states, rhs, initial, horizon, codes):
    report = _enclose(states, rhs, initial, horizon, time_budget_ms=20000)
    assert report["status"] in codes, report
    assert "final" not in report


def test_budgets_are_typed():
    steps = _enclose(["x"], ["-x"], ["1"], "50", max_steps=3)
    clock = _enclose(["x"], ["-x"], ["1"], "50", time_budget_ms=0)
    for report in (steps, clock):
        assert report["status"] == "ENCLOSURE_BUDGET_EXHAUSTED" and "final" not in report


@pytest.mark.parametrize("change", [
    {"rhs": [{"kind": "symbol", "name": "unbound"}]},
    {"initial": ["1", "2"]},
    {"initial": ["one"]},
    {"horizon": "0"},
    {"order": 1},
    {"parameters": {"x": "1"}},
    {"unexpected": 1},
])
def test_malformed_requests_are_rejected(change):
    request = {"states": ["x"], "rhs": [{"kind": "symbol", "name": "x"}], "initial": ["1"], "horizon": "1", **change}
    with pytest.raises(ValueError):
        _native.py_enclose_flow(json.dumps(request))
