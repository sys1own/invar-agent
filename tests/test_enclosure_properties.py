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
        "initial": [value if isinstance(value, list) else str(value) for value in initial],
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


# ---------------------------------------------------------------------------
# Rotating flows, ranged parameters and scheduled inputs
# ---------------------------------------------------------------------------


def _inside(interval, value):
    return mpf(interval[0]) <= value <= mpf(interval[1])


def _answer(report, name, value=None, width=1e-8):
    answer = report["queries"][name]
    assert answer["status"] == "ENCLOSED", (name, answer, report["status"])
    lo, hi = answer["value"]
    if value is not None:
        assert mpf(lo) <= value <= mpf(hi), (name, lo, mp.nstr(value, 25), hi)
    if width is not None:
        assert hi - lo <= width, (name, hi - lo)
    return lo, hi


def _query(name, op, body, **window):
    return {"id": name, "op": op, "body": _csel(_parse(body)), **window}


@PROPERTY
@given(omega=_decimals(1.0, 3.0), x0=_decimals(0.2, 2.0), horizon=_decimals(20.0, 60.0))
def test_many_periods_of_rotation_do_not_wrap(omega, x0, horizon):
    report = _enclose(["x", "v"], ["v", "-(w * w) * x"], [x0, "0"], horizon, parameters={"w": omega})
    with mp.workdps(DIGITS):
        w, t, a = mpf(omega), mpf(horizon), mpf(x0)
        _assert_contains(report, {"x": a * mp.cos(w * t), "v": -a * w * mp.sin(w * t)}, width=1e-9)


def _inner(low, high, share):
    return mpf(low) + (mpf(high) - mpf(low)) * mpf(share)


@PROPERTY
@given(rate=_decimals(0.2, 1.5), spread=st.sampled_from(["0.001", "0.01", "0.1"]), x0=_decimals(0.5, 2.0),
       horizon=_decimals(0.5, 3.0), share=_decimals(0.0, 1.0), start=_decimals(0.0, 1.0))
def test_ranged_rate_and_initial_state_cover_every_member(rate, spread, x0, horizon, share, start):
    with mp.workdps(DIGITS):
        rates = [rate, mp.nstr(mpf(rate) + mpf(spread), 12)]
        starts = [x0, mp.nstr(mpf(x0) + mpf(spread), 12)]
    report = _enclose(["x"], ["-k * x"], [starts], horizon, parameters={"k": rates})
    assert report["status"] == "ENCLOSED", report
    with mp.workdps(DIGITS):
        t = mpf(horizon)
        k, a = _inner(*rates, share), _inner(*starts, start)
        assert _inside(report["final"]["x"], a * mp.exp(-k * t))
        corners = [mpf(a) * mp.exp(-mpf(k) * t) for a in starts for k in rates]
        for value in corners:
            assert _inside(report["final"]["x"], value)
        lo, hi = report["final"]["x"]
        # The linear part of the dependence is carried exactly; the excess is second order in the box.
        assert mpf(hi) - mpf(lo) <= (max(corners) - min(corners)) * (1 + 4 * mpf(spread)) + mpf("1e-9")


def test_a_point_given_as_a_box_equals_the_point():
    point = _enclose(["x"], ["-k * x"], ["1"], "2", parameters={"k": "0.7"})
    boxed = _enclose(["x"], ["-k * x"], ["1"], "2", parameters={"k": ["0.7", "0.7"]})
    assert point == boxed


@pytest.mark.serial
@pytest.mark.parametrize("dimension", [2, 3])
@settings(max_examples=8, derandomize=True, deadline=None)
@given(data=st.data())
def test_random_polynomial_systems_with_a_ranged_coefficient(dimension, data):
    system, initial, horizon = data.draw(_polynomial_systems(dimension))
    low = data.draw(_decimals(-0.5, 0.4, 2))
    high = f"{float(low) + 0.05:.2f}"
    share = data.draw(_decimals(0.0, 1.0))
    states = [f"x{i}" for i in range(dimension)]
    rhs = [" + ".join(_monomial_text(c, e) for c, e in monomials) for monomials in system]
    rhs[0] += " + p * x0"
    integrand = f"x0 * x{dimension - 1}"
    report = _enclose(states, rhs, initial, horizon, parameters={"p": [low, high]},
                      queries=[_query("area", "integral", integrand), _query("top", "max", "x0")])
    assert report["status"] == "ENCLOSED", report
    with mp.workdps(DIGITS):
        value = _inner(low, high, share)
        unit = lambda *on: tuple(sum(1 for i in on if i == j) for j in range(dimension + 1))
        augmented = [[(c, (*e, 0)) for c, e in monomials] for monomials in system]
        augmented[0] = augmented[0] + [(value, unit(0))]
        augmented.append([("1", unit(0, dimension - 1))])
        exact = _reference_polynomial(augmented, [*initial, "0"], horizon)
        for name, member in zip(states, exact):
            assert _inside(report["final"][name], member), name
        _answer(report, "area", exact[dimension], width=None)
        top = report["queries"]["top"]["value"]
        assert mpf(top[1]) >= max(exact[0], mpf(initial[0]))


def _scheduled(rate, x0, cuts, inputs):
    """Closed form of ``x' = u - a x`` for a piecewise-constant ``u``: values at the breakpoints."""
    a, x, values = mpf(rate), mpf(x0), [mpf(x0)]
    for (start, end), u in zip(zip(cuts, cuts[1:]), inputs):
        level = mpf(u) / a
        x = level + (x - level) * mp.exp(-a * (_instant(end) - _instant(start)))
        values.append(x)
    return values


def _instant(text):
    top, _, bottom = text.partition("/")
    return mpf(top) / mpf(bottom or "1")


@PROPERTY
@given(rate=_decimals(0.2, 2.0), x0=_decimals(-1.0, 1.0),
       inputs=st.lists(_decimals(-2.0, 2.0), min_size=4, max_size=4),
       cuts=st.sampled_from([("0", "1/3", "1", "2.5", "4"), ("0", "0.1", "2/7", "5", "11/2"),
                             ("0", "1", "2", "3", "10/3")]))
def test_scheduled_input_contains_closed_form_across_breakpoints(rate, x0, inputs, cuts):
    forcing = [{"t_start": a, "t_end": b, "values": {"u": u}} for a, b, u in zip(cuts, cuts[1:], inputs)]
    queries = [_query("top", "max", "x"), _query("bottom", "min", "x"), _query("inside", "point", "x", t_start=cuts[2]),
               _query("area", "integral", "x"), _query("dose", "integral", "u", t_start=cuts[1], t_end=cuts[3]),
               _query("late", "final", "x", t_end=cuts[3])]
    report = _enclose(["x"], ["u - a * x"], [x0], cuts[-1], parameters={"a": rate}, forcing=forcing, queries=queries)
    with mp.workdps(DIGITS):
        values = _scheduled(rate, x0, cuts, inputs)
        _assert_contains(report, {"x": values[-1]})
        # The flow is monotone on every segment, so the extremes sit at breakpoints.
        _answer(report, "top", max(values))
        _answer(report, "bottom", min(values))
        _answer(report, "inside", values[2])
        _answer(report, "late", values[3])
        durations = [_instant(b) - _instant(a) for a, b in zip(cuts, cuts[1:])]
        a = mpf(rate)
        # Integrating x' = u - a x gives a * integral(x) = integral(u) - (x_end - x_start).
        total = (mp.fsum(mpf(u) * d for u, d in zip(inputs, durations)) - (values[-1] - values[0])) / a
        _answer(report, "area", total)
        _answer(report, "dose", mpf(inputs[1]) * durations[1] + mpf(inputs[2]) * durations[2])


# ---------------------------------------------------------------------------
# Reductions
# ---------------------------------------------------------------------------


def _wave_extremes(a, b, start, end):
    """Largest and smallest value of ``a cos t + b sin t`` on ``[start, end]``."""
    phase = mp.atan2(b, a)
    first = int(mp.ceil((start - phase) / mp.pi))
    last = int(mp.floor((end - phase) / mp.pi))
    instants = [start, end] + [phase + k * mp.pi for k in range(first, last + 1)]
    values = [a * mp.cos(t) + b * mp.sin(t) for t in instants]
    return max(values), min(values)


@PROPERTY
@given(x0=_decimals(-2.0, 2.0), v0=_decimals(-2.0, 2.0), start=_decimals(0.0, 3.0), length=_decimals(0.3, 9.0))
def test_windowed_extremes_of_an_oscillator(x0, v0, start, length):
    end = f"{float(start) + float(length):.3f}"
    queries = [_query(name, op, "x", t_start=start, t_end=end)
               for name, op in (("top", "max"), ("bottom", "min"), ("size", "peak_abs"))]
    report = _enclose(["x", "v"], ["v", "-x"], [x0, v0], "13", queries=queries)
    assert report["status"] == "ENCLOSED", report
    with mp.workdps(DIGITS):
        top, bottom = _wave_extremes(mpf(x0), mpf(v0), mpf(start), mpf(end))
        _answer(report, "top", top)
        _answer(report, "bottom", bottom)
        _answer(report, "size", max(abs(top), abs(bottom)))


@PROPERTY
@given(rate=_decimals(0.2, 2.0), x0=_decimals(0.6, 3.0), at=_decimals(0.1, 3.9))
def test_derived_bodies_point_final_and_integral(rate, x0, at):
    queries = [
        _query("hump", "max", "x * (1 - x)"),
        _query("now", "point", "x * x + 1", t_start=at),
        _query("last", "final", "1 / (1 + x)"),
        _query("area", "integral", "x", t_start=at),
        _query("energy", "integral", "x * x", t_end=at),
    ]
    report = _enclose(["x"], ["-k * x"], [x0], "40", parameters={"k": rate}, queries=queries)
    assert report["status"] == "ENCLOSED", report
    with mp.workdps(DIGITS):
        k, a, t, end = mpf(rate), mpf(x0), mpf(at), mpf(40)
        value = lambda s: a * mp.exp(-k * s)
        _answer(report, "hump", mpf("0.25"))  # an interior maximum: x passes one half
        _answer(report, "now", value(t) ** 2 + 1)
        _answer(report, "last", 1 / (1 + value(end)))
        _answer(report, "area", (value(t) - value(end)) / k)
        _answer(report, "energy", (a * a - value(t) ** 2) / (2 * k))


@PROPERTY
@given(rate=_decimals(0.2, 2.0), x0=_decimals(1.0, 3.0), level=_decimals(0.05, 0.9))
def test_first_time_of_a_decay_threshold(rate, x0, level):
    queries = [_query("falls", "first_time", "c - x"), _query("rises", "first_time", "x - 4"),
               _query("already", "first_time", "x - c")]
    report = _enclose(["x"], ["-k * x"], [x0], "20", parameters={"k": rate, "c": level}, queries=queries)
    with mp.workdps(DIGITS):
        _answer(report, "falls", mp.log(mpf(x0) / mpf(level)) / mpf(rate))
    assert report["queries"]["rises"] == {"status": "EVENT_PROVEN_ABSENT"}
    assert report["queries"]["already"]["value"] == [0.0, 0.0]


@PROPERTY
@given(deficit=st.sampled_from(["1e-3", "1e-6", "1e-9"]), start=_decimals(0.0, 1.0))
def test_a_brief_excursion_is_not_reported_absent(deficit, start):
    report = _enclose(["x", "v"], ["v", "-x"], ["0", "1"], "12",
                      queries=[_query("peak", "first_time", f"x - (1 - {deficit})", t_start=start)])
    with mp.workdps(DIGITS):
        _answer(report, "peak", mp.asin(1 - mpf(deficit)), width=1e-6)


def test_a_margin_tangent_to_zero_stays_undecided():
    report = _enclose(["x", "v"], ["v", "-x"], ["0", "1"], "6",
                      queries=[_query("graze", "first_time", "x - 1"), _query("top", "max", "x")])
    graze = report["queries"]["graze"]
    assert graze["status"] == "EVENT_UNDECIDED", graze
    with mp.workdps(DIGITS):
        assert 1.5 < graze["lower"] and mpf(graze["lower"]) <= mp.pi / 2
        _answer(report, "top", mpf(1))


@PROPERTY
@given(low=_decimals(0.3, 1.0), spread=st.sampled_from(["0.001", "0.05"]), share=_decimals(0.0, 1.0))
def test_reductions_over_a_ranged_rate_cover_every_member(low, spread, share):
    with mp.workdps(DIGITS):
        high = mp.nstr(mpf(low) + mpf(spread), 12)
    queries = [_query("falls", "first_time", "0.5 - x"), _query("area", "integral", "x"),
               _query("hump", "max", "x * (1 - x / 3)"), _query("bottom", "min", "x")]
    report = _enclose(["x"], ["-k * x"], ["2"], "5", parameters={"k": [low, high]}, queries=queries)
    assert report["status"] == "ENCLOSED", report
    with mp.workdps(DIGITS):
        k, end = _inner(low, high, share), mpf(5)
        _answer(report, "falls", mp.log(4) / k, width=None)
        _answer(report, "area", 2 * (1 - mp.exp(-k * end)) / k, width=None)
        # Every member reaches 3/4; the excess width is of second order in the box.
        _answer(report, "hump", mpf("0.75"), width=float(4 * mpf(spread) ** 2 + mpf("1e-5")))
        _answer(report, "bottom", 2 * mp.exp(-k * end), width=None)


def test_instants_and_zero_length_windows():
    queries = [_query("a", "max", "x", t_start="1", t_end="1"), _query("b", "integral", "x", t_start="1", t_end="1"),
               _query("c", "point", "x", t_start="0"), _query("d", "final", "x"),
               _query("e", "first_time", "x - 2", t_start="1/3", t_end="1/3")]
    report = _enclose(["x"], ["1"], ["0"], "3", queries=queries)
    answers = report["queries"]
    assert answers["b"]["value"] == [0.0, 0.0] and answers["c"]["value"] == [0.0, 0.0]
    assert answers["e"] == {"status": "EVENT_PROVEN_ABSENT"}
    with mp.workdps(DIGITS):
        _answer(report, "a", mpf(1))
        _answer(report, "d", mpf(3))


def test_a_query_failure_does_not_discard_the_flow():
    queries = [_query("bad", "max", "log(x - 0.5)"), _query("good", "final", "x"), _query("later", "period", "x"),
               _query("odd", "max", "abs(x)"), _query("sum", "integral", "abs(x)")]
    report = _enclose(["x"], ["-x"], ["1"], "3", queries=queries)
    assert report["status"] == "ENCLOSED" and "final" in report
    statuses = {name: answer["status"] for name, answer in report["queries"].items()}
    assert statuses == {"bad": "ENCLOSURE_DOMAIN_UNPROVEN", "good": "ENCLOSED",
                        "later": "ENCLOSURE_UNSUPPORTED_OPERATOR", "odd": "ENCLOSURE_UNSUPPORTED_OPERATOR",
                        "sum": "ENCLOSURE_UNSUPPORTED_OPERATOR"}
    assert all("value" not in a for a in report["queries"].values() if a["status"] != "ENCLOSED")


def test_a_failed_flow_keeps_only_what_was_already_proven():
    queries = [_query("seen", "first_time", "x - 2"), _query("early", "max", "x", t_end="0.5"),
               _query("whole", "max", "x"), _query("end", "final", "x")]
    report = _enclose(["x"], ["x * x"], ["1"], "2", queries=queries, time_budget_ms=20000)
    assert report["status"] == "ENCLOSURE_STEP_UNDERFLOW" and "final" not in report
    answers = report["queries"]
    with mp.workdps(DIGITS):
        _answer(report, "seen", mpf("0.5"))
        _answer(report, "early", mpf(2))
    assert answers["whole"]["status"] == answers["end"]["status"] == report["status"]
    assert "value" not in answers["whole"] and "value" not in answers["end"]


def test_a_scheduled_input_may_only_appear_in_an_integrand():
    forcing = [{"t_start": "0", "t_end": "1", "values": {"u": "1"}}, {"t_start": "1", "t_end": "2", "values": {"u": "3"}}]
    report = _enclose(["x"], ["u"], ["0"], "2", forcing=forcing,
                      queries=[_query("jump", "max", "u * x"), _query("work", "integral", "u * x")])
    assert report["queries"]["jump"]["status"] == "ENCLOSURE_UNSUPPORTED_OPERATOR"
    with mp.workdps(DIGITS):
        # x = t, then 1 + 3 (t - 1).
        _answer(report, "work", mpf("0.5") + 3 * (1 + mpf("1.5")))


def _segment(start, end, **values):
    return {"t_start": start, "t_end": end, "values": values or {"u": "1"}}


@pytest.mark.parametrize("change", [
    {"forcing": [_segment("0", "0.5")]},
    {"forcing": [_segment("0", "0.4"), _segment("0.5", "1")]},
    {"forcing": [_segment("0", "0.5"), _segment("0.5", "1", w="1")]},
    {"forcing": [_segment("0", "1", x="1")]},
    {"parameters": {"k": ["2", "1"]}},
    {"queries": [{"id": "a", "op": "max", "body": {"kind": "symbol", "name": "x"}, "t_end": "2"}]},
    {"queries": [{"id": "a", "op": "point", "body": {"kind": "symbol", "name": "x"}}]},
    {"queries": [{"id": "a", "op": "max", "body": {"kind": "symbol", "name": "y"}}]},
    {"queries": [{"id": "a", "op": "final", "body": {"kind": "symbol", "name": "x"}}] * 2},
    {"queries": [{"id": "a", "op": "mean", "body": {"kind": "symbol", "name": "x"}}]},
    {"queries": [{"id": "a", "op": "point", "body": {"kind": "symbol", "name": "x"}, "t_start": "0.5"},
                 {"id": "b", "op": "point", "body": {"kind": "symbol", "name": "x"},
                  "t_start": "0.5000000000000000000001"}]},
])
def test_malformed_schedules_and_queries_are_rejected(change):
    request = {"states": ["x"], "rhs": [{"kind": "symbol", "name": "x"}], "initial": ["1"], "horizon": "1", **change}
    with pytest.raises(ValueError):
        _native.py_enclose_flow(json.dumps(request))
