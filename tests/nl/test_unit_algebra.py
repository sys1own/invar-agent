"""Unit & scale algebra tests (Section 5.2, S0.5, NL-F02)."""
from __future__ import annotations

from fractions import Fraction
import math

import pytest

from invar_agent.ir.unit_algebra import (
    UnitAlgebraError,
    build_symbol_unit_map,
    rewrite_expression_units,
)
from invar_agent.ir.units import parse_unit, sci_to_builder


def _eval_formal(expr_text: str, env: dict[str, float]) -> float:
    from invar_agent.ir.expr_ast import Binary, Call, Const, Sym, Unary, parse_expr

    tree = parse_expr(expr_text, "formal")
    fns = {"ln": math.log, "log": math.log, "log10": math.log10, "exp": math.exp, "sqrt": math.sqrt}

    def go(n):
        if isinstance(n, Const):
            return float(n.as_fraction())
        if isinstance(n, Sym):
            return env[n.name]
        if isinstance(n, Unary):
            return -go(n.arg)
        if isinstance(n, Binary):
            a, b = go(n.lhs), go(n.rhs)
            if n.op == "add":
                return a + b
            if n.op == "sub":
                return a - b
            if n.op == "mul":
                return a * b
            if n.op == "div":
                return a / b
            if n.op == "pow":
                return a ** b
            raise AssertionError(f"Unhandled op {n.op}")
        if isinstance(n, Call):
            return fns[n.fn](*(go(a) for a in n.args))
        raise AssertionError(f"Unhandled node {n}")

    return go(tree)


def test_section_5_2_dimension_vectors_and_scales() -> None:
    cases = [
        ("uF/cm^2", (-1, -4, 4, 2, 0, 0, 0), (-4, -1, 4, 2, 0, 0, 0), Fraction(1, 100)),
        ("mol/(m^3*s)", (0, -3, -1, 0, 0, 1, 0), (-3, 0, -1, 0, 0, 1, 0), Fraction(1)),
        ("V", (1, 2, -3, -1, 0, 0, 0), (2, 1, -3, -1, 0, 0, 0), Fraction(1)),
        ("Pa", (1, -1, -2, 0, 0, 0, 0), (-1, 1, -2, 0, 0, 0, 0), Fraction(1)),
    ]
    for label, sci_exp, bld_exp, scale in cases:
        up = parse_unit(label)
        assert tuple(int(x) for x in up.dim) == sci_exp
        assert tuple(int(x) for x in sci_to_builder(up.dim)) == bld_exp
        assert up.scale == scale


def test_mixed_scale_addition_150_mV_plus_1_V() -> None:
    syms = build_symbol_unit_map({"v_mv": "mV", "v_v": "V"})
    res = rewrite_expression_units("v_mv + v_v", "V", syms)
    val = _eval_formal(res.rendered, {"v_mv": 150.0, "v_v": 1.0})
    assert math.isclose(val, 1.15, rel_tol=1e-12)


def test_walkthrough1_exact_three_factors_and_numerics() -> None:
    syms = build_symbol_unit_map({
        "delta_psi_base": "mV",
        "delta_psi_half": "mV",
        "delta_pH": "1",
        "T": "K",
        "R": "J/(mol*K)",
        "F_far": "C/mol",
        "n_H": "1",
        "dG_ATP": "kJ/mol",
        "PMF_half": "V",
        "net_drive_half": "J/mol",
    })
    r_half = rewrite_expression_units("0.5 * delta_psi_base", "mV", syms)
    assert not r_half.changed

    r_pmf = rewrite_expression_units(
        "delta_psi_half + (ln(10) * R * T / F_far) * delta_pH", "V", syms
    )
    assert [c.factor for c in r_pmf.conversions] == ["1000", "1/1000"]

    r_drive = rewrite_expression_units("n_H * F_far * PMF_half - dG_ATP", "J/mol", syms)
    assert [c.factor for c in r_drive.conversions] == ["1000"]

    env = {
        "delta_psi_base": 150.0,
        "delta_pH": 0.6,
        "T": 310.15,
        "R": 8.314462618,
        "F_far": 96485.33212,
        "n_H": 4.0,
        "dG_ATP": 50.101,
    }
    env["delta_psi_half"] = _eval_formal(r_half.rendered, env)
    env["PMF_half"] = _eval_formal(r_pmf.rendered, env)
    env["net_drive_half"] = _eval_formal(r_drive.rendered, env)
    assert math.isclose(env["PMF_half"], 0.11192424, rel_tol=1e-6)
    assert math.isclose(env["net_drive_half"], -6904.81, rel_tol=1e-5)


def test_affine_temperature_rules_and_delta_degC() -> None:
    syms = build_symbol_unit_map({"T_C": "degC", "T_C2": "degC", "R": "J/(mol*K)"})

    # Explicit offset T_C + 273.15 gives K without double-adding 273.15
    r_explicit = rewrite_expression_units("T_C + 273.15", "K", syms)
    assert math.isclose(_eval_formal(r_explicit.rendered, {"T_C": 37.0}), 310.15, rel_tol=1e-12)

    # Implicit conversion inside product R * T_C converts T_C to absolute K
    r_prod = rewrite_expression_units("R * T_C", "J/mol", syms)
    assert math.isclose(
        _eval_formal(r_prod.rendered, {"T_C": 37.0, "R": 8.314462618}),
        8.314462618 * 310.15,
        rel_tol=1e-12,
    )

    # Adding two affine temperatures is rejected
    with pytest.raises(UnitAlgebraError) as exc_info:
        rewrite_expression_units("T_C + T_C2", "K", syms)
    assert exc_info.value.code == "E_AFFINE_UNIT_CALCULUS"

    # delta_degC and compound degC
    up_dc = parse_unit("delta_degC")
    assert up_dc.kind == "linear" and up_dc.scale == Fraction(1)
    up_df = parse_unit("delta_degF")
    assert up_df.kind == "linear" and up_df.scale == Fraction(5, 9)
    up_comp = parse_unit("J/(kg*degC)")
    assert up_comp.kind == "linear"
    assert "UNIT_AFFINE_TREATED_AS_DELTA" in up_comp.advisories


def test_dimensional_mismatch_and_unknown_unit() -> None:
    syms = build_symbol_unit_map({"x": "m", "t": "s"})
    with pytest.raises(UnitAlgebraError) as exc_info:
        rewrite_expression_units("x + t", "m", syms)
    assert exc_info.value.code == "E_DIMENSIONAL_MISMATCH"

    with pytest.raises(UnitAlgebraError) as exc_info2:
        build_symbol_unit_map({"p": "furlongs_per_fortnight"})
    assert exc_info2.value.code == "E_UNIT_UNKNOWN"
