"""Pass 1 expression grammar & AST property tests (Section 5.1, 9.2)."""
from __future__ import annotations

from hypothesis import given, settings, strategies as st
import pytest

from invar_agent.ir.expr_ast import Binary, Call, Const, Sym, Unary, canonicalize, parse_expr, render_expr
from invar_agent.nl.expressions import parse_and_validate_expr, parse_lhs, render_for_sciir


def test_bare_log_rejected_with_valid_options() -> None:
    val, diags = parse_and_validate_expr("log(x)", declared_symbols=frozenset({"x"}))
    assert val is None
    assert diags[0].error_code == "E_AMBIGUOUS_LOG_BASE"
    assert diags[0].valid_options == ["ln(x)", "log10(x)"]


def test_rhs_derivative_and_latex_and_dunder_rejected() -> None:
    for bad, expected in (
        ("d(x)/dt + 1", "E_UNSUPPORTED_SYNTAX"),
        (r"\frac{x}{2}", "E_UNSUPPORTED_SYNTAX"),
        ("x__lag1 + 1", "E_RESERVED_IDENTIFIER"),
        ("2x + 1", "E_PARSE_SYNTAX"),
        ("x + y", "E_UNDEFINED_SYMBOL"),
        ("sin(x, y)", "E_PARSE_SYNTAX"),
        ("unknown_fn(x)", "E_UNSUPPORTED_SYNTAX"),
    ):
        val, diags = parse_and_validate_expr(bad, declared_symbols=frozenset({"x"}))
        assert val is None, bad
        assert any(d.error_code == expected for d in diags), (bad, diags)


def test_lag_rewrite_and_lhs_parsing() -> None:
    lhs, diags = parse_lhs("y_out[n]", form="discrete_recurrence", independent_var="n", eq_id="eq_1")
    assert not diags and lhs is not None and lhs.target == "y_out"

    val, diags = parse_and_validate_expr(
        "0.5 * x_in[n] + 0.25 * x_in[n-1] - 0.1 * y_out[n-2]",
        declared_symbols=frozenset({"x_in", "y_out"}),
        independent_var="n",
        allow_lags=True,
    )
    assert not diags and val is not None
    assert ("x_in", 1) in val.lag_refs
    assert ("y_out", 2) in val.lag_refs
    assert "x_in__lag1" in val.normalized_text

    # Disallowed outside recurrence
    val2, diags2 = parse_and_validate_expr("x_in[n-1]", declared_symbols=frozenset({"x_in"}), allow_lags=False)
    assert val2 is None and diags2[0].error_code == "E_UNSUPPORTED_SYNTAX"


def test_heaviside_and_ln_rendering_for_sciir() -> None:
    val, diags = parse_and_validate_expr("ln(x) + heaviside(x - 1) + x^2.0", declared_symbols=frozenset({"x"}))
    assert not diags and val is not None
    sci = render_for_sciir(val.ast)
    assert "log(" in sci and "step(" in sci and "heaviside" not in sci


def test_depth_and_size_limits() -> None:
    val, diags = parse_and_validate_expr("(" * 70 + "x" + ")" * 70, declared_symbols=frozenset({"x"}))
    assert val is None and diags[0].error_code == "E_PARSE_SYNTAX"

    val2, diags2 = parse_and_validate_expr("x + " * 1200 + "x", declared_symbols=frozenset({"x"}))
    assert val2 is None and diags2[0].error_code == "E_PARSE_SYNTAX"


# Property test: random AST render -> parse -> canonicalize is identity
_leaf_expr = st.one_of(
    st.integers(min_value=1, max_value=20).map(lambda n: Const(num=str(n), den="1")),
    st.sampled_from(["x", "y", "z"]).map(lambda s: Sym(name=s)),
)


def _build_expr_strategy():
    return st.recursive(
        _leaf_expr,
        lambda children: st.one_of(
            children.map(lambda a: Unary(op="neg", arg=a)),
            st.tuples(st.sampled_from(["add", "sub", "mul", "div"]), children, children).map(
                lambda t: Binary(op=t[0], lhs=t[1], rhs=t[2])
            ),
            st.tuples(st.sampled_from(["sin", "cos", "exp", "abs"]), children).map(
                lambda t: Call(fn=t[0], args=(t[1],))
            ),
        ),
        max_leaves=8,
    )


@settings(max_examples=40, deadline=None)
@given(expr=_build_expr_strategy())
def test_random_ast_render_parse_identity(expr) -> None:
    c1 = canonicalize(expr)
    rendered = render_expr(c1, "formal")
    c2 = canonicalize(parse_expr(rendered, "formal"))
    assert c1 == c2
