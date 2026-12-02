import ast
import json
import math

from hypothesis import given, strategies as st
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from invar_agent.ir.diagnostics import LoweringError
from invar_agent.ir.lower_uast import emit_python_kernel_from_sciir
from invar_agent.research.sciir_blueprint import sciir_to_research_blueprint
from invar_agent.research import meaningfulness as m
from invar_agent.research.blueprint_compiler import compile_and_preflight_blueprint
from invar_agent.research.claim_ledger import extract_claim_ledger, verify_claim_fidelity
from invar_agent.research.default_verification import _Kernel
from invar_agent.research.plan_errors import FormalizationError
from invar_agent.research.forcing import forcing_grid
from invar_agent.research.blueprint_parse import parse_blueprint
from invar_agent.research.state_machine import ResearchRunState, ResearchStateMachine
from invar_agent.research.stochastic_equilibrium import UnsupportedVerification, _Roundoff


def _peak(resistance):
    def rhs(_, y):
        voltage, current = y
        return current, 1.0 - voltage - resistance * current

    def stationary(_, y):
        return y[1]

    stationary.direction = -1
    sol = solve_ivp(rhs, (0, 8), (0, 0), rtol=1e-10, atol=1e-12, events=stationary)
    return sol.y_events[0][0][0]








def test_round5_inlined_tautology():
    # Bound on x makes this tautological only after resolving the observable.
    clauses = [{"id": "bounded", "expression": "observed <= 3", "obligation_class": "HYPOTHESIS_TARGET"}]
    evidence = {"observed": {"kind": "ALGEBRAIC", "expression": "x + 1"}}
    result = verify_claim_fidelity(extract_claim_ledger("Is observed <= 3?"), clauses, [],
                                   {"x": (0, 2), "observed": (0, 10)}, equations=evidence)
    assert [violation.code for violation in result] == ["TAUTOLOGICAL_TARGET"]
    detail = result[0].detail
    assert detail["inlined"] == "(x + 1) <= 3"
    assert detail["query_audit"]["query"] == "(not ((x + 1) <= 3))"
    assert "(check-sat)" in detail["query_audit"]["z3_queries"][0]


@pytest.mark.parametrize(("denominator", "status"), [
    ("x ** 2 + 1", "UNSAT"),
    ("x ** 2 - 1", "UNKNOWN"),
])
def test_unbounded_rational_claim(denominator, status):
    audit = {}
    assert m.solve_claim_query(f"not (x ** 2 / ({denominator}) <= 1.05)", {}, audit=audit).status == status
    assert "(check-sat)" in audit["z3_queries"][0]


def test_transcendental_nontriviality_uses_only_claim_bounds():
    query = "not (exp(x) <= 1.1)"
    assert m.solve_claim_query(query, {"x": (-2, 0)}, audit={}).status == "UNSAT"
    audit = {}
    assert m.solve_claim_query(query, {}, audit=audit).status == "UNKNOWN"
    assert audit["query"] == query and audit["claim_bounds"] == {} and not audit["z3_queries"]


@pytest.mark.parametrize("raises", [False, True])
def test_nontriviality_unknown_or_error_blocks(monkeypatch, raises):
    def fail(*args, **kwargs):
        if raises:
            raise ValueError("solver failure")
        return m.QueryResult(status="UNKNOWN", z3_tier_used="UNKNOWN")

    monkeypatch.setattr(m, "solve_query", fail)
    result = verify_claim_fidelity(extract_claim_ledger("Is x <= 3?"), [
        {"id": "ob", "expression": "x <= 3", "obligation_class": "HYPOTHESIS_TARGET"},
    ], [], {"x": (0, 4)})
    assert [violation.code for violation in result] == ["NONTRIVIALITY_UNDECIDED"]


@given(lo=st.floats(0.01, 10), width=st.floats(0, 10), p=st.sampled_from([-1.5, -0.5, 0.5, 1.5, 2.25]))
def test_fractional_power_encloses_positive_inputs(lo, width, p):
    hi = lo + width
    base_error = lo / 100
    checker = _Roundoff("def simulation_step(buf, dt):\n    pass", {}, {}, 1.0)
    node = ast.parse(f"x ** {p}", mode="eval").body
    (left, right), error = checker.expression(node, {"x": ((lo, hi), base_error)}, 0)
    for x in [lo, (lo + hi) / 2, hi]:
        assert left <= x**p <= right
        for dap in [-base_error, base_error]:
            assert math.isfinite(error) and abs((x + dap)**p - x**p) <= error


@pytest.mark.parametrize("box,error", [((-2, 2), 0), ((0, 3), 0), ((0.1, 3), 0.1)])
def test_fractional_power_requires_strictly_positive_box(box, error):
    checker = _Roundoff("def simulation_step(buf, dt):\n    pass", {}, {}, 1.0)
    with pytest.raises(UnsupportedVerification, match="RIGOROUS_ROUNDING_BOUND_UNAVAILABLE"):
        checker.expression(ast.parse("x ** -0.5", mode="eval").body, {"x": (box, error)}, 0)


@given(cap=st.floats(0, 5), user_bound=st.booleans())
def test_pilot_box_cannot_prove_claim_tautological(cap, user_bound):
    bounds = {"x": (0, 20)} if user_bound else {}
    prompt = "Is x <= 10?"
    graph = m.IhcgCompiler().compile_from_prompt(prompt, {
        "slots": [{"symbol": "x", "role": "DYNAMIC_STATE", "slot_idx": 0, "si_dim": [0] * 7}],
        "equations": {}, "environmental_assumptions": [], "quantifier_mode": "FORALL",
        "claim_bounds": bounds,
        "obligations": [{"id": "ob", "expression": "x <= 10", "provenance": {
            "origin": "USER_PROMPT", "span": [3, 10], "quote": "x <= 10", "thresholds": ["10"],
        }}],
    }, {"x": (0, cap)}, "ODE_PDE")
    assert graph.effective_claim_bounds() == bounds
    assert m.classify_contract_vacuity(graph).classification == "CONSTRAINING"


