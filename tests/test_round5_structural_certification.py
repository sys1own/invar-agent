import ast
import json
import math

from hypothesis import given, strategies as st
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from invar_agent.ir.diagnostics import LoweringError
from invar_agent.ir.lower_uast import emit_python_kernel_from_sciir, sciir_to_research_blueprint
from invar_agent.ir.staged_synthesizer import StagedSciIRSynthesizer
from invar_agent.research import meaningfulness as m
from invar_agent.research.blueprint_compiler import compile_and_preflight_blueprint
from invar_agent.research.claim_ledger import extract_claim_ledger, verify_claim_fidelity
from invar_agent.research.default_verification import _Kernel
from invar_agent.research.formalization import FormalizationError
from invar_agent.research.forcing import forcing_grid
from invar_agent.research.planner import generate_plan_with_feasibility, parse_blueprint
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


@pytest.mark.parametrize("reduction", [None, "TRAJECTORY_FINAL", "TRAJECTORY_MAX"])
async def test_round5_rlc_mode2a(reduction, tmp_path):
    # L=1 H, C=1 F, and a 1 V step reproduce the audit's rounded ground truth.
    assert _peak(0.2) == pytest.approx(1.7292, abs=5e-5)
    assert brentq(lambda r: _peak(r) - 1.25, 0.2, 1.0) == pytest.approx(0.8074, abs=5e-5)
    quote = "v_peak <= 1.25"
    prompt = f"Is the peak voltage {quote} V for R in [0.2, 1.0] over 12 seconds?"
    start = prompt.index(quote)

    def symbol(name, role, units, value, domain=None):
        return dict(name=name, display_symbol=name, role=role, initial_or_default=value,
                    dimension={"unit_label": units}, domain=domain)

    table = dict(ir_id="series_rlc", archetype="PARAM_SWEEP", domain="ENGINEERING_CTRL", symbols=[
        symbol("v_c", "STATE", "V", 0),
        symbol("current", "STATE", "A", 0),
        symbol("R", "CONTROL_PARAM", "ohm", 0.2, {"lo": 0.2, "hi": 1.0}),
        symbol("L", "CONSTANT", "H", 1),
        symbol("C", "CONSTANT", "F", 1),
        symbol("V_in", "CONSTANT", "V", 1),
        symbol("v_peak", "DERIVED_OBSERVABLE", "V", 0),
    ])
    body = dict(
        dynamics_or_residuals=[
            dict(target="v_c", expr_text="current / C", semantics="DERIVATIVE"),
            dict(target="current", expr_text="(V_in - v_c - R * current) / L", semantics="DERIVATIVE"),
        ],
        observables=[dict(target="v_peak", expr_text="v_c" if reduction == "TRAJECTORY_MAX" else "max(v_c, 0.0)",
                          semantics="ASSIGN", reduction=reduction)],
        obligations=[dict(id="peak", lhs_text="v_peak", comparator="<=", rhs_text="1.25",
                          provenance=dict(origin="USER_PROMPT", span=[start, start + len(quote)],
                                          quote=quote, thresholds=["1.25"]))],
        config=dict(kind="ode_pde", t_span=[0, 12], sample_points=240),
    )
    responses = iter([table, body])

    async def fake(*_):
        return json.dumps(next(responses))

    async def interpreter(_):
        return json.dumps({"question_kind": "POLAR", "blueprint": None})

    async def plan():
        nonlocal responses
        responses = iter([table, body])
        return await generate_plan_with_feasibility(
            prompt, llm_complete=interpreter, staged_llm_call=fake, fallback=False,
        )

    staged = await StagedSciIRSynthesizer(fake, check_dimensions=True).synthesize(prompt)
    assert staged.frozen_table.archetype.value == "ODE_PDE"
    if reduction != "TRAJECTORY_MAX":
        assert staged.sealed is None
        assert staged.reason_code.value == "CLAIM_TEMPORAL_SCOPE_UNBOUND", staged.diagnostics
        with pytest.raises(FormalizationError, match="CLAIM_TEMPORAL_SCOPE_UNBOUND"):
            await plan()
        return
    assert staged.sealed is not None, staged.diagnostics
    assert any(entry.id == "ARCHETYPE_PROMOTION" for entry in staged.sealed.ir.assumptions_ledger)
    blueprint = sciir_to_research_blueprint(staged.sealed, user_prompt=prompt)
    pack = blueprint["ihcg_evidence"]
    assert pack["domain"]["v_c"][1] >= _peak(0.2)
    assert "v_c" not in pack["evidence"]["claim_bounds"]
    checked = compile_and_preflight_blueprint(blueprint, pack, question=prompt)
    assert checked.ok, checked.error_summary()
    planned = await plan()
    assert planned["source"] == "llm_staged_sciir"
    result = await ResearchStateMachine(tmp_path).run(planned["blueprint"])
    assert result.epistemic_verdict == "VERIFIED_FALSIFICATION", (
        result.status, result.meaningfulness_certificate,
    )
    assert result.meaningfulness_certificate.falsification_certificate.mode == "MODE2A_COUNTEREXAMPLE"


@pytest.mark.parametrize("reduction", ["TRAJECTORY_MAX", "TRAJECTORY_MIN", "TRAJECTORY_FINAL"])
async def test_time_free_reduction_retries_with_plain_predicate(reduction, tmp_path):
    quote = "Can the ideal actuator disk reach Cp >= 0.65?"
    table = dict(ir_id="actuator_disk", archetype="PARAM_SWEEP", domain="MATHEMATICS", symbols=[
        dict(name="a", role="CONTROL_PARAM", dimension={"unit_label": "1"},
             initial_or_default=0.3, domain={"lo": 0, "hi": 0.5}),
        dict(name="Cp", role="DERIVED_OBSERVABLE", dimension={"unit_label": "1"},
             initial_or_default=0, domain={"lo": 0, "hi": 1}),
    ])
    observable = dict(target="Cp", expr_text="4*a*(1-a)**2", semantics="ASSIGN")
    body = dict(observables=[observable], obligations=[
        dict(id="target", lhs_text="Cp", comparator=">=", rhs_text="0.65",
             provenance=dict(origin="USER_PROMPT", quote=quote)),
    ])
    responses = iter([table, {**body, "observables": [{**observable, "reduction": reduction}]}, body])
    diagnostic = "TRAJECTORY_REDUCTION_REQUIRES_DIFFERENTIATED_STATE"
    messages_seen = []

    async def fake(messages, *_):
        messages_seen.append(json.dumps(messages))
        return json.dumps(next(responses))

    staged = await StagedSciIRSynthesizer(fake, check_dimensions=True).synthesize(quote)
    assert staged.sealed is not None, staged.diagnostics
    assert staged.pass2_attempts == 2
    assert diagnostic in messages_seen[2] and reduction in messages_seen[2]
    assert staged.sealed.ir.observables[0].reduction is None
    blueprint = sciir_to_research_blueprint(staged.sealed, user_prompt=quote)
    pack = blueprint["ihcg_evidence"]
    assert pack["evidence"]["obligations"][0]["expression"] == "Cp >= 0.65"
    assert pack["evidence"]["equations"]["Cp"]["kind"] == "ALGEBRAIC"
    invalid = staged.sealed.ir.model_copy(update={"observables": [
        staged.sealed.ir.observables[0].model_copy(update={"reduction": reduction}),
    ]})
    with pytest.raises(LoweringError, match=diagnostic):
        emit_python_kernel_from_sciir(invalid)
    result = await ResearchStateMachine(tmp_path).run(parse_blueprint(blueprint))
    assert result.epistemic_verdict == "VERIFIED_FALSIFICATION"
    assert result.meaningfulness_certificate.falsification_certificate.mode == "MODE1_DEDUCTIVE_MUS"


async def test_production_lowering_pins_pulse_breakpoints(tmp_path):
    def symbol(name, role, value, domain=None):
        return dict(name=name, role=role, initial_or_default=value,
                    dimension={"unit_label": "1"}, domain=domain)

    table = dict(ir_id="pulse", archetype="ODE_PDE", domain="MATHEMATICS", symbols=[
        symbol("x", "STATE", 5),
        symbol("t", "INDEPENDENT_VAR", 0),
        symbol("onset", "CONSTANT", 1.1),
        symbol("offset", "CONSTANT", 2.3),
        symbol("gain", "CONSTANT", 0.8),
        symbol("k", "CONTROL_PARAM", 0.5, {"lo": 0.2, "hi": 0.8}),
    ])
    body = dict(dynamics_or_residuals=[
        dict(target="x", expr_text="-k*x*(gain if onset <= t < offset else 0)", semantics="DERIVATIVE")
    ], obligations=[dict(id="depletion", lhs_text="x", comparator="<=", rhs_text="3",
                         provenance=dict(origin="USER_PROMPT", quote="Is x <= 3?"))],
        config=dict(kind="ode_pde", t_span=[0, 2.3], sample_points=33))
    responses = iter([table, body])

    async def fake(*_):
        return json.dumps(next(responses))

    prompt = "The square pulse ends at t=2.3 seconds. Evaluate the final state at t=4 seconds. Is x <= 3?"
    staged = await StagedSciIRSynthesizer(fake).synthesize(prompt)
    assert staged.sealed is not None, staged.diagnostics
    blueprint = sciir_to_research_blueprint(staged.sealed, user_prompt=prompt)
    pack = blueprint["ihcg_evidence"]
    graph = m.IhcgCompiler().compile_from_prompt(prompt, pack["evidence"], pack["domain"], pack["archetype"],
                                                question_kind="MIXED")
    schedule = graph.forcing_schedule
    assert schedule is not None
    assert [(s.t_start, s.t_end) for s in schedule.segments] == [("0", "11/10"), ("11/10", "23/10"), ("23/10", "4")]
    assert " if " not in graph.equations["d_x_dt"].expression
    assert schedule.symbols[0] in pack["evidence"]["equations"]["d_x_dt"]["expression"]
    contract = blueprint["contracts"][0]
    dt, steps = contract["dt"], contract["steps"]
    slots = blueprint["variable_map"]
    coarse = list(forcing_grid(schedule, slots, dt, steps))
    fine = list(forcing_grid(schedule, slots, dt / 2, steps * 2))
    assert fine == [(count * 2, values) for count, values in coarse]
    with pytest.raises(ValueError, match="SEGMENT_GRID_UNALIGNED"):
        list(forcing_grid(schedule, slots, 4 / 33, 33))
    parsed = parse_blueprint(blueprint)
    assert parsed.ihcg_evidence["evidence"]["forcing_schedule"] == schedule.model_dump(mode="json")
    [forcing_note] = parsed.ihcg_evidence["notes"]
    assert " if " in forcing_note
    assert forcing_note.endswith(graph.equations["d_x_dt"].expression)
    state = ResearchRunState(parsed, ihcg=graph)
    kernel = _Kernel(ResearchStateMachine(tmp_path), state, blueprint["code_template"])
    point, audit = kernel.run()
    assert point["x"] == pytest.approx(5 * math.exp(-0.5 * 0.8 * 1.2), abs=1e-8)
    assert audit.total_steps == 4 * steps
    assert kernel.fidelity().passed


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


@pytest.mark.parametrize("repair,should_seal", [({"rate": "1"}, True), ({"unknown": "1"}, False)])
async def test_dimensional_unit_repair_is_bounded_and_preserves_model(repair, should_seal):
    table = dict(ir_id="dimension_retry", archetype="ODE_PDE", domain="MATHEMATICS", symbols=[
        dict(name="x", display_symbol="x", role="STATE", initial_or_default=1),
        dict(name="rate", display_symbol="rate", role="CONSTANT", initial_or_default=0.5,
             dimension={"unit_label": "1/s"}),
        dict(name="omega", display_symbol="omega", role="DERIVED_OBSERVABLE", initial_or_default=0,
             dimension={"unit_label": "1/s"}),
        dict(name="frequency", display_symbol="frequency", role="CONSTANT", initial_or_default=2,
             dimension={"unit_label": "1/s"}),
    ])
    body = dict(
        dynamics_or_residuals=[dict(target="x", expr_text="-rate*x", semantics="DERIVATIVE")],
        observables=[dict(target="omega", expr_text="frequency*x", semantics="ASSIGN")],
    )
    replies = iter([{}, table, {"invalid": "field"}, body, repair])
    calls = []

    async def fake(messages, max_tokens, tier):
        calls.append((messages, max_tokens, tier))
        return json.dumps(next(replies))

    result = await StagedSciIRSynthesizer(fake, check_dimensions=True, max_micro_repairs=0).synthesize("Compute x.")
    assert ("ir_id" in calls[1][0][-1]["content"] and "Previous validation diagnostic" in calls[1][0][-1]["content"])
    assert "invalid" in calls[3][0][-1]["content"]
    assert "DIMENSIONAL_INCONSISTENCY" in calls[4][0][-2]["content"]
    assert result.pass1_attempts == 3 and result.pass2_attempts == 2 and len(calls) == 5
    assert result.ok is should_seal
    if should_seal:
        assert result.sealed.ir.dynamics_or_residuals[0].source_text == "-rate*x"
        assert any(entry.id == "PASS1_UNIT_REPAIR" for entry in result.sealed.ir.assumptions_ledger)
    else:
        assert result.reason_code.value == "DIMENSIONAL_INCONSISTENCY"
