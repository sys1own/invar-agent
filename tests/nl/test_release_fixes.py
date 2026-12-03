"""Offline regression locks for defects found by the independent lean-v2-core live verification."""
from __future__ import annotations

import copy

from invar_agent.llm.telemetry import get_llm_telemetry_summary, llm_telemetry_scope, run_context_scope
from invar_agent.nl import compile_blueprint
from invar_agent.nl.expressions import eval_constant_float, parse_and_validate_expr, parse_predicate
from invar_agent.nl.lower_sciir import _eval_numeric_field
from invar_agent.nl.normalize import pre_normalize_raw_blueprint
from tests.fixtures.nl.golden_blueprints import claim, doc, eq, sym


def test_run_context_scope_reuses_the_planning_session() -> None:
    """Planning and execution share one telemetry session so sealed manifests count planning calls."""
    with llm_telemetry_scope(run_id="run_a") as planning:
        planning.record_for_test = True  # noqa: B010 - marker only
        with run_context_scope("run_a") as ctx:
            assert ctx.telemetry_session is planning
        with run_context_scope("run_b") as other:
            assert other.telemetry_session is not planning


def test_guard_keywords_after_a_number_are_not_implicit_multiplication() -> None:
    for guard in ("t < 10 or t > 40", "t >= 10 and t <= 40", "10 <= t and not (t > 40)"):
        pred, _syms, diags = parse_predicate(guard, declared_symbols=frozenset({"t"}), collection="equations", item_id="g")
        assert pred is not None and not diags, (guard, diags)
    _val, diags = parse_and_validate_expr("2x", declared_symbols=frozenset({"x"}), collection="equations", item_id="g")
    assert any("Implicit multiplication" in d.math_explanation for d in diags)


def test_signed_prompt_literal_is_satisfied_by_its_magnitude() -> None:
    prompt = "Simulate dx/dt = v, dv/dt = -4*x with x(0) = 1.5, v(0) = 0 over 5 s and test whether x <= 2.0."
    bp = doc(
        "POLAR", "PHYSICS_THERMO", "oscillator",
        [sym("t", "independent", "s", "0", "0", "5"), sym("x", "state", "1", "1.5"), sym("v", "state", "1/s", "0"),
         sym("w2", "constant", "1/s^2", "4.0")],
        [eq("eq_x", "ode", "d(x)/dt", "v"), eq("eq_v", "ode", "d(v)/dt", "-w2 * x")],
        items=[claim("c1", "HYPOTHESIS_CLAIM", "x_max <= 2.0", "test whether x <= 2.0", "forall_domain", "always")],
        functionals=[dict(id="x_max", op="max", target="x", window_low="", window_high="")],
        indep="t", lo="0", hi="5",
    )
    res = compile_blueprint(bp, mode="research", user_prompt=prompt)
    assert not any(d.error_code == "E_NUMERIC_LITERAL_LOST" and d.offending_id == "-4" for d in res.diagnostics)


def test_unreferenced_time_axis_in_algebraic_model_is_dropped_not_aliased() -> None:
    prompt = "System A costs 100 dollars and saves 20 dollars per year over a horizon T = 12 years; compute payback."
    bp = doc(
        "COMPUTE", "ECON_COMPLEX", "payback",
        [sym("t", "independent", "yr", "0", "0", "12"), sym("T", "parameter", "yr", "12"),
         sym("C_A", "parameter", "1", "100"), sym("S_A", "parameter", "1/yr", "20"),
         sym("PB_A", "output_metric", "yr", "", prov="derived")],
        [eq("eq_pb", "algebraic_explicit", "PB_A", "C_A / S_A", prov="derived")],
        items=[claim("req", "REQUESTED_QUANTITY", "PB_A", "compute payback")],
        indep="t", lo="0", hi="12",
    )
    res = compile_blueprint(bp, mode="research", user_prompt=prompt)
    assert not any(d.error_code == "E_ALIAS_COLLISION" for d in res.diagnostics), res.diagnostics


def test_reserved_symbol_names_get_a_safe_alias_and_keep_their_value() -> None:
    raw = {
        "symbols": [
            {"name": "e", "role": "constant", "value_expr": "0.00015"},
            {"name": "D", "role": "parameter", "value_expr": "0.2"},
        ],
        "equations": [{"lhs": "r", "rhs": "e / D + exp(1) * e", "solve_for": "", "regime_condition": ""}],
        "intent_items": [{"predicate_expr": "e < 0.01", "source_quote": "e = 0.00015"}],
    }
    out = pre_normalize_raw_blueprint(raw)
    assert [s["name"] for s in out["symbols"]] == ["e_sym", "D"]  # the roughness is never dropped as Euler's e
    assert out["symbols"][0]["value_expr"] == "0.00015"
    assert out["equations"][0]["rhs"] == "e_sym / D + exp(1) * e_sym"
    assert out["intent_items"][0]["source_quote"] == "e = 0.00015"
    assert raw["symbols"][0]["name"] == "e"  # input untouched


def test_genuine_euler_redeclaration_is_still_dropped() -> None:
    out = pre_normalize_raw_blueprint({"symbols": [{"name": "e", "role": "constant", "value_expr": "2.718281828"}]})
    assert out["symbols"] == []


def test_pi_in_numeric_constant_fields() -> None:
    val, diag = _eval_numeric_field("3/(32*pi^2)", frozenset(), "C_FR")
    assert diag is None and abs(val - 3 / (32 * 3.141592653589793**2)) < 1e-15
    parsed, _ = parse_and_validate_expr("sqrt(2)*pi", declared_symbols=frozenset(), collection="symbols", item_id="k")
    assert abs(eval_constant_float(parsed.ast) - 1.4142135623730951 * 3.141592653589793) < 1e-12


def test_needs_clarification_stands_when_user_inputs_are_unbound() -> None:
    bp = doc(
        "COMPUTE", "ECON_COMPLEX", "payback from a spreadsheet that was not supplied",
        [sym("CAP", "parameter", "1", "", low="0"), sym("SAV", "parameter", "1/yr", ""),
         sym("PB", "output_metric", "yr", "", prov="derived")],
        [eq("eq_pb", "algebraic_explicit", "PB", "CAP / SAV", prov="derived")],
        items=[claim("req", "REQUESTED_QUANTITY", "PB", "simple payback")],
    )
    bp["feasibility_verdict"] = "NEEDS_CLARIFICATION"
    bp["clarification_needed"] = ["What is the capital cost of each system?", "What are the annual savings of each system?"]
    res = compile_blueprint(bp, mode="research", user_prompt="Compute the simple payback of the systems in my spreadsheet.")
    assert res.ok and res.early_verdict == "NEEDS_CLARIFICATION"
    assert len(res.clarification_questions) == 2


def test_builder_mode_discards_claims_whose_quote_is_not_in_the_prompt() -> None:
    from invar_agent.nl.fidelity import check_fidelity
    from invar_agent.nl.contracts import blueprint_from_wire

    raw = copy.deepcopy(
        doc(
            "COMPUTE", "ENGINEERING_CTRL", "filter",
            [sym("x", "parameter", "1", "1.0")], [],
            items=[claim("vp1", "HYPOTHESIS_CLAIM", "x <= 2.0", "an invented verification claim", "forall_domain", "always")],
            overlay=dict(enabled=True, profiles=["hybrid_compute_library"], target_languages=["python"], input_ports=["x"],
                         output_ports=[], sweep_parameters=[], calibration_targets=[], dataset_bindings=[],
                         leaf_extensions=[], leaf_outputs=[]),
        )
    )
    bp = blueprint_from_wire(raw, mode="builder")
    res = check_fidelity(bp, user_prompt="Build a filter library.", mode="builder")
    assert not any(d.error_code == "E_PREDICATE_DRIFT" for d in res.diagnostics)
    assert any(a.startswith("dropped_unverifiable_builder_claim:vp1") for a in res.advisories)


def test_fractional_power_of_dimensional_base_keeps_its_dimension() -> None:
    """Rust scope check: `(L*C)^(1/2)` is a time, so 1/(L*C)^(1/2) is a frequency (was silently 1)."""
    prompt = "Series RLC with L = 1 H and C = 1 F; natural frequency omega_0 = 1 / (L * C)^(1/2)."
    bp = doc(
        "COMPUTE", "ENGINEERING_CTRL", "rlc",
        [sym("L", "constant", "H", "1.0"), sym("C", "constant", "F", "1.0"),
         sym("omega_0", "output_metric", "rad/s", "", prov="derived")],
        [eq("eq_w", "algebraic_explicit", "omega_0", "1 / (L * C)^(1/2)", prov="derived")],
        items=[claim("req", "REQUESTED_QUANTITY", "omega_0", "natural frequency")],
    )
    res = compile_blueprint(bp, mode="research", user_prompt=prompt)
    assert not any(d.error_code == "E_DIMENSIONAL_MISMATCH" for d in res.diagnostics), res.diagnostics


def test_bare_reciprocal_units_and_claim_provenance_are_normalised() -> None:
    raw = {
        "symbols": [{"name": "price", "role": "parameter", "unit": "/kWh", "value_expr": "0.1"}],
        "intent_items": [{"id": "c", "provenance": "assumed_default", "unit": "/yr", "predicate_expr": "price < 1"}],
    }
    out = pre_normalize_raw_blueprint(raw)
    assert out["symbols"][0]["unit"] == "1/kWh"
    assert out["intent_items"][0]["unit"] == "1/yr"
    assert out["intent_items"][0]["provenance"] == "derived_from_user"
    assert raw["symbols"][0]["unit"] == "/kWh"


def test_families_own_the_field_dynamics_so_duplicate_ode_is_dropped() -> None:
    raw = {
        "symbols": [],
        "families": [{"id": "fam_T", "state_name": "T", "rhs_expr": "alpha * lap(T)", "axes": []}],
        "equations": [
            {"id": "eq_pde", "form": "ode", "lhs": "d(T)/dt", "rhs": "alpha * ddx(T, x)"},
            {"id": "eq_k", "form": "algebraic_explicit", "lhs": "T_K", "rhs": "T_C + 273.15"},
            {"id": "eq_other", "form": "ode", "lhs": "d(u)/dt", "rhs": "-u"},
        ],
    }
    out = pre_normalize_raw_blueprint(raw)
    assert [e["id"] for e in out["equations"]] == ["eq_k", "eq_other"]


def test_unit_multiplier_literal_is_satisfied_by_its_si_value() -> None:
    from invar_agent.nl.fidelity import _UNIT_CONVERSION_RE

    p = "M = 1.0 solar mass = 1.98847e30 kg"
    m = _UNIT_CONVERSION_RE.match(p, p.index("1.0") + 3)
    assert m is not None and m.group(1) == "1.98847e30"
    q = "x(0) = 1.5, v(0) = 0 and k = 3"
    assert _UNIT_CONVERSION_RE.match(q, q.index("0 and") + 1) is None


def test_dollar_price_units_keep_a_valid_reciprocal() -> None:
    bp = doc(
        "COMPUTE", "ECON_COMPLEX", "electricity cost",
        [sym("price", "parameter", "$/kWh", "0.22"), sym("E", "parameter", "kWh", "5400"),
         sym("cost", "output_metric", "1", "", prov="derived")],
        [eq("eq_c", "algebraic_explicit", "cost", "price * E", prov="derived")],
        items=[claim("req", "REQUESTED_QUANTITY", "cost", "annual cost")],
    )
    res = compile_blueprint(bp, mode="research", user_prompt="Electricity is $0.22/kWh and use is 5400 kWh; annual cost?")
    assert not any(d.error_code == "E_UNIT_UNKNOWN" for d in res.diagnostics), res.diagnostics


def test_identically_restated_user_constant_is_not_overdetermined() -> None:
    bp = doc(
        "COMPUTE", "PHYSICS_THERMO", "shunt factor",
        [sym("S", "constant", "1", "(10/33)^2"), sym("y", "output_metric", "1", "", prov="derived")],
        [eq("eq_S", "algebraic_explicit", "S", "(10/33)^2"), eq("eq_y", "algebraic_explicit", "y", "2 * S", prov="derived")],
        items=[claim("req", "REQUESTED_QUANTITY", "y", "twice the shunt factor")],
    )
    res = compile_blueprint(bp, mode="research", user_prompt="With S = (10/33)^2 report twice the shunt factor.")
    assert not any(d.error_code == "E_OVERDETERMINED_SYSTEM" for d in res.diagnostics), res.diagnostics


def test_unit_multiplier_is_never_locked_over_the_compiled_value() -> None:
    """Live defect: sealed Hawking temperature used M = 1.0 kg (T = 1.2e23 K) instead of 1.98847e30 kg."""
    from invar_agent.research.claim_ledger import extract_claim_ledger, user_locked_constants

    ledger = extract_claim_ledger("Compute T_H for M = 1.0 solar mass = 1.98847e30 kg with k_B = 1.380649e-23 J.")
    locked = user_locked_constants(ledger, ["M", "k_B"])
    assert "M" not in locked and locked["k_B"] == 1.380649e-23
    plain = extract_claim_ledger("Use h = 250 W and k = 3 and r = 2 cm.")
    assert user_locked_constants(plain, ["h", "k"]) == {"h": 250.0, "k": 3.0}


def test_rationalised_decimal_threshold_stays_a_hypothesis_target() -> None:
    """Live defect: `+ 0.05` rendered as `(1.0 / 20.0)` silently demoted the user's claim to AUXILIARY."""
    from invar_agent.ir.provenance import bind_obligation_provenance

    prompt = "Test the existential hypothesis that there exists x in [1, 3] such that x^2 > 2*x + 0.05."
    ob = {
        "expression": "(x ** 2) > ((2 * x) + (1.0 / 20.0))",
        "provenance": {"origin": "USER_PROMPT", "span": None, "quote": "there exists x in [1, 3] such that x^2 > 2*x + 0.05",
                       "thresholds": ["2", "0.05"]},
    }
    assert bind_obligation_provenance(prompt, ob, question_kind="EXISTENTIAL")["obligation_class"] == "HYPOTHESIS_TARGET"
    drifted = ob | {"expression": "(x ** 2) > ((2 * x) + (1.0 / 25.0))"}
    assert bind_obligation_provenance(prompt, drifted, question_kind="EXISTENTIAL")["obligation_class"] == "AUXILIARY"
