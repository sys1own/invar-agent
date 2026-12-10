"""Offline regressions for general request shapes that planning used to reject (mock model)."""
from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path

import pytest

from invar_agent.ir.query import parse_functional_target
from invar_agent.ir.units import DIM_ZERO, parse_unit
from invar_agent.llm.structured import StructuredResult
from invar_agent.nl import compile_blueprint
from invar_agent.nl.contracts import DiagnosticItem
from invar_agent.nl.normalize import pre_normalize_raw_blueprint
from invar_agent.nl.repair import build_diagnostic_slice
from invar_agent.research.claim_ledger import is_design_request
from invar_agent.research.nl_plan import plan_with_nl_frontend
from invar_agent.research.smt import check_blueprint_feasibility_smt
from tests.fixtures.nl.golden_blueprints import asm, claim, doc, eq, sym
from tests.nl.test_query_execution import _PREAMBLE, _document, _functional, _run


def _plan(prompt: str, document: dict):
    async def caller(stage, messages, schema):
        if stage == "nl_stage1":
            return StructuredResult(ok=True, raw_text="derivation")
        return StructuredResult(ok=True, raw_text=json.dumps(document), parsed=document)

    return asyncio.run(plan_with_nl_frontend(prompt, nl_caller=caller))


@pytest.mark.parametrize("label", ["individuals", "cells", "persons/day", "organisms/m^2", "rabbits", "thousands/ha",
                                   "foxes/rabbit", "currency/month", "density"])
def test_count_nouns_are_dimensionless_units(label) -> None:
    head = parse_unit(label.split("/")[0])
    assert head.dim == DIM_ZERO and head.scale == 1
    parse_unit(label)


@pytest.mark.parametrize("least, text, impossible", [("0.002", "0.002 m^3", True), ("0.0005", "0.0005 m^3", False)])
def test_choice_within_stated_ranges_is_refused_by_smt_only_when_unreachable(least, text, impossible) -> None:
    assert not is_design_request(f"Is there a square plate whose volume is at least {text}?")
    prompt = (
        "Choose a square plate side with 0 < s <= 0.3 m and a thickness with 0 < w <= 0.01 m whose volume "
        f"V = s*s*w is at least {text}."
    )
    document = doc(
        "EXISTENTIAL", "ENGINEERING_CTRL", "Plate sizing.",
        [sym("s", "parameter", "m", "", "0", "0.3"), sym("w", "parameter", "m", "", "0", "0.01"),
         sym("V", "output_metric", "m^3", "")],
        [eq("eq_V", "algebraic_explicit", "V", "s*s*w")],
        items=[
            claim("d1", "OPERATING_DOMAIN", "0 < s and s <= 0.3", "0 < s <= 0.3 m"),
            claim("d2", "OPERATING_DOMAIN", "0 < w and w <= 0.01", "0 < w <= 0.01 m"),
            claim("c1", "HYPOTHESIS_CLAIM", f"V >= {least}", f"is at least {text}", "exists_domain", "none", "m^3"),
        ],
        functionals=[], ledger=[], indep="", lo="", hi="",
    )
    planned = _plan(prompt, document)
    refused = planned["feasibility"].verdict.value == "REFUSED_IMPOSSIBLE"
    assert refused is impossible, planned["feasibility"]
    if impossible:
        assert planned["blueprint"] is None
        assert planned["feasibility"].assessed_by == "deterministic_smt"
    else:
        assert planned["blueprint"] is not None


def test_a_descriptive_threshold_inside_a_requested_definition_is_not_a_claim() -> None:
    prompt = _PREAMBLE + "Report the integral of the excess of z above 1.5."
    document = _document(
        [claim("q1", "REQUESTED_QUANTITY", "excess", "the integral of the excess of z above 1.5")],
        [_functional("excess", "integral", "z - 1.5")],
    )
    compiled = compile_blueprint(document, mode="research", user_prompt=prompt)
    assert compiled.ok, compiled.diagnostics


def test_search_whose_output_names_the_sought_value_runs_on_the_quoted_condition(tmp_path: Path) -> None:
    prompt = _PREAMBLE + "Find the smallest r for which the final level of z stays at or below 1."
    document = _document(
        [claim("c1", "HYPOTHESIS_CLAIM", "z_end <= 1", "the final level of z stays at or below 1", "forall_domain"),
         claim("q1", "REQUESTED_QUANTITY", "r_least", "Find the smallest r for which the final level of z stays at or below 1")],
        [_functional("z_end", "final", "z")],
        [{"id": "an_1", "kind": "min_satisfying", "states": [], "parameter": "r", "output": "r_least"}],
        kind="MIXED",
    )
    compiled = compile_blueprint(document, mode="research", user_prompt=prompt)
    assert compiled.ok, compiled.diagnostics
    ir = compiled.sealed_sciir.ir
    assert (ir.level_set.parameter, ir.level_set.query_output) == ("r", "z_end")
    assert not [o for o in ir.obligations if o.quantifier == "BOUNDARY"]


@pytest.mark.parametrize("through_constant", [False, True])
def test_search_asked_as_the_parameter_with_one_condition_binds_that_condition(through_constant: bool) -> None:
    """The ask names the swept parameter and the output is an undeclared name: the only condition is the search level."""
    prompt = _PREAMBLE + "Find the smallest r for which the final level of z stays at or below 1."
    level = "z_end <= z_cap" if through_constant else "z_end <= 1"
    document = _document(
        [claim("c1", "HYPOTHESIS_CLAIM", level, "the final level of z stays at or below 1", "forall_domain"),
         claim("q1", "REQUESTED_QUANTITY", "r", "Find the smallest r")],
        [_functional("z_end", "final", "z")],
        [{"id": "an_1", "kind": "min_satisfying", "states": [], "parameter": "r", "output": "r_least"}],
        kind="MIXED",
    )
    if through_constant:
        document["symbols"].append(sym("z_cap", "constant", "", "1"))
    compiled = compile_blueprint(document, mode="research", user_prompt=prompt)
    assert compiled.ok, compiled.diagnostics
    level_set = compiled.sealed_sciir.ir.level_set
    assert (level_set.parameter, level_set.query_output, level_set.threshold) == ("r", "z_end", 1.0)


@pytest.mark.parametrize("rhs, rejected", [("sin(theta * pi / 180)", True), ("sin(theta)", False), ("theta * 2", False)])
def test_a_symbol_in_a_scaled_unit_is_never_converted_a_second_time_by_hand(rhs: str, rejected: bool) -> None:
    prompt = "An angle theta = 30 deg is given. Report the sine of theta."
    document = doc(
        "COMPUTE", "PHYSICS_THERMO", "Sine of an angle.",
        [sym("theta", "constant", "deg", "30"), sym("s", "output_metric", "1", "")],
        [eq("eq_s", "algebraic_explicit", "s", rhs)],
        items=[claim("q1", "REQUESTED_QUANTITY", "s", "Report the sine of theta")],
        functionals=[], ledger=[], indep="", lo="", hi="",
    )
    compiled = compile_blueprint(document, mode="research", user_prompt=prompt)
    codes = {d.error_code for d in compiled.diagnostics}
    assert ("E_DIMENSIONAL_MISMATCH" in codes) is rejected, compiled.diagnostics


def test_a_requested_free_input_is_not_run_forward_at_its_default() -> None:
    prompt = "Hold y = a*a. At what a does y equal 4?"
    document = doc(
        "COMPUTE", "PHYSICS_THERMO", "Inverse of a square.",
        [sym("a", "parameter", "1", "", "0", "10"), sym("y", "output_metric", "1", "")],
        [eq("eq_y", "algebraic_explicit", "y", "a * a")],
        items=[claim("q1", "REQUESTED_QUANTITY", "a", "At what a does y equal 4")],
        functionals=[], ledger=[], indep="", lo="", hi="",
    )
    compiled = compile_blueprint(document, mode="research", user_prompt=prompt)
    assert [d.offending_id for d in compiled.diagnostics if d.error_code == "E_UNDERDETERMINED_SYSTEM"] == ["q1"]
    document["equations"] = [eq("eq_y", "implicit_residual", "0", "a * a - 4", solve="a")]
    document["symbols"][0]["role"] = "auxiliary"
    solved = compile_blueprint(document, mode="research", user_prompt=prompt)
    assert solved.ok, solved.diagnostics


def test_a_ledger_note_about_an_object_that_does_not_exist_is_dropped_not_fatal() -> None:
    prompt = "For dh/dt = 0.7 - 0.2 h with h(0) = 1 m, what is the level after 10 hours?"
    document = doc(
        "COMPUTE", "PHYSICS_THERMO", "Level after ten hours.",
        [sym("t", "independent", "h", "0", "0", "10"), sym("h", "state", "m", "1"), sym("q", "constant", "m/h", "0.7"), sym("c", "constant", "1/h", "0.2")],
        [eq("eq_h", "ode", "d(h)/dt", "q - c * h"), eq("eq_flag", "algebraic_explicit", "flag", "h > 1")],
        items=[claim("rq", "REQUESTED_QUANTITY", "h_final", "what is the level after 10 hours")],
        functionals=[dict(id="h_final", op="final", target="h", window_low="", window_high="")],
        ledger=[asm("asm_gone", "eq_flag", "A note about a comparison that is not an equation.", "none")],
        indep="t", lo="0", hi="10",
    )
    compiled = compile_blueprint(document, mode="research", user_prompt=prompt)
    assert compiled.ok, compiled.diagnostics
    assert not [a for a in compiled.blueprint.assumptions_ledger if a.id == "asm_gone"]


@pytest.mark.parametrize("written", ["integral(h, t, 0, 10)", "integral(h(t), t, 0, 10)"])
def test_an_integral_written_as_an_equation_is_the_integral_functional(written) -> None:
    prompt = "For dh/dt = 0.7 - 0.2 h with h(0) = 1 m, what is the time integral of the level over 10 hours?"
    document = doc(
        "COMPUTE", "PHYSICS_THERMO", "Area under the level curve.",
        [sym("t", "independent", "h", "0", "0", "10"), sym("h", "state", "m", "1"), sym("q", "constant", "m/h", "0.7"),
         sym("c", "constant", "1/h", "0.2"), sym("area", "output_metric", "m*h", "")],
        [eq("eq_h", "ode", "d(h)/dt", "q - c * h"), eq("eq_area", "algebraic_explicit", "area", written)],
        items=[claim("rq", "REQUESTED_QUANTITY", "area", "the time integral of the level over 10 hours")],
        functionals=[], ledger=[], indep="t", lo="0", hi="10",
    )
    compiled = compile_blueprint(document, mode="research", user_prompt=prompt)
    assert compiled.ok, compiled.diagnostics
    area = [f for f in compiled.blueprint.functionals if f.id == "area"]
    assert [(f.op, f.target, f.window_low, f.window_high) for f in area] == [("integral", "h", "0", "10")]
    assert not [s for s in compiled.blueprint.symbols if s.name == "area"]


def test_an_unused_derived_closed_form_beside_the_odes_is_dropped_but_a_used_one_stays() -> None:
    prompt = "For dh/dt = 0.7 - 0.2 h with h(0) = 1 m, what is the largest level in 10 hours?"
    base = dict(
        symbols=[sym("t", "independent", "h", "0", "0", "10"), sym("h", "state", "m", "1"), sym("q", "constant", "m/h", "0.7"),
                 sym("c", "constant", "1/h", "0.2"), sym("h_inf", "output_metric", "m", "")],
        items=[claim("rq", "REQUESTED_QUANTITY", "h_max", "what is the largest level in 10 hours")],
        functionals=[dict(id="h_max", op="max", target="h", window_low="0", window_high="10")],
    )
    odes = [eq("eq_h", "ode", "d(h)/dt", "q - c * h"), eq("eq_inf", "algebraic_explicit", "h_inf", "q / c", "derived")]
    document = doc("COMPUTE", "PHYSICS_THERMO", "Largest level.", base["symbols"], odes, items=base["items"],
                   functionals=base["functionals"], ledger=[], indep="t", lo="0", hi="10")
    dropped = compile_blueprint(document, mode="research", user_prompt=prompt)
    assert dropped.ok, dropped.diagnostics
    assert "h_inf" not in {s.name for s in dropped.blueprint.symbols}
    document["intent_items"].append(claim("rq2", "REQUESTED_QUANTITY", "h_inf", "the level it settles to"))
    kept = compile_blueprint(document, mode="research", user_prompt=prompt + " What level does it settle to?")
    assert "h_inf" in {s.name for s in kept.blueprint.symbols}


def test_a_value_defined_only_at_an_instant_is_the_point_functional() -> None:
    prompt = "For dh/dt = 0.7 - 0.2 h with h(0) = 1 m, what is the level at 6 hours?"
    document = doc(
        "COMPUTE", "PHYSICS_THERMO", "Level at six hours.",
        [sym("t", "independent", "h", "0", "0", "10"), sym("h", "state", "m", "1"), sym("q", "constant", "m/h", "0.7"),
         sym("c", "constant", "1/h", "0.2"), sym("h_6", "output_metric", "m", "")],
        [eq("eq_h", "ode", "d(h)/dt", "q - c * h"), eq("eq_h6", "algebraic_explicit", "h_6", "h", regime="t == 6")],
        items=[claim("rq", "REQUESTED_QUANTITY", "h_6", "what is the level at 6 hours")],
        functionals=[], ledger=[], indep="t", lo="0", hi="10",
    )
    compiled = compile_blueprint(document, mode="research", user_prompt=prompt)
    assert compiled.ok, compiled.diagnostics
    assert [(f.id, f.op, f.window_low, f.window_high) for f in compiled.blueprint.functionals] == [("h_6", "point", "6", "6")]


@pytest.mark.parametrize("role", ["OPERATING_DOMAIN", "SIMULATION_CONFIG"])
def test_a_parameter_given_several_values_becomes_one_independent_case_per_value(role) -> None:
    prompt = "For dh/dt = 0.7 - c h with h(0) = 1 m, tabulate the level after 10 hours for c = 0.1, 0.2 and 0.3 per hour."
    parameter = sym("c", "parameter", "1/h", "0.1", "0.1", "0.3")
    parameter["discrete_values"] = ["0.1", "0.2", "0.3"]
    document = doc(
        "COMPUTE", "PHYSICS_THERMO", "Level for three decay rates.",
        [sym("t", "independent", "h", "0", "0", "10"), sym("h", "state", "m", "1"), parameter, sym("q", "constant", "m/h", "0.7")],
        [eq("eq_h", "ode", "d(h)/dt", "q - c * h")],
        items=[claim("op_c", role, "c in {0.1, 0.2, 0.3}", "for c = 0.1, 0.2 and 0.3 per hour"),
               claim("rq", "REQUESTED_QUANTITY", "h_final", "tabulate the level after 10 hours")],
        functionals=[dict(id="h_final", op="final", target="h", window_low="", window_high="")],
        ledger=[], indep="t", lo="0", hi="10",
    )
    compiled = compile_blueprint(document, mode="research", user_prompt=prompt)
    assert compiled.ok, compiled.diagnostics
    assert [f.id for f in compiled.blueprint.functionals] == ["h_final_c0p1", "h_final_c0p2", "h_final_c0p3"]
    values = {s.name: s.value_expr for s in compiled.blueprint.symbols if s.name.startswith("c_")}
    assert values == {"c_c0p1": "0.1", "c_c0p2": "0.2", "c_c0p3": "0.3"}
    assert any(note.startswith("scenario_expansion:c=") for note in compiled.advisories)


@pytest.mark.parametrize("written, present, found", [("60 kJ/mol", {"60000"}, True), ("2 hours", {"7200"}, True), ("2 hours", {"5"}, False)])
def test_a_literal_with_a_unit_is_kept_when_its_value_in_the_coherent_unit_is_present(written, present, found) -> None:
    from fractions import Fraction

    from invar_agent.nl.fidelity import _value_in_coherent_unit_present

    prompt = f"with {written} and more"
    start = prompt.index(written)
    number = written.split()[0]
    assert _value_in_coherent_unit_present(prompt, start + len(number), Fraction(number), {Fraction(p) for p in present}) is found


def test_questions_about_invented_values_stand_when_the_user_gave_no_numbers() -> None:
    prompt = "Predict when our reservoir will run dry from the level readings we keep."
    document = doc(
        "COMPUTE", "ENGINEERING_CTRL", "Reservoir forecast.",
        [sym("level", "parameter", "m", "4", prov="assumed_default"),
         sym("loss", "parameter", "m/day", "0.1", prov="assumed_default"),
         sym("days_left", "output_metric", "day", "")],
        [eq("eq_d", "algebraic_explicit", "days_left", "level/loss")],
        items=[claim("q1", "REQUESTED_QUANTITY", "days_left", "when our reservoir will run dry")],
        functionals=[], ledger=[asm("a1", "level", "guess", "none"), asm("a2", "loss", "guess", "none")],
        indep="", lo="", hi="",
    )
    document["feasibility_verdict"] = "NEEDS_CLARIFICATION"
    document["clarification_needed"] = ["What is the current level (m)?", "What is the daily loss (m/day)?"]
    result = compile_blueprint(document, mode="research", user_prompt=prompt)
    assert result.early_verdict == "NEEDS_CLARIFICATION"
    assert len(result.clarification_questions) == 2


@pytest.mark.serial
def test_requested_peaks_and_bare_models_report_bounded_values_only(tmp_path: Path) -> None:
    prompt = _PREAMBLE + "Report the largest value of z and the integral of z."
    document = _document(
        [claim("q1", "REQUESTED_QUANTITY", "z_top", "the largest value of z")],
        [_functional("z_top", "max", "z"), _functional("area", "integral", "z")],
    )
    state = _run(prompt, document, tmp_path / "a")
    assert state.status == "COMPUTED_NO_CLAIM", state.reason_code
    quantities = {q.name: q for q in state.meaningfulness_certificate.quantities}
    assert set(quantities) == {"z_top", "area"}
    assert quantities["z_top"].lo <= 6.0 + 1e-9 and quantities["z_top"].hi >= 6.0 - 1e-9

    bare = _run(_PREAMBLE + "Simulate it.", _document([], []), tmp_path / "b")
    assert bare.status == "COMPUTED_NO_CLAIM", bare.reason_code
    (level,) = bare.meaningfulness_certificate.quantities
    assert level.lo <= 6.0 * math.exp(-3.6) <= level.hi


def test_reading_a_whole_field_names_the_accepted_forms() -> None:
    with pytest.raises(ValueError, match="is a field; set target to q@<coordinate>"):
        parse_functional_target(
            "q", output="mid", op="point", window_low="2", horizon_low="0", horizon_high="5",
            declared_symbols=["q__0", "q__1"], families={"q": {"shape": [2], "lengths": [1.0]}},
        )


def test_repair_context_shows_the_failing_reduction() -> None:
    document = _document([], [_functional("mid", "integral", "z"), _functional("other", "max", "z")])
    compiled = compile_blueprint(document, mode="research", user_prompt=_PREAMBLE + "Report the integral of z.")
    assert compiled.blueprint is not None, compiled.diagnostics
    broken = compiled.blueprint.functionals[0]
    diagnostic = DiagnosticItem(error_code="E_UNDEFINED_SYMBOL", offending_collection="functionals",
                                offending_id=broken.id, math_explanation="unreadable target", valid_options=[])
    context = json.loads(build_diagnostic_slice(compiled.blueprint, [diagnostic], attempt_number=1).def_use_context_json)
    assert [f["id"] for f in context["functionals"]] == [broken.id]


@pytest.mark.parametrize("low, prov, flagged", [
    ("0", "literature_standard", True), ("0.5", "literature_standard", False), ("0", "user_explicit", False),
])
def test_an_unstated_range_may_not_put_a_divisor_on_its_pole(low, prov, flagged) -> None:
    document = doc(
        "COMPUTE", "ENGINEERING_CTRL", "Drain time.",
        [sym("width", "parameter", "m", "2", low, "9", prov=prov), sym("gap", "output_metric", "1", "")],
        [eq("eq_g", "algebraic_explicit", "gap", "3/width")],
        items=[claim("q1", "REQUESTED_QUANTITY", "gap", "Report the gap")],
        functionals=[], ledger=[asm("a1", "width", "typical", "none")], indep="", lo="", hi="",
    )
    result = compile_blueprint(document, mode="research", user_prompt="Report the gap of a typical channel.")
    assert any("contains 0" in d.math_explanation for d in result.diagnostics) is flagged, result.diagnostics


@pytest.mark.parametrize("label", ["time", "1/time", "area/time", "individuals/area", "length^2/time"])
def test_generic_units_of_concept_models_parse(label) -> None:
    parse_unit(label)


def test_search_runs_on_the_only_condition_of_the_request() -> None:
    prompt = _PREAMBLE + "Find the largest r in the range for which, at the end, z still exceeds 1."
    document = _document(
        [claim("c1", "HYPOTHESIS_CLAIM", "z_end >= 1", "at the end, z still exceeds 1", "forall_domain"),
         claim("q1", "REQUESTED_QUANTITY", "r_most", "Find the largest r in the range")],
        [_functional("z_end", "final", "z")],
        [{"id": "an_1", "kind": "max_satisfying", "states": [], "parameter": "r", "output": "r_most"}],
        kind="MIXED",
    )
    compiled = compile_blueprint(document, mode="research", user_prompt=prompt)
    assert compiled.ok, compiled.diagnostics
    assert compiled.sealed_sciir.ir.level_set.query_output == "z_end"


def test_a_referenced_data_series_that_was_never_supplied_keeps_the_clarification() -> None:
    document = doc(
        "COMPUTE", "ENGINEERING_CTRL", "Water use forecast.",
        [sym("use_log", "input_signal", "m^3", ""), sym("rise", "output_metric", "m^3", "")],
        [eq("eq_r", "algebraic_explicit", "rise", "use_next - use_log")],
        items=[claim("q1", "REQUESTED_QUANTITY", "rise", "Predict the rise")],
        functionals=[], ledger=[], indep="", lo="", hi="",
    )
    document["feasibility_verdict"] = "NEEDS_CLARIFICATION"
    document["clarification_needed"] = ["What are the logged readings (use_log)?"]
    result = compile_blueprint(document, mode="research", user_prompt="Predict the rise from the 2 logs we hold.")
    assert result.early_verdict == "NEEDS_CLARIFICATION", result.diagnostics


@pytest.mark.serial
def test_a_long_relaxation_oscillation_gets_enough_pilot_resolution(tmp_path: Path) -> None:
    prompt = "Solve da/dt = b, db/dt = 2.2*(1 - a^2)*b - a from a(0) = 1.4, b(0) = 0 for 45 time units. Report the period of a."
    document = doc(
        "COMPUTE", "ENGINEERING_CTRL", "Relaxation oscillator.",
        [sym("t", "independent", "1", "", "0", "45"), sym("a", "state", "1", "1.4"), sym("b", "state", "1", "0")],
        [eq("eq_a", "ode", "d(a)/dt", "b"), eq("eq_b", "ode", "d(b)/dt", "2.2*(1 - a^2)*b - a")],
        items=[claim("q1", "REQUESTED_QUANTITY", "cycle", "Report the period of a")],
        functionals=[_functional("cycle", "period", "a")], ledger=[], indep="t", lo="0", hi="45",
    )
    state = _run(prompt, document, tmp_path)
    assert state.status == "COMPUTED_NO_CLAIM", (state.reason_code, state.last_error)
    (cycle,) = state.meaningfulness_certificate.quantities
    assert cycle.method == "VALIDATED_FLOW" and cycle.lo <= cycle.value <= cycle.hi < cycle.lo + 1e-9, cycle
    assert abs(cycle.value - 7.8619821) < 1e-7  # scipy reference at 1e-12 tolerance, to the digits it was written


@pytest.mark.parametrize("opening, covered", [("Over 9 seconds", True), ("Over 2 seconds", False)])
def test_an_opening_that_restates_the_horizon_is_not_a_claim(opening, covered) -> None:
    prompt = _PREAMBLE + f"Here z(0) = 6. {opening} report the integral of z."  # the clause window sees the "="
    document = _document([claim("q1", "REQUESTED_QUANTITY", "area", "report the integral of z")],
                         [_functional("area", "integral", "z")])
    compiled = compile_blueprint(document, mode="research", user_prompt=prompt)
    gamed = any(d.error_code == "E_GAMED_CLAIM_DEMOTION" for d in compiled.diagnostics)
    assert compiled.ok is covered and gamed is not covered, compiled.diagnostics


@pytest.mark.serial
def test_a_long_claimless_run_with_declared_boxes_is_resolved(tmp_path: Path) -> None:
    prompt = "A tank level h starts at 5 m and relaxes as dh/dt = -0.6*(h - 2) per second for 1800 s. Report the final level."
    document = doc(
        "COMPUTE", "ENGINEERING_CTRL", "Tank relaxation.",
        [sym("t", "independent", "s", "0", "0", "1800"), sym("h", "state", "m", "5", "0", "10"),
         sym("k", "constant", "1/s", "0.6"), sym("h_rest", "constant", "m", "2")],
        [eq("eq_h", "ode", "d(h)/dt", "-k*(h - h_rest)")],
        items=[claim("q1", "REQUESTED_QUANTITY", "h_end", "Report the final level")],
        functionals=[_functional("h_end", "final", "h")], ledger=[], indep="t", lo="0", hi="1800",
    )
    state = _run(prompt, document, tmp_path)
    assert state.status == "COMPUTED_NO_CLAIM", (state.reason_code, state.last_error)
    (level,) = state.meaningfulness_certificate.quantities
    assert level.lo <= 2.0 <= level.hi


def test_a_clarification_survives_repairs_that_cannot_complete_the_model() -> None:
    prompt = "Estimate how much paint our depot will need next season."
    document = doc(
        "COMPUTE", "ENGINEERING_CTRL", "Paint demand.",
        [sym("area", "parameter", "m^2", "900", prov="assumed_default"), sym("need", "output_metric", "L", "")],
        [eq("eq_need", "algebraic_explicit", "need", "area * spread")],
        items=[claim("q1", "REQUESTED_QUANTITY", "need", "how much paint our depot will need")],
        functionals=[], ledger=[asm("a1", "area", "guess", "none")], indep="", lo="", hi="",
    )
    document["feasibility_verdict"] = "NEEDS_CLARIFICATION"
    document["clarification_needed"] = ["What do the depot records say about last season?"]
    planned = _plan(prompt, document)
    assert planned["blueprint"] is None
    assert planned["feasibility"].verdict.value == "NEEDS_CLARIFICATION"
    assert planned["feasibility"].questions == document["clarification_needed"]


@pytest.mark.serial
@pytest.mark.parametrize("guard", ["t >= 0", "0 <= t and t <= 20"])
def test_a_number_assigned_to_a_dimensioned_symbol_is_a_constant_of_that_unit(guard: str, tmp_path: Path) -> None:
    prompt = (
        "A tank level h starts at 0.2 m and obeys d(h)/dt = (g_in - h)/tau with tau = 5 s. "
        "A setpoint g_in of 1.5 m is applied from the start. Simulate for 20 s and report the final level."
    )
    document = doc(
        "COMPUTE", "ENGINEERING_CTRL", "Tank filling.",
        [sym("t", "independent", "s", ""), sym("h", "state", "m", "0.2"), sym("g_in", "input_signal", "m", ""),
         sym("tau", "constant", "s", "5")],
        [eq("eq_h", "ode", "d(h)/dt", "(g_in - h)/tau"), eq("eq_g", "algebraic_explicit", "g_in", "1.5", regime=guard)],
        items=[claim("q1", "REQUESTED_QUANTITY", "h_end", "report the final level")],
        functionals=[_functional("h_end", "final", "h")], ledger=[], indep="t", lo="0", hi="20",
    )
    compiled = compile_blueprint(pre_normalize_raw_blueprint(document), mode="research", user_prompt=prompt)
    assert compiled.ok, compiled.diagnostics
    assert [(s.role, s.value_expr) for s in compiled.blueprint.symbols if s.name == "g_in"] == [("constant", "1.5")]
    state = _run(prompt, document, tmp_path)
    assert state.status == "COMPUTED_NO_CLAIM", state.reason_code
    (level,) = state.meaningfulness_certificate.quantities
    assert level.lo <= 1.5 - 1.3 * math.exp(-4.0) <= level.hi


@pytest.mark.parametrize("verdict, impossible", [("REFUSED_IMPOSSIBLE", True), ("OPTIMAL_DIRECT", False)])
def test_requirements_of_an_order_the_model_refuses_are_checked_for_contradiction(verdict, impossible) -> None:
    prompt = "Design a flat roof panel whose deflection w satisfies w >= 30 mm and w <= 4 mm."
    document = doc(
        "MIXED", "ENGINEERING_CTRL", "Panel sizing.",
        [sym("w", "parameter", "mm", "", "0", "100")], [],
        items=[
            claim("c1", "HYPOTHESIS_CLAIM", "w >= 30", "w >= 30 mm", "forall_domain", "none", "mm"),
            claim("c2", "HYPOTHESIS_CLAIM", "w <= 4", "w <= 4 mm", "forall_domain", "none", "mm"),
        ],
        functionals=[], ledger=[], indep="", lo="", hi="",
    )
    document["feasibility_verdict"] = verdict
    compiled = compile_blueprint(document, mode="research", user_prompt=prompt)
    result = check_blueprint_feasibility_smt(compiled.blueprint, prompt)
    assert (result.status == "UNSAT") is impossible, result
    if impossible:
        assert len(result.core_items) == 2


@pytest.mark.parametrize("scope, impossible", [("window", False), ("always", True)])
def test_statements_about_different_parts_of_the_time_axis_do_not_contradict_each_other(scope, impossible) -> None:
    prompt = "A tank is fed at 2 kg/m^3 for the first 30 minutes and with clean water after that. What is the peak?"
    document = doc(
        "COMPUTE", "ENGINEERING_CTRL", "Tank fed in two stages.",
        [sym("t", "independent", "min", "0", "0", "120"), sym("C", "state", "kg/m^3", "0"), sym("peak", "output_metric", "kg/m^3", "")],
        [eq("eq_C", "ode", "d(C)/dt", "0.1 * (c_in - C)")],
        items=[
            claim("c1", "OPERATING_DOMAIN", "c_in == 2", "fed at 2 kg/m^3 for the first 30 minutes", "none", scope, "kg/m^3"),
            claim("c2", "OPERATING_DOMAIN", "c_in == 0", "clean water after that", "none", scope, "kg/m^3"),
        ],
        functionals=[], ledger=[], indep="t", lo="0", hi="120",
    )
    compiled = compile_blueprint(document, mode="research", user_prompt=prompt)
    blueprint = compiled.blueprint
    if blueprint is None:  # compilation may stop on the undeclared signal; the feasibility check reads the wire form
        from invar_agent.nl.contracts import blueprint_from_wire
        blueprint = blueprint_from_wire(document, mode="research")
    assert (check_blueprint_feasibility_smt(blueprint, prompt).status == "UNSAT") is impossible


def test_names_differing_only_in_case_may_denote_quantities_of_different_dimension() -> None:
    prompt = "A cart covers D_lap = 120 m at v = 4 m/s. Compute the lap time d_lap."
    document = doc(
        "COMPUTE", "ENGINEERING_CTRL", "Lap time.",
        [sym("D_lap", "constant", "m", "120"), sym("v", "constant", "m/s", "4"), sym("d_lap", "output_metric", "s", "")],
        [eq("eq_t", "algebraic_explicit", "d_lap", "D_lap / v")],
        items=[claim("q1", "REQUESTED_QUANTITY", "d_lap", "Compute the lap time d_lap")],
        functionals=[], ledger=[], indep="", lo="", hi="",
    )
    compiled = compile_blueprint(document, mode="research", user_prompt=prompt)
    assert compiled.ok, compiled.diagnostics


def test_a_residual_unknown_need_not_share_the_dimension_of_its_residual() -> None:
    prompt = "A spring of stiffness k_s = 200 N/m carries a load F_load = 30 N. Solve for the extension x_s."
    document = doc(
        "COMPUTE", "ENGINEERING_CTRL", "Spring extension.",
        [sym("k_s", "constant", "N/m", "200"), sym("F_load", "constant", "N", "30"), sym("x_s", "auxiliary", "m", "", "0", "1")],
        [eq("eq_r", "implicit_residual", "0", "k_s * x_s - F_load", solve="x_s")],
        items=[claim("q1", "REQUESTED_QUANTITY", "x_s", "Solve for the extension x_s")],
        functionals=[], ledger=[], indep="", lo="", hi="",
    )
    planned = _plan(prompt, document)
    assert planned["blueprint"] is not None, planned["feasibility"]


def test_a_trajectory_model_with_a_residual_is_sent_back_for_repair() -> None:
    prompt = "A level q starts at 8 and decays by d(q)/dt = -q/4 per second over 20 s. Find when q reaches 2."
    document = doc(
        "COMPUTE", "ENGINEERING_CTRL", "Decay.",
        [sym("t", "independent", "s", ""), sym("q", "state", "1", "8"), sym("tau", "constant", "s", "4"),
         sym("t_hit", "output_metric", "s", "")],
        [eq("eq_q", "ode", "d(q)/dt", "-q / tau"),
         eq("eq_r", "implicit_residual", "0", "8 * exp(-t_hit / tau) - 2", solve="t_hit")],
        items=[claim("q1", "REQUESTED_QUANTITY", "t_hit", "Find when q reaches 2")],
        functionals=[], ledger=[], indep="t", lo="0", hi="20",
    )
    compiled = compile_blueprint(document, mode="research", user_prompt=prompt)
    assert not compiled.ok
    assert any(d.error_code == "E_UNSUPPORTED_ARCHETYPE" and d.offending_id == "eq_r" for d in compiled.diagnostics), compiled.diagnostics


@pytest.mark.serial
def test_a_bare_time_model_also_reports_its_derived_outputs(tmp_path: Path) -> None:
    prompt = _PREAMBLE + "Simulate it and give the settling estimate T_settle."
    document = _document([claim("q1", "REQUESTED_QUANTITY", "T_settle", "give the settling estimate T_settle")], [])
    state_name = next(s["name"] for s in document["symbols"] if s["role"] == "state")
    document["symbols"].append(sym("T_settle", "output_metric", "1", ""))
    document["equations"].append(eq("eq_settle", "algebraic_explicit", "T_settle", "4 / 0.4"))
    state = _run(prompt, document, tmp_path)
    assert state.status == "COMPUTED_NO_CLAIM", state.reason_code
    values = {q.name: q for q in state.meaningfulness_certificate.quantities}
    assert set(values) == {state_name, "T_settle"}
    assert values["T_settle"].lo <= 10.0 <= values["T_settle"].hi


def test_a_signal_given_only_as_a_number_is_a_constant() -> None:
    prompt = "A tank level h starts at 0.2 m and fills at the inflow rate r_in = 0.5 m/s. Report the level after 20 s."
    document = doc(
        "COMPUTE", "ENGINEERING_CTRL", "Tank filling.",
        [sym("t", "independent", "s", ""), sym("h", "state", "m", "0.2"), sym("r_in", "input_signal", "m/s", "0.5")],
        [eq("eq_h", "ode", "d(h)/dt", "r_in")],
        items=[claim("q1", "REQUESTED_QUANTITY", "h_end", "Report the level after 20 s")],
        functionals=[_functional("h_end", "final", "h")], ledger=[], indep="t", lo="0", hi="20",
    )
    compiled = compile_blueprint(pre_normalize_raw_blueprint(document), mode="research", user_prompt=prompt)
    assert compiled.ok, compiled.diagnostics
    assert [s.role for s in compiled.blueprint.symbols if s.name == "r_in"] == ["constant"]


@pytest.mark.serial
@pytest.mark.parametrize("asked", [True, False])
def test_a_search_for_a_declared_placeholder_runs_and_horizon_end_definitions_are_final_values(asked: bool, tmp_path: Path) -> None:
    prompt = "A pond level w obeys d(w)/dt = -r*w with w(0) = 3 m, over 8 s. Find the least r in [0.05, 1.0] 1/s for which w at 8 s is at most 1 m."
    document = doc(
        "COMPUTE", "ENGINEERING_CTRL", "Pond drain.",
        [sym("t", "independent", "s", ""), sym("w", "state", "m", "3"), sym("r", "parameter", "1/s", "", "0.05", "1.0"),
         sym("w_end", "output_metric", "m", ""), sym("r_least", "output_metric", "1/s", "")],
        [eq("eq_w", "ode", "d(w)/dt", "-r * w"), eq("eq_end", "algebraic_explicit", "w_end", "w", regime="t == 8")],
        items=[claim("c1", "HYPOTHESIS_CLAIM", "w_end <= 1", "w at 8 s is at most 1 m", "forall_domain", "none", "m"),
               claim("d1", "OPERATING_DOMAIN", "0.05 <= r and r <= 1.0", "r in [0.05, 1.0] 1/s"),
               claim("q1", "REQUESTED_QUANTITY", "r_least", "Find the least r")],
        functionals=[], ledger=[], indep="t", lo="0", hi="8",
    )
    document["analyses"] = [{"id": "an_1", "kind": "min_satisfying", "states": [], "parameter": "r", "output": "r_least"}]
    if not asked:  # the sought value has no symbol or request of its own: the condition itself is marked as the boundary
        document["symbols"] = [s for s in document["symbols"] if s["name"] != "r_least"]
        del document["intent_items"][2]
        document["intent_items"][0].update(role="REQUESTED_QUANTITY", quantifier="boundary_threshold")
    state = _run(prompt, document, tmp_path)
    assert state.status == "COMPUTED_NO_CLAIM", state.reason_code
    record = state.meaningfulness_certificate.boundary
    assert record["status"] == "BOUNDARY_CERTIFIED"
    low, high = record["bracket"]
    assert low <= math.log(3.0) / 8.0 <= high and high - low < 2e-6


def test_units_of_bare_number_coefficients_are_solved_from_the_equation() -> None:
    prompt = "The population x (thousands per hectare) obeys dx/dt = 0.55 x (1 - x/9) - 2.5 x^2/(1.21 + x^2), x(0) = 1. Find the equilibria."
    document = doc(
        "COMPUTE", "ECOLOGY_EPIDEM", "Equilibria of a logistic model with a saturating loss.",
        [sym("t", "independent", "day", "0", "0", "100"), sym("x", "state", "thousands per hectare", "1"),
         sym("r", "constant", "1/day", "0.55"), sym("K", "constant", "1", "9"),
         sym("a", "constant", "1/day", "2.5"), sym("b", "constant", "1", "1.21")],
        [eq("eq_x", "ode", "d(x)/dt", "r * x * (1 - x / K) - a * x^2 / (b + x^2)")],
        items=[claim("rq", "REQUESTED_QUANTITY", "x_eq", "Find the equilibria")],
        functionals=[], ledger=[], indep="t", lo="0", hi="100",
    )
    document["analyses"] = [dict(id="an_eq", kind="equilibrium", states=["x"], parameter="", output="x_eq")]
    compiled = compile_blueprint(document, mode="research", user_prompt=prompt)
    assert compiled.ok, compiled.diagnostics
    units = {s.name: s.unit for s in compiled.blueprint.symbols}
    assert parse_unit(units["K"]).dim == parse_unit("thousands per hectare").dim
    assert parse_unit(units["a"]).dim == parse_unit("thousands per hectare / day").dim
    assert parse_unit(units["b"]).dim == parse_unit("(thousands per hectare)^2").dim
    assert any(note.startswith("inferred_unit:") for note in compiled.advisories)


def test_a_unit_the_request_states_is_never_replaced_by_an_inferred_one() -> None:
    prompt = "The level h obeys dh/dt = 0.7 - 0.2 h with 0.2 per hour, h(0) = 1 m."
    document = doc(
        "COMPUTE", "PHYSICS_THERMO", "Level.",
        [sym("t", "independent", "h", "0", "0", "10"), sym("h", "state", "m", "1"),
         sym("q", "constant", "m", "0.7"), sym("c", "constant", "1/h", "0.2")],
        [eq("eq_h", "ode", "d(h)/dt", "q - c * h")],
        items=[claim("rq", "REQUESTED_QUANTITY", "h_final", "level")],
        functionals=[dict(id="h_final", op="final", target="h", window_low="", window_high="")],
        ledger=[], indep="t", lo="0", hi="10",
    )
    compiled = compile_blueprint(document, mode="research", user_prompt=prompt)
    assert compiled.ok, compiled.diagnostics
    units = {s.name: s.unit for s in compiled.blueprint.symbols}
    assert units["c"] == "1/h" and parse_unit(units["q"]).dim == parse_unit("m/h").dim
    assert [n.split("=")[0] for n in compiled.advisories if n.startswith("inferred_unit:")] == ["inferred_unit:q"]


def test_values_the_model_invented_for_a_parameter_are_not_a_sweep() -> None:
    prompt = "For dh/dt = 0.7 - c h with h(0) = 1 m and c = 0.2 per hour, what is the level after 10 hours?"
    parameter = sym("c", "parameter", "1/h", "0.2", "0.1", "0.3")
    parameter["discrete_values"] = ["0.1", "0.2", "0.3"]
    document = doc(
        "COMPUTE", "PHYSICS_THERMO", "Level after ten hours.",
        [sym("t", "independent", "h", "0", "0", "10"), sym("h", "state", "m", "1"), parameter, sym("q", "constant", "m/h", "0.7")],
        [eq("eq_h", "ode", "d(h)/dt", "q - c * h")],
        items=[claim("rq", "REQUESTED_QUANTITY", "h_final", "what is the level after 10 hours")],
        functionals=[dict(id="h_final", op="final", target="h", window_low="", window_high="")],
        ledger=[], indep="t", lo="0", hi="10",
    )
    compiled = compile_blueprint(document, mode="research", user_prompt=prompt)
    assert [f.id for f in compiled.blueprint.functionals] == ["h_final"]
    assert not any(note.startswith("scenario_expansion:") for note in compiled.advisories)


def test_an_event_predicate_may_not_read_a_reduction_over_the_whole_run() -> None:
    prompt = "For dh/dt = 1 - 0.5 (h - 1)^2 with h(0) = 0, what is the largest level in 10 hours and when does it occur?"
    states = [sym("t", "independent", "h", "0", "0", "10"), sym("h", "state", "m", "0"), sym("k", "constant", "1/h", "0.5")]
    def model(event: str):
        return doc(
            "COMPUTE", "PHYSICS_THERMO", "Largest level and when.", states + [sym("u", "constant", "m/h", "1"), sym("w", "constant", "m", "1")],
            [eq("eq_h", "ode", "d(h)/dt", "u - k * (h - w)^2 / w")],
            items=[claim("q1", "REQUESTED_QUANTITY", "h_max", "largest level"), claim("q2", "REQUESTED_QUANTITY", "t_peak", "when does it occur")],
            functionals=[dict(id="h_max", op="max", target="h", window_low="", window_high=""),
                         dict(id="t_peak", op="first_time", target=event, window_low="", window_high="")],
            ledger=[], indep="t", lo="0", hi="10")
    bad = compile_blueprint(model("h == h_max"), mode="research", user_prompt=prompt)
    assert any(d.offending_id == "t_peak" and d.error_code == "E_CONTRACT_VIOLATION" for d in bad.diagnostics), bad.diagnostics
    good = compile_blueprint(model("u - k * (h - w)^2 / w <= 0"), mode="research", user_prompt=prompt)
    assert not any(d.offending_id == "t_peak" for d in good.diagnostics), good.diagnostics


def test_the_symbol_an_equation_is_solved_for_is_an_unknown_not_an_input() -> None:
    def model(role: str, value: str):
        return doc(
            "COMPUTE", "PHYSICS_THERMO", "Angle for a target value.",
            [sym("a", role, "1", value, "0", "1.5"), sym("y", "output_metric", "1", "")],
            [eq("eq_y", "algebraic_explicit", "y", "sin(2 * a)"), eq("eq_a", "implicit_residual", "0", "y - 0.5", solve="a")],
            items=[claim("q1", "REQUESTED_QUANTITY", "a", "At what angle a")], functionals=[], ledger=[],
            indep="a" if role == "independent" else "", lo="0" if role == "independent" else "", hi="1.5" if role == "independent" else "")
    invented = compile_blueprint(model("independent", "0"), mode="research", user_prompt="At what angle does sin(2 a) equal 0.5?")
    assert invented.ok, invented.diagnostics
    assert [(s.role, s.value_expr) for s in invented.blueprint.symbols if s.name == "a"] == [("auxiliary", "")]
    stated = compile_blueprint(model("parameter", "0"), mode="research", user_prompt="a starts at 0. At what angle does sin(2 a) equal 0.5?")
    assert any(d.offending_id == "eq_a" and d.error_code == "E_CONTRACT_VIOLATION" for d in stated.diagnostics), stated.diagnostics


def test_a_value_the_request_pins_is_the_whole_domain_of_the_parameter() -> None:
    prompt = "A tank starts at 20 and loses 8 percent of its volume per day. Show that the volume stays below 25."
    def model(rate):
        return doc(
            "UNIVERSAL", "ENGINEERING_CTRL", "Draining tank.",
            [sym("t", "independent", "d", "0", "0", "30"), sym("V", "state", "1", "20"), rate],
            [eq("eq_V", "ode", "d(V)/dt", "-k * V")],
            items=[claim("c1", "HYPOTHESIS_CLAIM", "V_max < 25", "the volume stays below 25", "forall_domain", "none", "1"),
                   claim("o1", "OPERATING_DOMAIN", "k == 0.08", "loses 8 percent of its volume per day")],
            functionals=[dict(id="V_max", op="max", target="V", window_low="", window_high="")], ledger=[], indep="t", lo="0", hi="30")
    widened = compile_blueprint(model(sym("k", "parameter", "1/d", "0.08", "0", "1")), mode="research", user_prompt=prompt)
    assert widened.ok, widened.diagnostics
    k = next(s for s in widened.blueprint.symbols if s.name == "k")
    assert (k.domain_low, k.domain_high) == ("", "")
    ranged = compile_blueprint(model(sym("k", "parameter", "1/d", "0.05", "0", "1")), mode="research", user_prompt=prompt)
    assert next(s for s in ranged.blueprint.symbols if s.name == "k").domain_high == "1"  # a different value is not a pin


def _stated_value_document(prompt_domain: tuple[str, str]):
    from tests.fixtures.nl.golden_blueprints import claim, doc, eq, sym
    return doc(
        "UNIVERSAL", "ENGINEERING_CTRL", "Reservoir.",
        [sym("t", "independent", "d", "0", "0", "30"), sym("V", "state", "m^3", "20000"),
         sym("k", "parameter", "1/d", "0.08", *prompt_domain)],
        [eq("eq_v", "ode", "d(V)/dt", "5000 - k*V")],
        items=[claim("c1", "HYPOTHESIS_CLAIM", "V_end < 70000", "stays below 70000", "forall_domain", "always", "m^3")],
        indep="t", lo="0", hi="30",
    )


@pytest.mark.parametrize("prompt, bounds, kept", [
    ("A reservoir gains 5000 per day and loses 8 percent of its volume per day; it starts at 20000. Show V stays below 70000.", ("0", "1"), False),
    ("A reservoir gains 5000 per day and loses 8 percent of its volume per day; it starts at 20000. Show V stays below 70000.", ("0.05", "0.1"), False),
    ("A reservoir gains 5000 per day and loses between 5 and 10 percent per day; it starts at 20000. Show V stays below 70000.", ("0.05", "0.1"), True),
    ("A reservoir gains 5000 per day and loses 8 percent per day, for any loss rate in range; starts at 20000. Show V stays below 70000.", ("0", "1"), True),
    # A number or a range word elsewhere in the request says nothing about the symbol the model gave an invented range.
    ("A reservoir gains 5000 per day with a loss constant k of 0.08 per day. Note V(0) is the starting volume of 20000. Show V stays below 70000.", ("0", "1"), False),
    ("A reservoir gains 5000 per day with a loss constant k of 0.08 per day, starting at 20000. Doses are 100% of the label. Show V stays below 70000.", ("0", "1"), False),
    ("A reservoir gains 5000 per day with a loss constant k of 0.08 per day, starting at 20000. Show that for every time V stays below 70000.", ("0", "1"), False),
    ("A reservoir gains 5000 per day with a loss constant k of 0.08 per day, which varies by site; starts at 20000. Show V stays below 70000.", ("0", "1"), True),
])
def test_a_range_the_request_never_gave_is_not_the_domain_of_a_value_it_did(prompt, bounds, kept) -> None:
    from invar_agent.nl.normalize import normalize_blueprint
    from invar_agent.nl.contracts import IntentBlueprint
    document = _stated_value_document(bounds)
    document.setdefault("builder_overlay", {"calibration_targets": [], "dataset_bindings": [], "enabled": False, "input_ports": [],
                                            "leaf_extensions": [], "leaf_outputs": [], "output_ports": [], "profiles": [],
                                            "sweep_parameters": [], "target_languages": []})
    blueprint = IntentBlueprint.model_validate(document)
    out = normalize_blueprint(blueprint, user_prompt=prompt)
    k = next(s for s in out.blueprint.symbols if s.name == "k")
    assert bool(k.domain_low or k.domain_high) is kept


def test_a_rate_written_with_its_sign_is_a_value_the_request_gave() -> None:
    from invar_agent.nl.contracts import IntentBlueprint
    from invar_agent.nl.normalize import normalize_blueprint
    document = _stated_value_document(("0", "1"))
    document["symbols"][2]["value_expr"] = "0.2"
    document.setdefault("builder_overlay", {"calibration_targets": [], "dataset_bindings": [], "enabled": False, "input_ports": [],
                                            "leaf_extensions": [], "leaf_outputs": [], "output_ports": [], "profiles": [],
                                            "sweep_parameters": [], "target_languages": []})
    prompt = "A sample decays as dP/dt = -0.2 P per day starting from P(0) = 100. Show that P is below 40 at day 5."
    k = next(s for s in normalize_blueprint(IntentBlueprint.model_validate(document), user_prompt=prompt).blueprint.symbols if s.name == "k")
    assert not (k.domain_low or k.domain_high)  # [0, 1] is the model's own range: 100 / 100 and P(0) are not bounds the request gave


def test_an_initial_value_written_as_a_name_of_its_own_is_declared_with_the_state_value() -> None:
    from invar_agent.nl.contracts import IntentBlueprint
    from invar_agent.nl.normalize import normalize_blueprint
    document = _stated_value_document(("", ""))
    document["functionals"] = [dict(id="V_ratio", op="final", target="V/V0", window_low="", window_high="")]
    document.setdefault("builder_overlay", {"calibration_targets": [], "dataset_bindings": [], "enabled": False, "input_ports": [],
                                            "leaf_extensions": [], "leaf_outputs": [], "output_ports": [], "profiles": [],
                                            "sweep_parameters": [], "target_languages": []})
    out = normalize_blueprint(IntentBlueprint.model_validate(document), user_prompt="A reservoir gains 5000 per day, starts at 20000. What fraction remains?")
    v0 = next(s for s in out.blueprint.symbols if s.name == "V0")
    assert v0.role == "constant" and v0.value_expr == "20000" and "declared_initial_value:V0" in out.ledger_notes
