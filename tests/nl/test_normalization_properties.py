"""Properties of the deterministic pre-compile normalisation (offline)."""
from __future__ import annotations

import copy
import re
from typing import get_args, get_origin

import pytest

from invar_agent.ir.units import parse_unit
from invar_agent.nl import compile_blueprint, contracts
from invar_agent.nl.identifiers import EXPRESSION_FIELDS, NAME_FIELDS, remap_identifiers
from invar_agent.nl.normalize import pre_normalize_raw_blueprint
from invar_agent.research.equilibrium import analyze_equilibria
from tests.fixtures.nl.golden_blueprints import TRACE2, TRACE3A, TRACE3A_PROMPT, TRACE3B, asm, claim, doc, eq, sym

_MODELS = {
    "": contracts.IntentBlueprint, "symbols": contracts.IntentSymbol, "equations": contracts.IntentEquation,
    "families": contracts.IntentFamily, "axes": contracts.IntentAxis, "conservation_pools": contracts.IntentPool,
    "functionals": contracts.IntentFunctional, "intent_items": contracts.IntentClaim,
    "analyses": contracts.IntentAnalysis, "assumptions_ledger": contracts.IntentAssumption,
    "builder_overlay": contracts.BuilderIntentOverlay, "dataset_bindings": contracts.IntentColumnBinding,
    "leaf_extensions": contracts.IntentLeaf, "leaf_outputs": contracts.IntentLeafOutput,
}
# Free-text fields that never carry a symbol reference (ids and references are renamed separately).
_NOT_SYMBOLS = {
    "": {"problem_summary", "clarification_needed"},
    "symbols": {"unit", "description"},
    "equations": {"id"},
    "families": {"id"},
    "conservation_pools": {"id"},
    "functionals": {"id", "op"},
    "intent_items": {"id", "unit", "source_quote"},
    "analyses": {"id"},
    "assumptions_ledger": {"id", "symbol_or_eq_ref", "assumption_text", "justification"},
    "dataset_bindings": {"file", "column", "unit"},
    "leaf_extensions": {"id", "intent_summary"},
    "leaf_outputs": {"leaf_id", "enum_values"},
}


def _text_fields(model) -> set[str]:
    found = set()
    for name, info in model.model_fields.items():
        annotation = info.annotation
        if annotation is str or (get_origin(annotation) is list and get_args(annotation) == (str,)):
            found.add(name)
    return found


@pytest.mark.parametrize("collection", sorted(_MODELS))
def test_every_wire_text_field_is_classified(collection: str) -> None:
    renamed = set(EXPRESSION_FIELDS.get(collection, ())) | set(NAME_FIELDS.get(collection, ()))
    classified = renamed | _NOT_SYMBOLS.get(collection, set())
    assert _text_fields(_MODELS[collection]) - classified == set()


@pytest.mark.parametrize("document", [TRACE2, TRACE3A, TRACE3B], ids=["trace2", "trace3a", "trace3b"])
def test_normalisation_is_idempotent(document) -> None:
    once = pre_normalize_raw_blueprint(copy.deepcopy(document))
    assert pre_normalize_raw_blueprint(copy.deepcopy(once)) == once


_PROMPT = "A level z starts at 6 and drains at relative rate k for 9 s with k = 0.4. Claim: z stays below 7 for all t."


def _document(symbol: str, equation_id: str, rate: str):
    return doc(
        "UNIVERSAL", "ENGINEERING_CTRL", "Draining level.",
        [sym("t", "independent", "s", "0"), sym(symbol, "state", "1", "6", "0", "12"),
         sym(rate, "constant", "1/s", "0.4")],
        [eq(equation_id, "ode", f"d({symbol})/dt", f"-{rate}*{symbol}")],
        items=[claim("c1", "HYPOTHESIS_CLAIM", f"{symbol} < 7", "z stays below 7 for all t",
                     "forall_domain", "always", "1")],
        ledger=[asm("a1", equation_id, "linear drain", "prompt")], indep="t", lo="0", hi="9",
    )


def test_non_identifier_names_are_renamed_consistently() -> None:
    raw = _document("z level", "REQ-001", "k.rate")
    out = pre_normalize_raw_blueprint(raw)
    assert [s["name"] for s in out["symbols"]] == ["t", "z_level", "k_rate"]
    equation = out["equations"][0]
    assert (equation["id"], equation["lhs"], equation["rhs"]) == ("REQ_001", "d(z_level)/dt", "-k_rate*z_level")
    assert out["intent_items"][0]["predicate_expr"] == "z_level < 7"
    assert out["intent_items"][0]["source_quote"] == "z stays below 7 for all t"
    assert out["assumptions_ledger"][0]["symbol_or_eq_ref"] == "REQ_001"


def test_renamed_document_compiles_to_the_same_claim_as_a_clean_one() -> None:
    results = [
        compile_blueprint(pre_normalize_raw_blueprint(_document(*names)), mode="research", user_prompt=_PROMPT)
        for names in (("z_level", "eq_z", "k_rate"), ("z level", "eq-z", "k.rate"))
    ]
    for result in results:
        assert result.ok, result.diagnostics
    clean, renamed = (r.sealed_sciir.ir.model_dump(mode="json") for r in results)
    assert renamed["dynamics_or_residuals"] == clean["dynamics_or_residuals"]
    assert renamed["obligations"] == clean["obligations"]


def test_reserved_symbol_name_is_renamed_everywhere() -> None:
    raw = _document("z", "eq_z", "e")
    remap_identifiers(raw)
    assert raw["symbols"][2]["name"] == "e_sym"
    assert raw["equations"][0]["rhs"] == "-e_sym*z"


def test_two_names_collapsing_to_one_alias_are_refused() -> None:
    raw = _document("z level", "eq_z", "z.level")
    with pytest.raises(ValueError, match="E_ALIAS_COLLISION"):
        remap_identifiers(raw)


def _compile(raw, prompt):
    return compile_blueprint(pre_normalize_raw_blueprint(raw), mode="research", user_prompt=prompt)


def test_model_invented_claim_is_dropped_only_when_the_prompt_asks_nothing_testable() -> None:
    raw = _document("z", "eq_z", "k")
    raw["intent_items"][0]["source_quote"] = "words the user never wrote"
    silent = _compile(copy.deepcopy(raw), "Describe how a level z starting at 6 drains for 9 s at relative rate 0.4 per second.")
    assert silent.ok, silent.diagnostics
    assert any(a.startswith("dropped_model_invented_claim:c1") for a in silent.advisories)
    asking = _compile(raw, _PROMPT)
    assert "E_PREDICATE_DRIFT" in {d.error_code for d in asking.diagnostics}


def test_undeclared_independent_variable_is_declared_and_recorded() -> None:
    raw = _document("z", "eq_z", "k")
    raw["symbols"] = [s for s in raw["symbols"] if s["name"] != "t"]
    result = _compile(raw, _PROMPT)
    assert result.ok, result.diagnostics
    declared = next(s for s in result.blueprint.symbols if s.name == "t")
    assert (declared.unit, declared.provenance) == ("s", "assumed_default")
    assert any(a.symbol_or_eq_ref == "t" for a in result.blueprint.assumptions_ledger)


def _kinematic(provenance: str):
    return doc(
        "COMPUTE", "PHYSICS_THERMO", "Falling body.",
        [sym("t", "independent", "s", "0"), sym("h", "state", "m", "100", "0", "200"),
         sym("w", "state", "1", "0", "-100", "100", prov=provenance), sym("g", "constant", "m/s^2", "9.81")],
        [eq("eq_h", "ode", "d(h)/dt", "w"), eq("eq_w", "ode", "d(w)/dt", "-g")],
        items=[claim("q1", "REQUESTED_QUANTITY", "h", "the height h")],
        ledger=[asm("a1", "w", "partner velocity", "kinematics")], indep="t", lo="0", hi="2",
    )


def test_kinematic_partner_without_a_user_unit_gets_the_derivative_unit() -> None:
    prompt = "A body falls from 100 m with g = 9.81 m/s^2. Report the height h over 2 s."
    inferred = _compile(_kinematic("derived"), prompt)
    assert inferred.ok, inferred.diagnostics
    assert next(s for s in inferred.blueprint.symbols if s.name == "w").unit == "(m)/(s)"
    stated = _compile(_kinematic("user_explicit"), prompt)
    assert "E_DIMENSIONAL_MISMATCH" in {d.error_code for d in stated.diagnostics}


def _with_equations(symbols, equations):
    return doc(
        "COMPUTE", "BIOCHEM_SYSTEMS", "Pools.", [sym("t", "independent", "s", "0"), *symbols], equations,
        items=[claim("q1", "REQUESTED_QUANTITY", "a", "the amount a")], indep="t", lo="0", hi="2",
    )


def test_expression_lhs_over_ode_states_becomes_a_conservation_pool() -> None:
    raw = _with_equations(
        [sym("a", "state", "1", "7", "0", "10"), sym("b", "state", "1", "3", "0", "10"), sym("k", "constant", "1/s", "0.3")],
        [eq("eq_a", "ode", "d(a)/dt", "-k*a"), eq("eq_b", "ode", "d(b)/dt", "k*a"),
         eq("eq_total", "algebraic_explicit", "a + b", "10")],
    )
    result = _compile(raw, "Amounts a = 7 and b = 3 exchange at rate k = 0.3 with a + b = 10. Report the amount a.")
    assert result.ok, result.diagnostics
    assert [(p.members, p.coefficients, p.total_expr) for p in result.blueprint.conservation_pools] == [
        (["a", "b"], ["1", "1"], "10")]


def test_expression_lhs_with_an_open_unknown_becomes_a_residual() -> None:
    raw = _with_equations(
        [sym("a", "auxiliary", "1", prov="derived"), sym("c", "constant", "1", "5")],
        [eq("eq_bal", "algebraic_explicit", "a^3 + a", "c")],
    )
    result = _compile(raw, "The amount a satisfies a^3 + a = c with c = 5. Report the amount a.")
    assert result.ok, result.diagnostics
    equation = result.blueprint.equations[0]
    assert (equation.form, equation.lhs, equation.solve_for) == ("implicit_residual", "0", "a")
    assert "E_PARSE_SYNTAX" not in {d.error_code for d in result.diagnostics}


def _existential(items):
    return doc(
        "EXISTENTIAL", "ENGINEERING_CTRL", "Two settings.",
        [sym("m", "auxiliary", "1", "", "1", "4"), sym("n", "parameter", "1", "2", "1", "5")],
        [],
        items=items, indep="", lo="", hi="",
    )


def test_bounded_undefined_quantity_is_swept_and_quantifier_prefix_dropped() -> None:
    raw = _existential([claim("c1", "HYPOTHESIS_CLAIM", "exists m, n: m * n > 30", "m * n > 30",
                              "exists_domain", "none", "1")])
    result = _compile(raw, "Whether some settings give m * n > 30.")
    assert result.ok, result.diagnostics
    assert {s.name: s.role for s in result.blueprint.symbols} == {"m": "parameter", "n": "parameter"}
    assert result.blueprint.intent_items[0].predicate_expr == "m * n > 30"
    assert any(o.target == "c1_value" for o in result.sealed_sciir.ir.observables)


def test_prompts_carry_grammar_only_never_test_vocabulary() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    words = (root / "tests/fixtures/nl/live_prompt_vocabulary.txt").read_text(encoding="utf-8").split()
    for path in sorted((root / "invar_agent/nl/prompts").glob("*.txt")):
        text = path.read_text(encoding="utf-8").lower()
        assert [w for w in words if re.search(rf"\b{w}\b", text)] == [], path.name


def _builder_with(*equations):
    raw = copy.deepcopy(TRACE3A)
    raw["equations"] += list(equations)
    return raw


def _compile_builder(raw):
    return compile_blueprint(pre_normalize_raw_blueprint(raw), mode="builder", user_prompt=TRACE3A_PROMPT)


def test_builder_declares_undeclared_targets_with_the_units_of_their_definition() -> None:
    raw = _builder_with(eq("eq_second", "algebraic_explicit", "gradient_per_length", "pressure_per_bore * 2", "derived"),
                        eq("eq_first", "algebraic_explicit", "pressure_per_bore", "delta_P / D", "derived"))
    result = _compile_builder(raw)
    assert result.ok, result.diagnostics
    declared = {s.name: s for s in result.blueprint.symbols}
    for name in ("pressure_per_bore", "gradient_per_length"):
        assert (declared[name].role, declared[name].provenance) == ("output_metric", "derived")
        assert parse_unit(declared[name].unit).dim == parse_unit("Pa/m").dim
    assert {"pressure_per_bore", "gradient_per_length"} <= {e.lhs_symbol for e in result.builder_payload.equations}


def test_builder_drops_only_unreferenced_unsupported_checks() -> None:
    check = eq("eq_check", "monte_carlo_estimand", "worst_gap", "", "derived")
    dropped = _compile_builder(_builder_with(check))
    assert dropped.ok, dropped.diagnostics
    assert "eq_check" not in {e.id for e in dropped.blueprint.equations}
    assert any("eq_check" in a for a in dropped.advisories)
    wanted = _builder_with(check)
    wanted["symbols"].append(sym("worst_gap", "output_metric", "1", prov="derived"))
    wanted["builder_overlay"]["output_ports"].append("worst_gap")
    assert not _compile_builder(wanted).ok


_STEADY_PROMPT = ("For d(p)/dt = u - (w + 1) * p + p^2 * q and d(q)/dt = w * p - p^2 * q with u = 1.5 and w = 2.4, "
                  "report the fixed point.")


def _restated_system(sign: str, horizon: str = ""):
    symbols = [sym("t", "independent", "1", "0", prov="derived"), sym("u", "constant", "1", "1.5"),
               sym("w", "constant", "1", "2.4"), sym("p", "state", "1"), sym("q", "state", "1"),
               sym("p_s", "output_metric", "1", prov="derived"), sym("q_s", "output_metric", "1", prov="derived")]
    equations = [eq("eq_p", "ode", "d(p)/dt", "u - (w + 1) * p + p^2 * q"),
                 eq("eq_q", "ode", "d(q)/dt", "w * p - p^2 * q"),
                 eq("eq_rq", "implicit_residual", "0", f"{sign}(w * p_s - p_s^2 * q_s)", "derived", solve="q_s"),
                 eq("eq_rp", "implicit_residual", "0", "u - (w + 1) * p_s + p_s^2 * q_s", "derived", solve="p_s")]
    return doc("COMPUTE", "MATHEMATICS", "Fixed point of a two variable system.", symbols, equations,
               items=[claim("rq", "REQUESTED_QUANTITY", "p_s", "report the fixed point", prov="derived_from_user")],
               indep="t", hi=horizon)


@pytest.mark.parametrize("sign", ["", "-"])
def test_residuals_restating_the_rate_laws_are_solved_once(sign: str) -> None:
    result = _compile(_restated_system(sign), _STEADY_PROMPT)
    assert result.ok, result.diagnostics
    assert {s.name for s in result.blueprint.symbols}.isdisjoint({"p_s", "q_s"})
    found = analyze_equilibria(result.sealed_sciir.ir, result.analyses)["equilibria"]
    assert len(found) == 1
    assert found[0]["values"]["p"]["value"] == pytest.approx(1.5, rel=1e-9)
    assert found[0]["values"]["q"]["value"] == pytest.approx(2.4 / 1.5, rel=1e-9)
    # rate-law sign, not the restated one: trace of the Jacobian is w - 1 - u^2
    assert sum(e["re"] for e in found[0]["eigenvalues"]) == pytest.approx(2.4 - 1 - 1.5**2, rel=1e-9)


def test_residuals_are_not_folded_when_the_question_depends_on_time() -> None:
    result = _compile(_restated_system("", horizon="5"), _STEADY_PROMPT)
    assert not any("restate the rate laws" in a for a in result.advisories)
