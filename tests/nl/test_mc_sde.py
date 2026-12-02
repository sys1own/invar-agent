from invar_agent.research.sciir_blueprint import sciir_to_research_blueprint
from invar_agent.nl import compile_blueprint
from invar_agent.nl.contracts import (
    IntentBlueprint,
    IntentEquation,
    IntentSymbol,
    disabled_overlay,
)


def _sym(name, role, unit, value, lo="", hi=""):
    return IntentSymbol(
        name=name,
        role=role,
        unit=unit,
        value_expr=value,
        domain_low=lo,
        domain_high=hi,
        positivity="unspecified",
        discrete_values=[],
        provenance="user_explicit",
        description=name,
    )


def _vasicek_blueprint():
    return IntentBlueprint(
        schema_version="invar.intent.v1",
        feasibility_verdict="OPTIMAL_DIRECT",
        question_kind="COMPUTE",
        scientific_domain="ECON_COMPLEX",
        problem_summary="Estimate the Vasicek terminal short-rate expectation.",
        independent_var="t",
        horizon_low="0",
        horizon_high="2",
        symbols=[
            _sym("t", "independent", "yr", "0", "0", "2"),
            _sym("r", "state", "1", "0.02"),
            _sym("theta", "constant", "1/yr", "0.7"),
            _sym("mu", "constant", "1", "0.04"),
            _sym("sigma", "constant", "1/(yr^0.5)", "0.01"),
        ],
        equations=[
            IntentEquation(
                id="eq_r",
                form="discrete_recurrence",
                lhs="r[n+1]",
                rhs="r[n] + theta * (mu - r[n]) * dt + sigma * dW",
                solve_for="",
                regime_condition="",
                provenance="user_explicit",
            )
        ],
        families=[],
        conservation_pools=[],
        functionals=[],
        intent_items=[],
        analyses=[],
        assumptions_ledger=[],
        builder_overlay=disabled_overlay(),
        clarification_needed=[],
    )


def test_sde_desugars_to_stateless_monte_carlo_map():
    result = compile_blueprint(_vasicek_blueprint(), user_prompt="estimate E[r(2)]", mode="research")
    assert result.ok, [d.model_dump() for d in result.diagnostics]
    ir = result.sealed_sciir.ir
    assert ir.config.kind == "monte_carlo"
    dyn = {eq.target: eq for eq in ir.dynamics_or_residuals}
    assert dyn["r"].semantics.value == "MAP"
    rendered = repr(dyn["r"].expr)
    assert "normal01" in rendered and "dt_step" in rendered
    names = {s.name for s in ir.symbols}
    assert {"dt_step", "mc_seed", "mc_counter", "mc_channel"} <= names
    assert "mc_uniform" not in names


def test_monte_carlo_adapter_uses_ensemble_stream_roles():
    result = compile_blueprint(_vasicek_blueprint(), user_prompt="estimate E[r(2)]", mode="research")
    assert result.ok
    out = sciir_to_research_blueprint(result.sealed_sciir, user_prompt="estimate E[r(2)]")
    evidence = out["ihcg_evidence"]["evidence"]
    assert evidence["equations"]["r"]["kind"] == "ALGEBRAIC"
    roles = {slot["symbol"]: slot.get("stochastic_role") for slot in evidence["slots"]}
    assert "mc_uniform" not in roles
    assert roles["mc_seed"] == "SEED"
    assert roles["mc_counter"] == "COUNTER"
    assert roles["mc_channel"] == "CHANNEL"
    assert "invar_rand_normal" in out["code_template"]
    assert "_mc_next_r" in out["code_template"]


def test_constant_definition_redundancy_does_not_overdetermine():
    def s(name, role, unit, value):
        return IntentSymbol(
            name=name, role=role, unit=unit, value_expr=value,
            domain_low="", domain_high="", positivity="unspecified",
            discrete_values=[], provenance="user_explicit", description=name,
        )
    bp = IntentBlueprint(
        schema_version="invar.intent.v1", feasibility_verdict="OPTIMAL_DIRECT",
        question_kind="COMPUTE", scientific_domain="BIOCHEM_SYSTEMS",
        problem_summary="Decay with a Celsius/Kevin constant identity.",
        independent_var="t", horizon_low="0", horizon_high="1",
        symbols=[
            s("t", "independent", "s", "0"), s("A", "state", "mM", "8"),
            s("T_C", "constant", "degC", "37"), s("T_K", "constant", "K", "310.15"),
            s("k", "constant", "1/s", "0.1"),
        ],
        equations=[
            IntentEquation(id="eq_tk", form="algebraic_explicit", lhs="T_K", rhs="T_C + 273.15", solve_for="", regime_condition="", provenance="user_explicit"),
            IntentEquation(id="eq_a", form="ode", lhs="d(A)/dt", rhs="-k * A", solve_for="", regime_condition="", provenance="user_explicit"),
        ],
        families=[], conservation_pools=[], functionals=[], intent_items=[], analyses=[],
        assumptions_ledger=[], builder_overlay=disabled_overlay(), clarification_needed=[],
    )
    result = compile_blueprint(bp, user_prompt="compute A", mode="research")
    assert result.ok, [d.model_dump() for d in result.diagnostics]


def test_initial_condition_intent_items_bind_state_values_not_function_calls():
    from tests.fixtures.nl.golden_blueprints import TRACE2, TRACE2_PROMPT
    from invar_agent.nl import compile_blueprint
    from invar_agent.nl.contracts import IntentBlueprint, IntentClaim, disabled_overlay

    bp = IntentBlueprint.model_validate(TRACE2 | {"builder_overlay": disabled_overlay()})
    symbols = [x.model_copy(update={"value_expr": ""}) if x.name == "A" else x for x in bp.symbols]
    items = list(bp.intent_items)
    items.append(
        IntentClaim(
            id="domain_A0", role="OPERATING_DOMAIN", predicate_expr="A(0) = 8.0",
            quantifier="none", time_scope="at_end", unit="", config_key="none",
            provenance="user_explicit", source_quote="A(0)=8 mM",
        )
    )
    bp = bp.model_copy(update={"symbols": symbols, "intent_items": items})
    res = compile_blueprint(bp, user_prompt=TRACE2_PROMPT, mode="research")
    assert res.ok, res.diagnostics
    assert not any(i.id == "domain_A0" for i in res.blueprint.intent_items)
    assert next(x for x in res.blueprint.symbols if x.name == "A").value_expr == "8.0"


def test_rounded_literature_constant_binding_yields_to_defining_equation():
    def s(name, role, unit, value, prov="literature_standard"):
        return IntentSymbol(
            name=name, role=role, unit=unit, value_expr=value,
            domain_low="", domain_high="", positivity="unspecified",
            discrete_values=[], provenance=prov, description=name,
        )
    bp = IntentBlueprint(
        schema_version="invar.intent.v1", feasibility_verdict="OPTIMAL_DIRECT",
        question_kind="COMPUTE", scientific_domain="PHYSICS_THERMO",
        problem_summary="Use a rounded reference constant beside its definition.",
        independent_var="", horizon_low="", horizon_high="",
        symbols=[
            s("T_C", "constant", "degC", "37"), s("T_K", "constant", "K", "310"),
            s("y", "output_metric", "K", "", "derived"),
        ],
        equations=[
            IntentEquation(id="eq_tk", form="algebraic_explicit", lhs="T_K", rhs="T_C + 273.15", solve_for="", regime_condition="", provenance="literature_standard"),
            IntentEquation(id="eq_y", form="algebraic_explicit", lhs="y", rhs="T_K", solve_for="", regime_condition="", provenance="derived"),
        ],
        families=[], conservation_pools=[], functionals=[], intent_items=[], analyses=[],
        assumptions_ledger=[], builder_overlay=disabled_overlay(), clarification_needed=[],
    )
    result = compile_blueprint(bp, user_prompt="compute y", mode="research")
    assert result.ok, [d.model_dump() for d in result.diagnostics]
