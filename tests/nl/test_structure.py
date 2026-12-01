"""Passes 3–5 structural analysis tests (Section 5.3–5.5, 9.2)."""
from __future__ import annotations

import copy

from invar_agent.nl.contracts import blueprint_from_wire
from invar_agent.nl.structure import analyze_structure
from tests.fixtures.nl.golden_blueprints import TRACE1, TRACE2, TRACE3A, TRACE3B, doc, eq, sym


def test_under_and_over_determined_systems() -> None:
    under = copy.deepcopy(TRACE1)
    under["equations"] = under["equations"][:-1]  # drops net_drive_half equation
    under["assumptions_ledger"] = [a for a in under["assumptions_ledger"] if a["symbol_or_eq_ref"] != "eq_drive"]
    bp_u = blueprint_from_wire(under, mode="research")
    res_u = analyze_structure(bp_u, mode="research")
    assert not res_u.ok
    assert any(d.error_code == "E_UNDERDETERMINED_SYSTEM" and d.offending_id == "net_drive_half" for d in res_u.diagnostics)

    over = copy.deepcopy(TRACE1)
    over["equations"].append(eq("eq_dup", "algebraic_explicit", "net_drive_half", "1.0"))
    bp_o = blueprint_from_wire(over, mode="research")
    res_o = analyze_structure(bp_o, mode="research")
    assert not res_o.ok
    assert any(d.error_code == "E_OVERDETERMINED_SYSTEM" for d in res_o.diagnostics)


def test_algebraic_loop_detected() -> None:
    cyc = doc(
        "COMPUTE", "PHYSICS_THERMO", "Cyclic algebraic definitions.",
        [sym("a", "auxiliary", "1", prov="derived"), sym("b", "auxiliary", "1", prov="derived")],
        [eq("eq_a", "algebraic_explicit", "a", "b + 1"), eq("eq_b", "algebraic_explicit", "b", "a + 1")],
    )
    res = analyze_structure(blueprint_from_wire(cyc, mode="research"), mode="research")
    assert not res.ok
    assert any(d.error_code == "E_ALGEBRAIC_LOOP" for d in res.diagnostics)


def test_regime_gap_and_overlap_detected() -> None:
    gap = copy.deepcopy(TRACE2)
    gap["equations"] = [e for e in gap["equations"] if e["id"] != "eq_u2"]
    res_gap = analyze_structure(blueprint_from_wire(gap, mode="research"), mode="research")
    assert not res_gap.ok
    assert any(d.error_code == "E_REGIME_GAP" for d in res_gap.diagnostics)

    ov = copy.deepcopy(TRACE2)
    for e in ov["equations"]:
        if e["id"] == "eq_u1":
            e["regime_condition"] = "t <= 15"
    res_ov = analyze_structure(blueprint_from_wire(ov, mode="research"), mode="research")
    assert not res_ov.ok
    assert any(d.error_code == "E_REGIME_OVERLAP" for d in res_ov.diagnostics)


def test_conservation_pool_mismatch_detected() -> None:
    bad_init = copy.deepcopy(TRACE2)
    bad_init["conservation_pools"][0]["total_expr"] = "12.0"
    res1 = analyze_structure(blueprint_from_wire(bad_init, mode="research"), mode="research")
    assert not res1.ok
    assert any(d.error_code == "E_CONSERVATION_MISMATCH" for d in res1.diagnostics)

    bad_deriv = copy.deepcopy(TRACE2)
    for e in bad_deriv["equations"]:
        if e["id"] == "eq_dD":
            e["rhs"] = "-v_syn + 2 * v_hyd"
    res2 = analyze_structure(blueprint_from_wire(bad_deriv, mode="research"), mode="research")
    assert not res2.ok
    assert any(d.error_code == "E_CONSERVATION_MISMATCH" for d in res2.diagnostics)


def test_archetype_and_program_kind_routing() -> None:
    r1 = analyze_structure(blueprint_from_wire(TRACE1, mode="research"), mode="research")
    assert r1.ok and r1.research_archetype == "ALGEBRAIC_CLOSURE"

    r2 = analyze_structure(blueprint_from_wire(TRACE2, mode="research"), mode="research")
    assert r2.ok and r2.research_archetype == "ODE_PDE"

    r3a = analyze_structure(blueprint_from_wire(TRACE3A, mode="builder"), mode="builder")
    assert r3a.ok and r3a.builder_program_kind == "RootFind"

    r3b = analyze_structure(blueprint_from_wire(TRACE3B, mode="builder"), mode="builder")
    assert r3b.ok and r3b.builder_program_kind == "DiscreteTimeSystem"

    # Recurrence refused in Research mode
    r3b_res = analyze_structure(blueprint_from_wire(TRACE3B, mode="research"), mode="research")
    assert not r3b_res.ok and any(d.error_code == "E_UNSUPPORTED_ARCHETYPE" for d in r3b_res.diagnostics)


def test_alias_collision_dangling_and_family_budget() -> None:
    col = doc(
        "COMPUTE", "PHYSICS_THERMO", "Case collision.",
        [sym("X", "constant", "1", "1"), sym("x", "output_metric", "1", prov="derived")],
        [eq("eq_x", "algebraic_explicit", "x", "X")],
    )
    r_col = analyze_structure(blueprint_from_wire(col, mode="research"), mode="research")
    assert any(d.error_code == "E_ALIAS_COLLISION" for d in r_col.diagnostics)

    dang = copy.deepcopy(TRACE1)
    dang["assumptions_ledger"].append(
        dict(id="asm_bad", symbol_or_eq_ref="nonexistent_sym", assumption_text="x", justification="y")
    )
    r_dang = analyze_structure(blueprint_from_wire(dang, mode="research"), mode="research")
    assert any(d.error_code == "E_DANGLING_REFERENCE" for d in r_dang.diagnostics)

    fam_bp = doc(
        "COMPUTE", "PHYSICS_THERMO", "Big PDE family.",
        [sym("t", "independent", "s", "0"), sym("L", "constant", "m", "1.0"), sym("u", "state", "1", "0.0")],
        [],
        indep="t", lo="0", hi="1",
    )
    fam_bp["families"] = [
        dict(
            id="fam_u",
            state_name="u",
            rhs_expr="lap(u)",
            axes=[dict(length_symbol="L", coordinate_symbol="x", grid_points=40,
                       bc_low_kind="dirichlet", bc_low_value="0", bc_high_kind="dirichlet", bc_high_value="0")],
        )
    ]
    r_fam = analyze_structure(blueprint_from_wire(fam_bp, mode="research"), mode="research")
    assert any(d.error_code == "E_STATE_FAMILY_BUDGET" for d in r_fam.diagnostics)


def test_live_regression_normalizations_and_repair_assumptions_add() -> None:
    """Offline regression lock for Sprint 4a live discoveries."""
    from invar_agent.nl import compile_blueprint
    from invar_agent.nl.contracts import BlueprintPatch, PatchOp
    from invar_agent.nl.repair import apply_blueprint_patch
    from tests.fixtures.nl.golden_blueprints import TRACE2_PROMPT

    # 1. One-sided domain_low="0", domain_high="" on state/output + full-horizon functional window + pool ref in ledger
    bp2 = copy.deepcopy(TRACE2)
    for s in bp2["symbols"]:
        if s["name"] in ("A", "D"):
            s["domain_low"] = "0"
            s["domain_high"] = ""
    bp2["functionals"][0]["window_low"] = "0"
    bp2["functionals"][0]["window_high"] = "60"
    pool_id = bp2["conservation_pools"][0]["id"]
    bp2["assumptions_ledger"].append(
        dict(id="asm_pool_ref", symbol_or_eq_ref=pool_id, assumption_text="conserved", justification="prompt")
    )
    res2 = compile_blueprint(bp2, user_prompt=TRACE2_PROMPT, mode="research")
    assert res2.ok, f"Expected clean compile, got {res2.diagnostics}"

    # 2. Repair patch `add` on assumptions_ledger scoped by symbol_or_eq_ref
    base = blueprint_from_wire(TRACE1, mode="research")
    patch = BlueprintPatch(
        patch_version="invar.patch.v1",
        operations=[
            PatchOp(
                op="add",
                collection="assumptions_ledger",
                target_id="asm_new_ref",
                field="",
                value_json='{"id":"asm_new_ref","symbol_or_eq_ref":"T","assumption_text":"310 K","justification":"physiological"}',
            )
        ],
        residual_clarification=[],
    )
    applied = apply_blueprint_patch(base, patch, allowed_targets=["assumptions_ledger:T"], mode="research")
    assert applied.ok, applied.error
    assert any(a.id == "asm_new_ref" for a in applied.blueprint.assumptions_ledger)


def test_live_regression_round2_universal_fixes() -> None:
    """Offline regression lock for Sprint 4a live discoveries (batch 2)."""
    from invar_agent.nl import compile_blueprint
    from invar_agent.nl.contracts import DiagnosticItem
    from invar_agent.nl.normalize import pre_normalize_raw_blueprint
    from invar_agent.nl.repair import build_diagnostic_slice
    from tests.fixtures.nl.golden_blueprints import TRACE3A, TRACE3A_PROMPT, TRACE3B, TRACE3B_PROMPT

    # 1. pre_normalize_raw_blueprint drops built-in constant 'pi' and disambiguates duplicate eq ids
    raw3a = copy.deepcopy(TRACE3A)
    raw3a["symbols"].append(sym("pi", "constant", "1", "3.141592653589793"))
    raw3a["assumptions_ledger"].append(
        dict(id="asm_pi", symbol_or_eq_ref="pi", assumption_text="pi", justification="math")
    )
    cleaned3a = pre_normalize_raw_blueprint(raw3a)
    assert all(s["name"] != "pi" for s in cleaned3a["symbols"])
    assert all(a["symbol_or_eq_ref"] != "pi" for a in cleaned3a["assumptions_ledger"])
    res3a = compile_blueprint(cleaned3a, user_prompt=TRACE3A_PROMPT, mode="builder")
    assert res3a.ok, res3a.diagnostics

    raw_dup = copy.deepcopy(TRACE1)
    raw_dup["equations"][1]["id"] = raw_dup["equations"][0]["id"]
    cleaned_dup = pre_normalize_raw_blueprint(raw_dup)
    assert len({e["id"] for e in cleaned_dup["equations"]}) == len(cleaned_dup["equations"])

    # 2. Comma-separated assumptions_ledger refs + independent 't' vs state 'T' + redundant analytic duplicate
    cool = doc(
        "COMPUTE",
        "PHYSICS_THERMO",
        "Linear cooling.",
        [
            sym("t", "independent", "s", "0"),
            sym("T", "state", "K", "350"),
            sym("T_env", "constant", "K", "300"),
            sym("k", "constant", "1/s", "0.2"),
        ],
        [
            eq("eq_T", "ode", "d(T)/dt", "-k * (T - T_env)"),
            eq("eq_T_analytic", "algebraic_explicit", "T", "T_env + (350 - T_env) * exp(-k * t)"),
        ],
        indep="t",
        lo="0",
        hi="10",
    )
    cool["assumptions_ledger"].append(
        dict(id="asm_multi", symbol_or_eq_ref="T_env, k", assumption_text="given", justification="prompt")
    )
    res_cool = compile_blueprint(cool, user_prompt="Model linear cooling d(T)/dt = -k * (T - T_env) with T(0) = 350 K, T_env = 300 K, k = 0.2 1/s over t in [0, 10] s.", mode="research")
    assert res_cool.ok, res_cool.diagnostics
    assert len([e for e in res_cool.blueprint.equations if e.lhs in ("T", "d(T)/dt")]) == 1

    # 3. dataset_bindings referencing independent_var 'n' in DiscreteTimeSystem
    raw3b = copy.deepcopy(TRACE3B)
    raw3b["builder_overlay"]["dataset_bindings"] = [
        dict(file="signal.csv", column="sample_idx", symbol="n", unit="1", column_role="time")
    ]
    res3b = compile_blueprint(raw3b, user_prompt=TRACE3B_PROMPT, mode="builder")
    assert res3b.ok, res3b.diagnostics

    # 4. build_diagnostic_slice exposes symbols:<missing> on E_UNDEFINED_SYMBOL and dataset_bindings
    bp1 = blueprint_from_wire(TRACE1, mode="research")
    slc = build_diagnostic_slice(
        bp1,
        [
            DiagnosticItem(
                error_code="E_UNDEFINED_SYMBOL",
                offending_collection="equations",
                offending_id=bp1.equations[0].id,
                math_explanation="Undefined symbol 'J_max' in expression.",
                valid_options=[],
            ),
            DiagnosticItem(
                error_code="E_DANGLING_REFERENCE",
                offending_collection="dataset_bindings",
                offending_id="n",
                math_explanation="Dataset binding references undeclared symbol 'n'.",
                valid_options=[],
            ),
        ],
        attempt_number=1,
    )
    assert "symbols:J_max" in slc.allowed_patch_targets
    assert "dataset_bindings:n" in slc.allowed_patch_targets

    # 5. Purely algebraic model with stray trajectory functional (e.g. eta_min) elides it cleanly
    from tests.fixtures.nl.golden_blueprints import claim
    carnot = doc(
        "UNIVERSAL",
        "PHYSICS_THERMO",
        "Carnot efficiency.",
        [
            sym("T_c", "parameter", "K", "300", low="300", high="350"),
            sym("T_h", "parameter", "K", "600", low="600", high="800"),
            sym("eta", "output_metric", "1", prov="derived"),
        ],
        [eq("eq_eta", "algebraic_explicit", "eta", "1 - T_c / T_h")],
        items=[
            claim(
                "c1",
                "HYPOTHESIS_CLAIM",
                "eta_min >= 0.40",
                "Claim: eta >= 0.40 for all T_c in [300.0, 350.0] K and T_h in [600.0, 800.0] K.",
                quant="forall_domain",
                scope="none",
                unit="1",
            )
        ],
        functionals=[dict(id="eta_min", op="min", target="eta", window_low="", window_high="")],
    )
    carnot["feasibility_verdict"] = "NEEDS_CLARIFICATION"
    carnot["clarification_needed"] = ["Confirm ideal Carnot assumption."]
    res_carnot = compile_blueprint(
        carnot,
        user_prompt="Model Carnot efficiency eta = 1 - T_c / T_h with T_c in [300.0, 350.0] K and T_h in [600.0, 800.0] K. Claim: eta >= 0.40 for all T_c in [300.0, 350.0] K and T_h in [600.0, 800.0] K.",
        mode="research",
    )
    assert res_carnot.ok, res_carnot.diagnostics
    assert res_carnot.early_verdict is None
    assert not res_carnot.blueprint.functionals
    assert res_carnot.blueprint.intent_items[0].predicate_expr == "eta >= 0.40"


def test_live_regression_round3_cutover_and_report_locks() -> None:
    """Offline regression lock for Sprint 4a batch-3 fixes & v2 cutover safety."""
    from invar_agent.nl import compile_blueprint
    from invar_agent.nl.engine import DEFAULT_NL_ENGINE, resolve_engine
    from invar_agent.research.claims import ComputationCertificate, ComputedQuantity, seal_computation_certificate
    from invar_agent.research.report import render_meaningfulness_certificate
    from invar_agent.server import ServerState, _nl_llm_callable
    from tests.fixtures.nl.golden_blueprints import claim
    import blake3

    # 1. Default engine is v2, while legacy and shadow remain selectable
    assert DEFAULT_NL_ENGINE == "v2"
    assert resolve_engine("legacy") == "legacy"
    assert resolve_engine("shadow") == "shadow"
    assert resolve_engine("v2") == "v2"

    # 2. _nl_llm_callable returns None when cloud provider has no API key (offline safety)
    st = ServerState.__new__(ServerState)
    st.provider = "gemini"
    st.api_key = ""
    assert _nl_llm_callable(st) is None

    # 3. output_metric referenced in ODE RHS lowers as LetBinding; output_metric bounds cleared;
    #    algebraic independent promoted to parameter; decimal threshold preserved in obligation
    p_joule = "Model P = I^2 * R with R = 10.0 ohm and I in [0.5, 5.0] A. Claim: there exists I in [0.5, 5.0] A such that P >= 50.0 W."
    joule = doc(
        "EXISTENTIAL",
        "PHYSICS_THERMO",
        "Joule heating.",
        [
            sym("R", "constant", "ohm", "10.0"),
            sym("I", "independent", "A", "", low="0.5", high="5.0"),
            sym("P", "output_metric", "W", "", low="2.5", high="250.0", prov="derived"),
        ],
        [eq("eq_P", "algebraic_explicit", "P", "I^2 * R")],
        items=[claim("c1", "HYPOTHESIS_CLAIM", "P >= 50.0", "Claim: there exists I in [0.5, 5.0] A such that P >= 50.0 W.", "exists_domain", "none", "W")],
        indep="I",
    )
    rj = compile_blueprint(joule, user_prompt=p_joule, mode="research")
    assert rj.ok, rj.diagnostics
    i_sym = next(s for s in rj.blueprint.symbols if s.name == "I")
    p_sym = next(s for s in rj.blueprint.symbols if s.name == "P")
    assert i_sym.role == "parameter"
    assert p_sym.domain_low == "" and p_sym.domain_high == ""

    # 4. render_meaningfulness_certificate handles ComputationCertificate (computation_no_claim.v1)
    cert = seal_computation_certificate(
        ComputationCertificate(
            run_id="test_comp",
            ihcg_digest="0" * 64,
            uast_digest="0" * 64,
            purity_audit={},
            quantities=(
                ComputedQuantity(
                    name="T_final",
                    expression="T",
                    unit="K",
                    value=306.76,
                    lo=306.75,
                    hi=306.77,
                    epsilon_total=0.01,
                    method="ALGEBRAIC_INTERVAL",
                ),
            ),
            claim_set_digest=blake3.blake3(b"claimless").hexdigest(),
            blake3_receipt="0" * 64,
        )
    )
    md = render_meaningfulness_certificate(cert)
    assert "COMPUTED_NO_CLAIM" in md
    assert "T_final" in md
