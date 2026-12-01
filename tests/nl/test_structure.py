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
