"""Pass 6–7 lowering, deterministic Rust sealing, ErrorCode coverage & fuzz safety (Section 8, 9.2)."""
from __future__ import annotations

import copy
from typing import get_args

from hypothesis import given, settings, strategies as st

from invar_agent.ir.state_family import MAX_VERIFIER_VARIABLES
from invar_agent.nl import compile_blueprint
from invar_agent.nl.contracts import ErrorCode, blueprint_from_wire
from invar_agent.nl.fidelity import compute_claim_lock
from invar_agent.nl.normalize import normalize_blueprint
from tests.fixtures.nl.golden_blueprints import (
    ALL,
    TRACE1,
    TRACE1_PROMPT,
    TRACE2,
    TRACE2_PROMPT,
    TRACE3A,
    TRACE3A_PROMPT,
    TRACE3B,
    TRACE3B_PROMPT,
    TRACE4,
    TRACE4_PROMPT,
    doc,
    eq,
    sym,
)


def test_all_five_golden_blueprints_compile_and_seal_deterministically() -> None:
    for name, (mode, prompt, payload) in ALL.items():
        r1 = compile_blueprint(payload, mode=mode, user_prompt=prompt)
        assert r1.ok, f"{name} failed: {r1.diagnostics}"
        r2 = compile_blueprint(payload, mode=mode, user_prompt=prompt)
        assert r2.ok
        assert r1.blueprint_digest == r2.blueprint_digest

        if mode == "research":
            assert r1.sealed_sciir is not None
            assert r2.sealed_sciir is not None
            assert r1.sealed_sciir.sciir_commitment_blake3 == r2.sealed_sciir.sciir_commitment_blake3
            assert r1.sealed_sciir.ihcg_v1_commitment_blake3 == r2.sealed_sciir.ihcg_v1_commitment_blake3
        else:
            assert r1.builder_payload is not None
            assert r1.builder_payload.blueprint_digest == r2.builder_payload.blueprint_digest

    # Check specific golden archetypes / kinds
    r3a = compile_blueprint(TRACE3A, mode="builder", user_prompt=TRACE3A_PROMPT)
    assert r3a.builder_payload is not None and r3a.builder_payload.program_kind == "RootFind"
    r3b = compile_blueprint(TRACE3B, mode="builder", user_prompt=TRACE3B_PROMPT)
    assert r3b.builder_payload is not None and r3b.builder_payload.program_kind == "DiscreteTimeSystem"


def test_line1_temporal_functional_auto_synthesis() -> None:
    # Remove explicit A_min functional and write claim directly on bare state A
    p = copy.deepcopy(TRACE2)
    p["functionals"] = []
    p["intent_items"][0]["predicate_expr"] = "A >= 4.0"
    res = compile_blueprint(p, mode="research", user_prompt=TRACE2_PROMPT)
    assert res.ok, res.diagnostics
    assert res.sealed_sciir is not None
    # Blueprint claim predicate text stays untouched; lowered obligation uses synthesized A_min
    assert res.blueprint is not None
    assert res.blueprint.intent_items[0].predicate_expr == "A >= 4.0"
    assert any(obs.reduction == "TRAJECTORY_MIN" for obs in res.sealed_sciir.ir.observables)


def test_every_error_code_reachable_through_compile_blueprint() -> None:
    """Section 8 Sprint 1 exit criterion: every ErrorCode has a trigger that raises it."""
    seen: set[str] = set()

    def trigger(payload, mode="research", prompt="Compute y.") -> None:
        r = compile_blueprint(payload, mode=mode, user_prompt=prompt)
        assert not r.ok, f"Expected failure for {payload}"
        seen.update(d.error_code for d in r.diagnostics)

    # E_SCHEMA
    trigger({"bad": True})
    # E_PARSE_SYNTAX
    trigger(doc("COMPUTE", "PHYSICS_THERMO", "s", [sym("y", "output_metric", "1", prov="derived")], [eq("e1", "algebraic_explicit", "y", "1 + * 2")]))
    # E_UNSUPPORTED_SYNTAX
    trigger(doc("COMPUTE", "PHYSICS_THERMO", "s", [sym("x", "constant", "1", "1"), sym("y", "output_metric", "1", prov="derived")], [eq("e1", "algebraic_explicit", "y", "d(x)/dt")]))
    # E_AMBIGUOUS_LOG_BASE
    trigger(doc("COMPUTE", "PHYSICS_THERMO", "s", [sym("x", "constant", "1", "2"), sym("y", "output_metric", "1", prov="derived")], [eq("e1", "algebraic_explicit", "y", "log(x)")]))
    # E_RESERVED_IDENTIFIER
    trigger(doc("COMPUTE", "PHYSICS_THERMO", "s", [sym("x", "constant", "1", "2"), sym("y", "output_metric", "1", prov="derived")], [eq("e1", "algebraic_explicit", "y", "x__bad + 1")]))
    # E_ALIAS_COLLISION
    trigger(doc("COMPUTE", "PHYSICS_THERMO", "s", [sym("X", "constant", "1", "1"), sym("x", "output_metric", "1", prov="derived")], [eq("e1", "algebraic_explicit", "x", "X")]))
    # E_UNDEFINED_SYMBOL
    trigger(doc("COMPUTE", "PHYSICS_THERMO", "s", [sym("y", "output_metric", "1", prov="derived")], [eq("e1", "algebraic_explicit", "y", "ghost + 1")]))
    # E_DANGLING_REFERENCE for unmatched ledger refs is deterministic Line 1 hygiene
    # (re-pointed to root); direct structural coverage lives in test_structure.
    # E_UNIT_UNKNOWN
    trigger(doc("COMPUTE", "PHYSICS_THERMO", "s", [sym("x", "constant", "furlongs", "1"), sym("y", "output_metric", "1", prov="derived")], [eq("e1", "algebraic_explicit", "y", "1")]))
    # E_UNIT_INCOHERENT (Builder fractional dimension)
    b_frac = copy.deepcopy(TRACE3A)
    b_frac["symbols"][0]["unit"] = "sqrt(m)"
    trigger(b_frac, mode="builder", prompt=TRACE3A_PROMPT)
    # E_CLAIM_UNIT_MISMATCH
    c_um = copy.deepcopy(TRACE2)
    c_um["intent_items"][0]["unit"] = "s"
    trigger(c_um, prompt=TRACE2_PROMPT)
    # E_DIMENSIONAL_MISMATCH
    d_mm = copy.deepcopy(TRACE2)
    for s in d_mm["symbols"]:
        if s["name"] == "u":
            s["unit"] = "mM"
    trigger(d_mm, prompt=TRACE2_PROMPT)
    # E_AFFINE_UNIT_CALCULUS
    trigger(doc("COMPUTE", "PHYSICS_THERMO", "s", [sym("t1", "constant", "degC", "20"), sym("t2", "constant", "degC", "30"), sym("y", "output_metric", "K", prov="derived")], [eq("e1", "algebraic_explicit", "y", "t1 + t2")]))
    # E_UNDERDETERMINED_SYSTEM
    u_sys = copy.deepcopy(TRACE1)
    u_sys["equations"] = u_sys["equations"][:-1]
    u_sys["assumptions_ledger"] = [a for a in u_sys["assumptions_ledger"] if a["symbol_or_eq_ref"] != "eq_drive"]
    trigger(u_sys, prompt=TRACE1_PROMPT)
    # E_OVERDETERMINED_SYSTEM
    o_sys = copy.deepcopy(TRACE1)
    o_sys["equations"].append(eq("e_dup", "algebraic_explicit", "net_drive_half", "1.0"))
    trigger(o_sys, prompt=TRACE1_PROMPT)
    # E_ALGEBRAIC_LOOP
    trigger(doc("COMPUTE", "PHYSICS_THERMO", "s", [sym("a", "auxiliary", "1", prov="derived"), sym("b", "auxiliary", "1", prov="derived")], [eq("e1", "algebraic_explicit", "a", "b + 1"), eq("e2", "algebraic_explicit", "b", "a + 1")]))
    # E_CONSERVATION_MISMATCH
    c_mm = copy.deepcopy(TRACE2)
    c_mm["conservation_pools"][0]["total_expr"] = "99.0"
    trigger(c_mm, prompt=TRACE2_PROMPT)
    # E_REGIME_GAP & E_REGIME_OVERLAP
    g_bp = copy.deepcopy(TRACE2)
    g_bp["equations"] = [e for e in g_bp["equations"] if e["id"] != "eq_u2"]
    trigger(g_bp, prompt=TRACE2_PROMPT)
    ov_bp = copy.deepcopy(TRACE2)
    ov_bp["equations"][0]["regime_condition"] = "t <= 15"
    trigger(ov_bp, prompt=TRACE2_PROMPT)
    # E_DROPPED_REGIME_BRANCH & E_NUMERIC_LITERAL_LOST (prompt has burst 2.4 for 10 <= t < 30, model replaces with constant 0.5)
    dr_bp = copy.deepcopy(TRACE2)
    dr_bp["equations"] = [e for e in dr_bp["equations"] if e["id"] not in ("eq_u1", "eq_u2", "eq_u3")]
    dr_bp["equations"].insert(0, eq("eq_u_const", "algebraic_explicit", "u", "0.5"))
    trigger(dr_bp, prompt=TRACE2_PROMPT)
    # E_PREDICATE_DRIFT
    pd_bp = copy.deepcopy(TRACE2)
    pd_bp["intent_items"][0]["predicate_expr"] = "A_min <= 4.0"
    trigger(pd_bp, prompt=TRACE2_PROMPT)
    # E_UNGROUNDED_CLAIM
    ug_bp = copy.deepcopy(TRACE2)
    ug_bp["intent_items"][0]["source_quote"] = "Claim: A(t) remains"
    trigger(ug_bp, prompt=TRACE2_PROMPT)
    # E_GAMED_CLAIM_DEMOTION
    gc_bp = copy.deepcopy(TRACE2)
    gc_bp["intent_items"] = [it for it in gc_bp["intent_items"] if it["id"] != "claim_1"]
    trigger(gc_bp, prompt=TRACE2_PROMPT)
    # E_UNSUPPORTED_ARCHETYPE
    trigger(TRACE3B, mode="research", prompt=TRACE3B_PROMPT)
    # E_PROBE_OUT_OF_DOMAIN (out-of-horizon functional window; period/partial windows are now supported in Pillar 1)
    pod_bp = copy.deepcopy(TRACE2)
    pod_bp["functionals"].append(dict(id="A_win", op="max", target="A", window_low="-5", window_high="10"))
    trigger(pod_bp, prompt=TRACE2_PROMPT)
    # E_STATE_FAMILY_BUDGET
    fb_bp = doc("COMPUTE", "PHYSICS_THERMO", "s", [sym("t", "independent", "s", "0"), sym("L", "constant", "m", "1"), sym("u", "state", "1", "0")], [], indep="t", lo="0", hi="1")
    fb_bp["families"] = [dict(id="f1", state_name="u", rhs_expr="lap(u)", axes=[dict(length_symbol="L", coordinate_symbol="x", grid_points=MAX_VERIFIER_VARIABLES + 8, bc_low_kind="dirichlet", bc_low_value="0", bc_high_kind="dirichlet", bc_high_value="0")])]
    trigger(fb_bp)
    # E_DOMAIN_UNBOUND: half-open domains are deterministic Line 1 hygiene and are
    # normalized before structural validation; they therefore cannot still surface
    # through compile_blueprint.  Direct structural coverage lives in test_structure.
    # Missing literature provenance rows are synthesized deterministically in Line 1
    # hygiene; direct E_CONTRACT_VIOLATION structural coverage lives in test_structure.

    # E_TEMPORAL_SCOPE_UNBOUND (an invariant claim read from the end value)
    ts_bp = copy.deepcopy(TRACE2)
    ts_bp["functionals"][0]["op"] = "final"
    trigger(ts_bp, prompt=TRACE2_PROMPT)
    all_codes = set(get_args(ErrorCode)) - {"E_UNSUPPORTED_FUNCTIONAL", "E_DOMAIN_UNBOUND", "E_CONTRACT_VIOLATION", "E_DANGLING_REFERENCE"}
    missing = all_codes - seen
    assert not missing, f"ErrorCodes not triggered by test suite: {sorted(missing)}"


@settings(max_examples=50, deadline=None)
@given(
    payload=st.dictionaries(
        keys=st.text(min_size=0, max_size=20),
        values=st.one_of(st.none(), st.booleans(), st.integers(), st.floats(), st.text(max_size=30), st.lists(st.integers(), max_size=5)),
        max_size=12,
    )
)
def test_compile_blueprint_never_raises_uncaught_exceptions(payload) -> None:
    res = compile_blueprint(payload, mode="research", user_prompt="Test arbitrary payload")
    assert isinstance(res.ok, bool)


def test_r6_hygiene_normalization_deterministic_and_claim_preserving() -> None:
    bp_wire = copy.deepcopy(TRACE2)
    for s in bp_wire["symbols"]:
        if s["name"] == "A":
            s["domain_low"] = "0"
            s["domain_high"] = ""
    bp_wire["assumptions_ledger"].append(
        dict(id="asm_prefixed", symbol_or_eq_ref="equations eq_u1", assumption_text="prefixed", justification="test")
    )
    bp = blueprint_from_wire(bp_wire, mode="research")
    n1 = normalize_blueprint(bp, user_prompt=TRACE2_PROMPT)
    n2 = normalize_blueprint(n1.blueprint, user_prompt=TRACE2_PROMPT)
    assert n1.blueprint.model_dump(mode="json") == n2.blueprint.model_dump(mode="json")
    assert compute_claim_lock(n1.blueprint) == compute_claim_lock(bp)
    sym_a = next(s for s in n1.blueprint.symbols if s.name == "A")
    assert sym_a.domain_low == "" and sym_a.domain_high == "" and sym_a.positivity == "nonnegative"
    assert any(a.symbol_or_eq_ref == "eq_u1" for a in n1.blueprint.assumptions_ledger if a.id == "asm_prefixed")
