"""Pillar 3 property & integration tests: Certified SMT UNSAT Core on Refusals."""
from __future__ import annotations

import asyncio
import gc
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from hypothesis import given, settings
import hypothesis.strategies as st
import pytest

from invar_agent.llm.structured import StructuredResult
from invar_agent.nl.contracts import IntentBlueprint, blueprint_from_wire, disabled_overlay
from invar_agent.research.nl_plan import plan_with_nl_frontend
from invar_agent.research.smt import (
    _NonlinearTranslator,
    check_blueprint_feasibility_smt,
    check_invariants_consistent,
)
from invar_agent.runtime.isolation import run_on_z3_thread
from invar_agent.schemas.research import FeasibilityAssessment, FeasibilityVerdict
from tests.test_z3_thread_confinement import z3_release_thread_probe


def _base_wire(
    *,
    feasibility_verdict: str = "OPTIMAL_DIRECT",
    question_kind: str = "COMPUTE",
    symbols: list[dict[str, Any]] | None = None,
    equations: list[dict[str, Any]] | None = None,
    intent_items: list[dict[str, Any]] | None = None,
    problem_summary: str = "Feasibility test model.",
) -> dict[str, Any]:
    return {
        "schema_version": "invar.intent.v1",
        "feasibility_verdict": feasibility_verdict,
        "question_kind": question_kind,
        "scientific_domain": "ENGINEERING_CTRL",
        "problem_summary": problem_summary,
        "independent_var": "t",
        "horizon_low": "0",
        "horizon_high": "10",
        "symbols": symbols or [],
        "equations": equations or [],
        "families": [],
        "conservation_pools": [],
        "functionals": [],
        "intent_items": intent_items or [],
        "analyses": [],
        "assumptions_ledger": [],
        "builder_overlay": disabled_overlay(),
        "clarification_needed": [],
    }


def _sym(name: str, *, role: str = "parameter", unit: str = "1", value_expr: str = "") -> dict[str, Any]:
    return {
        "name": name,
        "role": role,
        "unit": unit,
        "value_expr": value_expr,
        "domain_low": "",
        "domain_high": "",
        "positivity": "unspecified",
        "discrete_values": [],
        "provenance": "user_explicit",
        "description": name,
    }


def _claim(cid: str, expr: str, quote: str, *, role: str = "OPERATING_DOMAIN", unit: str = "") -> dict[str, Any]:
    return {
        "id": cid,
        "role": role,
        "predicate_expr": expr,
        "quantifier": "forall_domain",
        "time_scope": "always",
        "unit": unit,
        "config_key": "none",
        "provenance": "user_explicit",
        "source_quote": quote,
    }


@settings(max_examples=12, deadline=None)
@given(
    lo=st.integers(min_value=20, max_value=100),
    gap=st.integers(min_value=1, max_value=15),
    n_pad=st.integers(min_value=4, max_value=9),
    nonlinear=st.booleans(),
)
def test_property_minimal_unsat_core_equals_planted_conflict(
    lo: int,
    gap: int,
    n_pad: int,
    nonlinear: bool,
) -> None:
    hi = lo - gap
    syms = [_sym("x", role="parameter", unit="1")]
    items = [
        _claim("c_hi", f"x <= {hi}", f"x <= {hi}"),
    ]
    expected = {"c_lo", "c_hi"}
    if nonlinear:
        # y**2 >= lo and x == y**2 with x <= lo - gap is nonlinearly UNSAT (sqrt / square identity)
        syms.append(_sym("y", role="parameter", unit="1"))
        eqs = [{
            "id": "eq_sq",
            "form": "algebraic_explicit",
            "lhs": "x",
            "rhs": "y**2",
            "solve_for": "",
            "regime_condition": "",
            "provenance": "user_explicit",
        }]
        items = [
            _claim("c_lo", f"y**2 >= {lo}", f"y**2 >= {lo}"),
            _claim("c_hi", f"x <= {hi}", f"x <= {hi}"),
        ]
        expected = {"eq_sq", "c_lo", "c_hi"}
    else:
        eqs = []
        items.insert(0, _claim("c_lo", f"x >= {lo}", f"x >= {lo}"))

    pad_quotes: list[str] = []
    for i in range(n_pad):
        pname = f"p_{i}"
        syms.append(_sym(pname, role="parameter", unit="1"))
        q1 = f"{pname} >= {i}"
        items.append(_claim(f"pad_{i}", q1, q1))
        pad_quotes.append(q1)

    prompt = " AND ".join([it["source_quote"] for it in items])
    bp = blueprint_from_wire(
        _base_wire(symbols=syms, equations=eqs, intent_items=items),
        mode="research",
    )
    res = check_blueprint_feasibility_smt(bp, prompt)
    assert res.status == "UNSAT"
    assert res.core_minimal is True
    assert set(res.core_ids) == expected


def test_satisfiable_controls_zero_false_refusals() -> None:
    controls = [
        # 1. Compatible linear bounds
        ("x >= 2 and x <= 10", _base_wire(
            symbols=[_sym("x")],
            intent_items=[_claim("c1", "x >= 2", "x >= 2"), _claim("c2", "x <= 10", "x <= 10")],
        )),
        # 2. Unit-consistent MPa vs kPa feasible
        ("P >= 2000 kPa and P <= 30 MPa", _base_wire(
            symbols=[_sym("P", unit="MPa")],
            intent_items=[
                _claim("c1", "P >= 2000", "P >= 2000 kPa", unit="kPa"),
                _claim("c2", "P <= 30", "P <= 30 MPa", unit="MPa"),
            ],
        )),
        # 3. Feasible nonlinear beam I = b * h**3 / 12
        ("b = 0.2 m, h = 0.3 m, I >= 1e-4 m^4", _base_wire(
            symbols=[_sym("b", unit="m"), _sym("h", unit="m"), _sym("I", unit="m^4")],
            equations=[{
                "id": "eq_I", "form": "algebraic_explicit", "lhs": "I", "rhs": "b * h**3 / 12",
                "solve_for": "", "regime_condition": "", "provenance": "user_explicit",
            }],
            intent_items=[
                _claim("cb", "b == 0.2", "b = 0.2 m", unit="m"),
                _claim("ch", "h == 0.3", "h = 0.3 m", unit="m"),
                _claim("cI", "I >= 1e-4", "I >= 1e-4 m^4", unit="m^4"),
            ],
        )),
        # 4. Piecewise regime equations do not conflict
        ("For t < 10, u = 1; for t >= 10, u = 0.5", _base_wire(
            symbols=[_sym("t", role="independent", unit="s"), _sym("u", role="auxiliary")],
            equations=[
                {"id": "eq_u1", "form": "algebraic_explicit", "lhs": "u", "rhs": "1",
                 "solve_for": "", "regime_condition": "t < 10", "provenance": "user_explicit"},
                {"id": "eq_u2", "form": "algebraic_explicit", "lhs": "u", "rhs": "0.5",
                 "solve_for": "", "regime_condition": "t >= 10", "provenance": "user_explicit"},
            ],
        )),
        # 5. Non-DESIGN HYPOTHESIS_CLAIM is falsifiable hypothesis, not impossible domain constraint
        ("Given x == 1, hypothesize x > 5.", _base_wire(
            question_kind="POLAR",
            symbols=[_sym("x")],
            intent_items=[
                _claim("c_dom", "x == 1", "x == 1", role="OPERATING_DOMAIN"),
                _claim("c_hyp", "x > 5", "x > 5", role="HYPOTHESIS_CLAIM"),
            ],
        )),
    ]
    for prompt, wire in controls:
        bp = blueprint_from_wire(wire, mode="research")
        res = check_blueprint_feasibility_smt(bp, prompt)
        assert res.status in ("SAT", "NOT_APPLICABLE")


def test_lr2b_mpa_and_kpa_unit_conversion_minimal_core() -> None:
    p_mpa = "Operate with P >= 18.0 MPa and P <= 9.0 MPa while T >= 300 K."
    bp_mpa = blueprint_from_wire(
        _base_wire(
            symbols=[_sym("P", unit="MPa"), _sym("T", unit="K")],
            intent_items=[
                _claim("c_lo", "P >= 18.0", "P >= 18.0 MPa", unit="MPa"),
                _claim("c_hi", "P <= 9.0", "P <= 9.0 MPa", unit="MPa"),
                _claim("c_t", "T >= 300", "T >= 300 K", unit="K"),
            ],
        ),
        mode="research",
    )
    res1 = check_blueprint_feasibility_smt(bp_mpa, p_mpa)
    assert res1.status == "UNSAT"
    assert res1.core_minimal is True
    assert set(res1.core_ids) == {"c_lo", "c_hi"}
    assert [it["source_quote"] for it in res1.core_items] == ["P >= 18.0 MPa", "P <= 9.0 MPa"]

    p_mixed = "Operate with P >= 18.0 MPa and P <= 9000 kPa."
    bp_mixed = blueprint_from_wire(
        _base_wire(
            symbols=[_sym("P", unit="MPa")],
            intent_items=[
                _claim("c_lo", "P >= 18.0", "P >= 18.0 MPa", unit="MPa"),
                _claim("c_hi", "P <= 9000", "P <= 9000 kPa", unit="kPa"),
            ],
        ),
        mode="research",
    )
    res2 = check_blueprint_feasibility_smt(bp_mixed, p_mixed)
    assert res2.status == "UNSAT"
    assert set(res2.core_ids) == {"c_lo", "c_hi"}


def test_h7_nonlinear_beam_and_sqrt_constraints() -> None:
    prompt = "b <= 0.1 m and h <= 0.2 m and I >= 0.001 m^4 with density = 7800 kg/m^3 and rho >= 100 kg/m^3"
    bp = blueprint_from_wire(
        _base_wire(
            question_kind="DESIGN",
            symbols=[
                _sym("b", unit="m"),
                _sym("h", unit="m"),
                _sym("I", unit="m^4"),
                _sym("rho", unit="kg/m^3"),
            ],
            equations=[{
                "id": "eq_I",
                "form": "algebraic_explicit",
                "lhs": "I",
                "rhs": "b * h**3 / 12",
                "solve_for": "",
                "regime_condition": "",
                "provenance": "user_explicit",
            }],
            intent_items=[
                _claim("cb", "b > 0 and b <= 0.1", "b <= 0.1 m", unit="m"),
                _claim("ch", "h > 0 and h <= 0.2", "h <= 0.2 m", unit="m"),
                _claim("cI", "I >= 0.001", "I >= 0.001 m^4", role="HYPOTHESIS_CLAIM", unit="m^4"),
                _claim("crho", "rho >= 100", "rho >= 100 kg/m^3", unit="kg/m^3"),
            ],
        ),
        mode="research",
    )
    res = check_blueprint_feasibility_smt(bp, prompt)
    assert res.status == "UNSAT"
    assert res.core_minimal is True
    assert {"eq_I", "cI", "cb__2", "ch__2"}.issubset(set(res.core_ids))
    assert "crho" not in res.core_ids

    # sqrt(x) >= 3 and x <= 4 is UNSAT
    bp_sqrt = blueprint_from_wire(
        _base_wire(
            symbols=[_sym("x")],
            intent_items=[
                _claim("c1", "sqrt(x) >= 3", "sqrt(x) >= 3"),
                _claim("c2", "x <= 4", "x <= 4"),
            ],
        ),
        mode="research",
    )
    res_sqrt = check_blueprint_feasibility_smt(bp_sqrt, "sqrt(x) >= 3 and x <= 4")
    assert res_sqrt.status == "UNSAT"
    assert set(res_sqrt.core_ids) == {"c1", "c2"}


def test_opaque_term_sat_becomes_unknown_and_unsat_gives_minimal_core() -> None:
    bp_sat = blueprint_from_wire(
        _base_wire(
            symbols=[_sym("x")],
            intent_items=[
                _claim("cx", "x >= 1", "x >= 1"),
                _claim("csin", "sin(x) >= 0", "sin(x) >= 0"),
            ],
        ),
        mode="research",
    )
    res_sat = check_blueprint_feasibility_smt(bp_sat, "x >= 1 and sin(x) >= 0")
    assert res_sat.status == "SAT"
    assert res_sat.inexact is True
    assert res_sat.exact is False

    bp_unsat = blueprint_from_wire(
        _base_wire(
            symbols=[_sym("x")],
            intent_items=[
                _claim("c_lo", "x >= 10", "x >= 10"),
                _claim("c_hi", "x <= 5", "x <= 5"),
                _claim("csin", "sin(x) >= 0", "sin(x) >= 0"),
            ],
        ),
        mode="research",
    )
    res_unsat = check_blueprint_feasibility_smt(bp_unsat, "x >= 10 and x <= 5 and sin(x) >= 0")
    assert res_unsat.status == "UNSAT"
    assert res_unsat.core_minimal is True
    assert set(res_unsat.core_ids) == {"c_lo", "c_hi"}

    # _check_invariants_consistent_locked tri-state on unknown/untranslatable
    rep_unk = check_invariants_consistent(["unknown_fn(state[0]) > 0"])
    assert rep_unk.status == "UNKNOWN" and rep_unk.satisfiable is True


def test_z3_thread_confinement_on_blueprint_smt() -> None:
    bp = blueprint_from_wire(
        _base_wire(
            symbols=[_sym("P", unit="MPa"), _sym("y")],
            intent_items=[
                _claim("c1", "P >= 18.0", "P >= 18.0 MPa", unit="MPa"),
                _claim("c2", "P <= 9.0", "P <= 9.0 MPa", unit="MPa"),
                _claim("c3", "sqrt(y) >= 2", "sqrt(y) >= 2"),
            ],
        ),
        mode="research",
    )
    with z3_release_thread_probe() as foreign:
        for _ in range(5):
            r = check_blueprint_feasibility_smt(bp, "P >= 18.0 MPa and P <= 9.0 MPa and sqrt(y) >= 2")
            assert r.status == "UNSAT"
        gc.collect()
    assert foreign == []


def test_blueprint_smt_core_minimization_leaves_no_cyclic_z3_garbage() -> None:
    """Z3 wrappers held by a reference cycle outlive the actor task whenever an
    automatic collection promotes the cycle mid-call, and then die on whichever
    thread collects next. With automatic GC off, the actor cannot sweep up after
    itself, so any such cycle reaches the collection on this thread."""
    bp = blueprint_from_wire(
        _base_wire(
            symbols=[_sym("x"), _sym("y")],
            intent_items=[
                _claim("c1", "x >= 18", "x >= 18"),
                _claim("c2", "x <= 9", "x <= 9"),
                _claim("c3", "sqrt(y) >= 2", "sqrt(y) >= 2"),
            ],
        ),
        mode="research",
    )
    run_on_z3_thread(gc.collect)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        with z3_release_thread_probe() as foreign:
            res = check_blueprint_feasibility_smt(bp, "x >= 18 and x <= 9 and sqrt(y) >= 2")
            gc.collect()
    finally:
        if was_enabled:
            gc.enable()
    assert res.status == "UNSAT"
    assert set(res.core_ids) == {"c1", "c2"}  # a two-member core runs the minimizer
    assert res.core_minimal is True
    assert foreign == []


@pytest.mark.asyncio
async def test_nl_plan_decision_table_blocks_false_refusal_and_keeps_unknown() -> None:
    # 1. Exact SAT + LLM REFUSED_IMPOSSIBLE + full equations -> block refusal & compile
    prompt_sat = "Simulate d(x)/d(t) = -k * x with x = 2, k = 1, and verify x >= 0."
    wire_false_refusal = _base_wire(
        feasibility_verdict="REFUSED_IMPOSSIBLE",
        question_kind="POLAR",
        symbols=[
            _sym("t", role="independent", unit="s", value_expr="0"),
            _sym("x", role="state", unit="1", value_expr="2"),
            _sym("k", role="parameter", unit="1/s", value_expr="1"),
        ],
        equations=[{
            "id": "eq_x",
            "form": "ode",
            "lhs": "d(x)/dt",
            "rhs": "-k * x",
            "solve_for": "",
            "regime_condition": "",
            "provenance": "user_explicit",
        }],
        intent_items=[
            _claim("c_hyp", "x >= 0", "verify x >= 0", role="HYPOTHESIS_CLAIM"),
        ],
    )
    wire_false_refusal["symbols"][1]["value_expr"] = "2"

    def _caller_false_ref(stage: str, _msgs: list[dict[str, str]], _schema: Any) -> StructuredResult:
        if stage == "nl_stage1":
            return StructuredResult(ok=True, raw_text="Derivation", tier_used="FREE_MARKDOWN")
        return StructuredResult(ok=True, parsed=wire_false_refusal, tier_used="A_STRICT_JSON")

    out_blocked = await plan_with_nl_frontend(prompt_sat, nl_caller=_caller_false_ref)
    assert out_blocked["blueprint"] is not None
    feas_b: FeasibilityAssessment = out_blocked["feasibility"]
    assert feas_b.verdict == FeasibilityVerdict.OPTIMAL_DIRECT
    assert feas_b.smt_status == "SAT_EXACT"
    assert any(a.startswith("LLM_IMPOSSIBILITY_NOT_REPRODUCED:") for a in feas_b.advisories)

    # 2. Exact SAT + LLM REFUSED_IMPOSSIBLE + no equations -> INCONCLUSIVE_UNVERIFIED (FormalizationError), not refusal
    wire_no_eq = _base_wire(
        feasibility_verdict="REFUSED_IMPOSSIBLE",
        symbols=[_sym("x")],
        intent_items=[_claim("cx", "x >= 1", "x >= 1")],
        problem_summary="Wrongly claimed impossible.",
    )

    stage2_calls = 0

    def _caller_no_eq(stage: str, _msgs: list[dict[str, str]], _schema: Any) -> StructuredResult:
        nonlocal stage2_calls
        if stage == "nl_stage1":
            return StructuredResult(ok=True, raw_text="", tier_used="FREE_MARKDOWN")
        stage2_calls += 1
        if stage2_calls == 1:
            return StructuredResult(ok=True, parsed=wire_no_eq, tier_used="A_STRICT_JSON")
        return StructuredResult(ok=False, error="uncompilable after blocked refusal", tier_used="A_STRICT_JSON")

    from invar_agent.research.plan_errors import FormalizationError

    with pytest.raises(FormalizationError) as exc_info:
        await plan_with_nl_frontend("Evaluate system where x >= 1 and solve dynamics.", nl_caller=_caller_no_eq)
    assert "LLM_IMPOSSIBILITY_NOT_REPRODUCED" in str(exc_info.value)

    # 3. Opaque term + SAT + LLM REFUSED_IMPOSSIBLE -> keep REFUSED_IMPOSSIBLE with smt_status='SMT_UNKNOWN'
    wire_inexact = _base_wire(
        feasibility_verdict="REFUSED_IMPOSSIBLE",
        symbols=[_sym("x")],
        intent_items=[_claim("cx", "sin(x) >= 0", "sin(x) >= 0")],
        problem_summary="Cannot verify transcendental constraint.",
    )

    def _caller_inexact(stage: str, _msgs: list[dict[str, str]], _schema: Any) -> StructuredResult:
        if stage == "nl_stage1":
            return StructuredResult(ok=True, raw_text="", tier_used="FREE_MARKDOWN")
        return StructuredResult(ok=True, parsed=wire_inexact, tier_used="A_STRICT_JSON")

    out_unk = await plan_with_nl_frontend("Check sin(x) >= 0.", nl_caller=_caller_inexact)
    assert out_unk["blueprint"] is None
    assert out_unk["feasibility"].verdict == FeasibilityVerdict.REFUSED_IMPOSSIBLE
    assert out_unk["feasibility"].assessed_by == "llm"
    assert out_unk["feasibility"].smt_status == "SMT_UNKNOWN"


def test_smt_core_payload_survives_plan_run_sse_and_vault(tmp_path: Path, monkeypatch) -> None:
    import invar_agent.server as srv

    wire_lr2b = _base_wire(
        feasibility_verdict="REFUSED_IMPOSSIBLE",
        symbols=[_sym("P", unit="MPa")],
        intent_items=[
            _claim("c_lo", "P >= 18.0", "P >= 18.0 MPa", unit="MPa"),
            _claim("c_hi", "P <= 9.0", "P <= 9.0 MPa", unit="MPa"),
        ],
        problem_summary="Contradictory pressure bounds",
    )

    def _scripted_caller(stage: str, _msgs: list[dict[str, str]], _schema: Any) -> StructuredResult:
        if stage == "nl_stage1":
            return StructuredResult(ok=True, raw_text="Pressure analysis", tier_used="FREE_MARKDOWN")
        return StructuredResult(ok=True, parsed=wire_lr2b, tier_used="A_STRICT_JSON")

    monkeypatch.setattr("invar_agent.nl.build_nl_llm_callable", lambda _st: _scripted_caller)
    monkeypatch.setattr(srv, "_STATE", None)
    app = srv.create_app(workspace_root=tmp_path)
    srv_state = srv.get_state(tmp_path)
    srv_state.api_key = "sk-test-1234567890"
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-1234567890")
    client = TestClient(app)

    # /plan
    r_plan = client.post("/api/v1/research/plan", json={"question": "P >= 18.0 MPa and P <= 9.0 MPa"})
    assert r_plan.status_code == 200
    d_plan = r_plan.json()
    assert d_plan["status"] == "refused"
    assert d_plan["smt_status"] == "UNSAT"
    assert d_plan["smt_unsat_core"] == ["P >= 18.0 MPa", "P <= 9.0 MPa"]
    assert len(d_plan["smt_unsat_core_items"]) == 2
    assert d_plan["feasibility"]["assessed_by"] == "deterministic_smt"

    # /run (sync) + SSE terminal payload + /vault/{run_id}
    r_run = client.post("/api/v1/research/run", json={"question": "P >= 18.0 MPa and P <= 9.0 MPa"})
    assert r_run.status_code == 200
    d_run = r_run.json()
    run_uid = d_run["run_uid"]
    assert d_run["smt_status"] == "UNSAT"
    assert len(d_run["smt_unsat_core_items"]) == 2

    term = srv_state.research_broadcaster.terminal_payload(run_uid)
    assert term is not None
    assert term["smt_status"] == "UNSAT"
    assert term["smt_unsat_core"] == ["P >= 18.0 MPa", "P <= 9.0 MPa"]
    assert len(term["smt_unsat_core_items"]) == 2

    with client.stream("GET", f"/api/v1/research/stream?run_uid={run_uid}") as resp:
        assert resp.status_code == 200
        lines = [ln for ln in resp.iter_lines() if ln.startswith("data: ")]
    sse_events = [json.loads(ln[6:]) for ln in lines]
    assert any(ev["event"] == "terminal_verdict" and ev.get("smt_status") == "UNSAT" for ev in sse_events)

    r_vault = client.get(f"/api/v1/research/vault/{run_uid}")
    assert r_vault.status_code == 200
    v_meta = r_vault.json()["metadata"]
    assert v_meta["diagnostics"]["feasibility"]["smt_status"] == "UNSAT"
    assert len(v_meta["diagnostics"]["feasibility"]["smt_unsat_core_items"]) == 2
