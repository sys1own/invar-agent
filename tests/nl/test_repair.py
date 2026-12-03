"""Line 3 surgical repair, allow-list, Claim Lock, and FingerprintBreaker tests (Section 7.4, 9.2)."""
from __future__ import annotations

import asyncio
import copy
import json

import pytest

from invar_agent.llm.structured import StructuredResult
from invar_agent.nl import compile_blueprint
from invar_agent.nl.contracts import BlueprintPatch, PatchOp, blueprint_from_wire
from invar_agent.nl.fidelity import compute_claim_lock
from invar_agent.nl.frontend import run_frontend
from invar_agent.nl.repair import (
    FingerprintBreaker,
    apply_blueprint_patch,
    build_diagnostic_slice,
)
from tests.fixtures.nl.golden_blueprints import REPAIR_PATCH, TRACE2, TRACE2_PROMPT, claim, doc, eq, sym


def test_worked_repair_walkthrough2_unit_fix_preserves_claim_lock() -> None:
    broken = copy.deepcopy(TRACE2)
    for s in broken["symbols"]:
        if s["name"] == "u":
            s["unit"] = "mM"  # should be mM/s

    r0 = compile_blueprint(broken, mode="research", user_prompt=TRACE2_PROMPT)
    assert not r0.ok
    assert any(d.error_code == "E_DIMENSIONAL_MISMATCH" for d in r0.diagnostics)
    assert r0.blueprint is not None

    lock_before = compute_claim_lock(r0.blueprint)
    slc = build_diagnostic_slice(r0.blueprint, r0.diagnostics, attempt_number=1)
    assert "symbols:u.unit" in slc.allowed_patch_targets
    assert len(slc.def_use_context_json) <= 1600

    patch = BlueprintPatch.model_validate(REPAIR_PATCH)
    applied = apply_blueprint_patch(
        r0.blueprint,
        patch,
        allowed_targets=slc.allowed_patch_targets,
        mode="research",
        claim_lock_before=lock_before,
    )
    assert applied.ok, applied.error
    assert compute_claim_lock(applied.blueprint) == lock_before

    r1 = compile_blueprint(applied.blueprint, mode="research", user_prompt=TRACE2_PROMPT)
    assert r1.ok, r1.diagnostics
    assert r1.claim_lock == lock_before
    assert r1.sealed_sciir is not None


def test_repair_rejects_disallowed_target_claim_mutation_and_locked_equation() -> None:
    bp = blueprint_from_wire(TRACE2, mode="research")
    lock = compute_claim_lock(bp)

    # Disallowed target
    bad_target = BlueprintPatch(
        patch_version="invar.patch.v1",
        operations=[PatchOp(op="replace", collection="symbols", target_id="A", field="unit", value_json='"mol/L"')],
        residual_clarification=[],
    )
    res1 = apply_blueprint_patch(bp, bad_target, allowed_targets=["symbols:u.unit"], mode="research", claim_lock_before=lock)
    assert not res1.ok and "PATCH_TARGET_FORBIDDEN" in res1.error

    # Claim lock violation (attempt to remove claim)
    rm_claim = BlueprintPatch(
        patch_version="invar.patch.v1",
        operations=[PatchOp(op="remove", collection="intent_items", target_id="claim_1", field="", value_json="")],
        residual_clarification=[],
    )
    res2 = apply_blueprint_patch(bp, rm_claim, allowed_targets=["intent_items:claim_1"], mode="research", claim_lock_before=lock)
    assert not res2.ok and "CLAIM_LOCK_VIOLATION" in res2.error

    # Vault/upload equation lock
    edit_eq = BlueprintPatch(
        patch_version="invar.patch.v1",
        operations=[PatchOp(op="replace", collection="equations", target_id="eq_v_syn", field="rhs", value_json='"0"')],
        residual_clarification=[],
    )
    res3 = apply_blueprint_patch(
        bp, edit_eq, allowed_targets=["equations:eq_v_syn.rhs"], mode="research",
        claim_lock_before=lock, locked_equation_ids=frozenset({"eq_v_syn"}),
    )
    assert not res3.ok and "LOCKED_EQUATION_FORBIDDEN" in res3.error

    # Invalid JSON in value_json
    bad_json = BlueprintPatch(
        patch_version="invar.patch.v1",
        operations=[PatchOp(op="replace", collection="symbols", target_id="u", field="unit", value_json="mM/s")],
        residual_clarification=[],
    )
    res4 = apply_blueprint_patch(bp, bad_json, allowed_targets=["symbols:u.unit"], mode="research", claim_lock_before=lock)
    assert not res4.ok and "INVALID_VALUE_JSON" in res4.error


def test_fingerprint_breaker_stops_on_repeat_and_cap() -> None:
    br = FingerprintBreaker(max_repairs=2)
    stop1, _ = br.should_stop("fp_a")
    assert not stop1
    br.record_attempt()
    stop_rep, reason_rep = br.should_stop("fp_a")
    assert stop_rep and reason_rep == "REPEATED_DIAGNOSTIC_FINGERPRINT"

    stop2, _ = br.should_stop("fp_b")
    assert not stop2
    br.record_attempt()
    stop3, reason3 = br.should_stop("fp_c")
    assert stop3 and reason3 == "MAX_REPAIRS_REACHED"


def test_user_explicit_equations_are_immutable_and_underdetermined_can_add_derived_equation() -> None:
    bp = blueprint_from_wire(TRACE2, mode="research")
    lock = compute_claim_lock(bp)
    user_eq = next(e for e in bp.equations if e.provenance == "user_explicit")
    patch = BlueprintPatch(
        patch_version="invar.patch.v1",
        operations=[PatchOp(op="replace", collection="equations", target_id=user_eq.id, field="rhs", value_json='"0"')],
        residual_clarification=[],
    )
    res = apply_blueprint_patch(
        bp,
        patch,
        allowed_targets=[f"equations:{user_eq.id}.rhs"],
        mode="research",
        claim_lock_before=lock,
    )
    assert not res.ok and "LOCKED_EQUATION_FORBIDDEN" in res.error

    # Non-state/non-parameter underdetermination gets a tightly-scoped equation-add target.
    from invar_agent.nl.contracts import DiagnosticItem

    sparse = bp.model_copy(update={"equations": ()})
    diag = DiagnosticItem(
        error_code="E_UNDERDETERMINED_SYSTEM",
        offending_collection="symbols",
        offending_id="u",
        math_explanation="undefined derived input",
        valid_options=[],
    )
    slc = build_diagnostic_slice(sparse, (diag,), attempt_number=1)
    assert "equations:+eq_u" in slc.allowed_patch_targets
    add_obj = {
        "id": "eq_u",
        "form": "algebraic_explicit",
        "lhs": "u",
        "rhs": "0.5",
        "solve_for": "",
        "regime_condition": "",
        "provenance": "user_explicit",
    }
    import json

    add_patch = BlueprintPatch(
        patch_version="invar.patch.v1",
        operations=[PatchOp(op="add", collection="equations", target_id="+eq_u", field="", value_json=json.dumps(add_obj))],
        residual_clarification=[],
    )
    added = apply_blueprint_patch(
        sparse,
        add_patch,
        allowed_targets=["equations:+eq_u"],
        mode="research",
        claim_lock_before=compute_claim_lock(sparse),
    )
    assert added.ok, added.error
    assert added.blueprint is not None
    assert added.blueprint.equations[-1].id == "eq_u"
    assert added.blueprint.equations[-1].provenance == "derived"


_DRAIN_PROMPT = "A level z starts at 6 and drains at some relative rate k for 9 s. Report the final level z."


def _drain_without_rate():
    return doc(
        "COMPUTE", "ENGINEERING_CTRL", "Draining level.",
        [sym("t", "independent", "s", "0"), sym("z", "state", "1", "6", "0", "12"), sym("k", "constant", "1/s", prov="derived")],
        [eq("eq_z", "ode", "d(z)/dt", "-k*z")],
        items=[claim("q1", "REQUESTED_QUANTITY", "z", "the final level z")], indep="t", lo="0", hi="9",
    )


def test_missing_number_repair_is_recorded_as_an_assumed_default() -> None:
    broken = compile_blueprint(_drain_without_rate(), mode="research", user_prompt=_DRAIN_PROMPT)
    assert not broken.ok and broken.blueprint is not None
    slc = build_diagnostic_slice(broken.blueprint, broken.diagnostics, attempt_number=1)
    assert "symbols:k.value_expr" in slc.allowed_patch_targets, broken.diagnostics
    patch = BlueprintPatch(
        patch_version="invar.patch.v1", residual_clarification=[],
        operations=[PatchOp(op="replace", collection="symbols", target_id="k", field="value_expr", value_json='"0.4"')],
    )
    applied = apply_blueprint_patch(
        broken.blueprint, patch, allowed_targets=slc.allowed_patch_targets, mode="research",
        claim_lock_before=broken.claim_lock,
    )
    assert applied.ok, applied.error
    rate = next(s for s in applied.blueprint.symbols if s.name == "k")
    assert rate.provenance == "assumed_default"
    assert [a.symbol_or_eq_ref for a in applied.blueprint.assumptions_ledger] == ["k"]
    repaired = compile_blueprint(applied.blueprint, mode="research", user_prompt=_DRAIN_PROMPT)
    assert repaired.ok, repaired.diagnostics


@pytest.mark.parametrize(("verdict", "expected"), [("OPTIMAL_DIRECT", ""), ("NEEDS_CLARIFICATION", "NEEDS_CLARIFICATION")])
def test_clarification_is_returned_only_when_the_model_asked_for_it(verdict: str, expected: str) -> None:
    document = _drain_without_rate()
    document["feasibility_verdict"] = verdict
    document["clarification_needed"] = ["Which drain model do you mean?"]

    async def caller(stage, messages, schema):
        if stage == "nl_stage1":
            return StructuredResult(ok=True, raw_text="derivation")
        if stage.startswith("nl_repair"):
            return StructuredResult(ok=False, error="no patch")
        return StructuredResult(ok=True, raw_text=json.dumps(document), parsed=copy.deepcopy(document))

    result = asyncio.run(run_frontend(_DRAIN_PROMPT, mode="research", llm_caller=caller))
    assert (result.early_verdict or "") == expected
    if not expected:
        assert result.reason_code.value == "NL_FRONTEND_UNRESOLVED"
