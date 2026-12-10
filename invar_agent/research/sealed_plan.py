"""Shared post-seal gate sequence factored out of `research/planner.py` (Section 3.3, 5.6).

Used by `research/nl_plan.py` (single-path v2):
1. `claims.classify_obligations` (SymPy + Z3)
2. `claim_ledger.verify_claim_fidelity` (Z3 on inlined expression)
3. `blueprint_compiler.compile_and_preflight_blueprint` (Z3 + interval)
4. `_parse_planned_blueprint`
"""
from __future__ import annotations

import asyncio
from typing import Any, Callable, Optional

from invar_agent.ir.ihcg_bridge import SealedSciIR
from invar_agent.ir.schema import SlotRole
from invar_agent.research.blueprint_compiler import compile_and_preflight_blueprint
from invar_agent.research.claim_ledger import (
    boundary_target_span,
    extract_claim_ledger,
    verify_claim_fidelity,
)
from invar_agent.research.claims import classify_obligations
from invar_agent.research.plan_errors import FormalizationError


async def finalize_sealed_blueprint(
    *,
    sealed: SealedSciIR,
    sciir_bp_dict: dict[str, Any],
    question: str,
    feasibility: Any,
    source: str,
    parse_blueprint_fn: Callable[..., dict[str, Any]],
    extra_result: Optional[dict[str, Any]] = None,
    diagnostics_out: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any] | None:
    """Run obligation classification, claim fidelity, preflight, and blueprint parsing.

    Raises `FormalizationError` on `TAUTOLOGICAL_TARGET`, `CLAIM_UNCOVERED`, or
    `NONTRIVIALITY_UNDECIDED`. Returns `None` if preflight fails without raising
    (caller may fallback in legacy mode or raise in v2 mode).
    """
    ihcg_pack = sciir_bp_dict.get("ihcg_evidence") or {}
    ihcg_ev = ihcg_pack.get("evidence") or {}
    obligations = ihcg_ev.get("obligations") or []
    claim_box = ihcg_ev["claim_bounds"] if "claim_bounds" in ihcg_ev else (ihcg_pack.get("domain") or {})
    equations = ihcg_ev.get("equations") or {}
    env_assumptions = ihcg_ev.get("environmental_assumptions") or []

    # Step 1: `claims.classify_obligations` (Section 5.6)
    _classify_undecided: dict[str, Any] | None = None
    if obligations and not ihcg_ev.get("claimless"):
        alg_defs = {
            k: str(v.get("expression", ""))
            for k, v in equations.items()
            if isinstance(v, dict) and v.get("kind") != "ODE_RHS" and v.get("expression")
        }
        pools = [
            {
                "member_states": list(p.member_states),
                "stoichiometry": list(p.stoichiometry),
                "expected_total": float(p.expected_total),
            }
            for p in getattr(sealed.ir, "conservation_pools", ())
        ]
        cls_res = await asyncio.to_thread(
            classify_obligations,
            obligations,
            alg_defs,
            env_assumptions,
            claim_box,
            conservation_pools=pools,
        )
        if cls_res.get("abort_tautological"):
            raise FormalizationError([{
                "attempt": 1,
                "ok": False,
                "error_type": "TautologicalTargetError",
                "code": "TAUTOLOGICAL_TARGET",
                "error": "TAUTOLOGICAL_TARGET: hypothesis obligation is definitional or domain-entailed",
                "diagnostics": [{"code": "TAUTOLOGICAL_TARGET", "classifications": cls_res.get("classifications", {})}],
            }])
        if any(v == "UNDECIDED" for v in (cls_res.get("classifications") or {}).values()):
            _classify_undecided = cls_res.get("classifications", {})
        # Prune DEFINITIONAL / DOMAIN_ENTAILED auxiliaries if any
        pruned_ids = {str(ob.get("id")) for ob in (cls_res.get("pruned_auxiliary") or [])}
        if pruned_ids:
            ihcg_ev["obligations"] = [ob for ob in obligations if str(ob.get("id")) not in pruned_ids]

    # Step 2: `claim_ledger.verify_claim_fidelity`
    ledger = extract_claim_ledger(question)
    fidelity_diags = [] if ihcg_ev.get("claimless") else await asyncio.to_thread(
        verify_claim_fidelity,
        ledger,
        ihcg_ev.get("obligations") or [],
        env_assumptions,
        claim_box,
        equations=equations,
        locked_constants={
            symbol.name: ihcg_ev["control_values"][symbol.name]
            for symbol in sealed.ir.symbols
            if symbol.role == SlotRole.CONSTANT and symbol.name in (ihcg_ev.get("control_values") or {})
        },
    )
    if any(getattr(d, "code", "") == "TAUTOLOGICAL_TARGET" for d in fidelity_diags):
        raise FormalizationError([{
            "attempt": 1,
            "ok": False,
            "error_type": "TautologicalTargetError",
            "code": "TAUTOLOGICAL_TARGET",
            "error": "TAUTOLOGICAL_TARGET: TRIVIAL_DEDUCIBLE_WITHOUT_MODEL — claim is entailed without model dynamics",
            "diagnostics": [{"code": d.code, "message": d.message, "detail": d.detail} for d in fidelity_diags],
        }])
    if any(getattr(d, "code", "") == "CLAIM_UNCOVERED" for d in fidelity_diags):
        raise FormalizationError([{
            "attempt": 1,
            "ok": False,
            "error_type": "ClaimUncoveredError",
            "code": "CLAIM_UNCOVERED",
            "error": "CLAIM_UNCOVERED: prompt claim thresholds are missing from HYPOTHESIS_TARGET obligations",
            "diagnostics": [{"code": d.code, "message": d.message, "detail": d.detail} for d in fidelity_diags],
        }])
    if any(getattr(d, "code", "") == "NONTRIVIALITY_UNDECIDED" for d in fidelity_diags) or _classify_undecided is not None:
        raise FormalizationError([{
            "attempt": 1,
            "ok": False,
            "error_type": "NontrivialityUndecidedError",
            "code": "NONTRIVIALITY_UNDECIDED",
            "error": "NONTRIVIALITY_UNDECIDED: could not establish claim nontriviality",
            "diagnostics": (
                [{"code": d.code, "message": d.message, "detail": d.detail} for d in fidelity_diags]
                if fidelity_diags
                else [{"code": "NONTRIVIALITY_UNDECIDED", "classifications": _classify_undecided}]
            ),
        }])

    # Step 3: `compile_and_preflight_blueprint`
    preflight = await asyncio.to_thread(
        compile_and_preflight_blueprint,
        sciir_bp_dict,
        sciir_bp_dict["ihcg_evidence"],
        question=question,
        run_z3_preflight=True,
    )
    if any(d.code == "PREFLIGHT_TAUTOLOGICAL" for d in preflight.diagnostics):
        raise FormalizationError([{
            "attempt": 1,
            "ok": False,
            "error_type": "TautologicalTargetError",
            "code": "TAUTOLOGICAL_TARGET",
            "error": "TAUTOLOGICAL_TARGET: TRIVIAL_DEDUCIBLE_WITHOUT_MODEL — claim holds tautologically without model dynamics",
            "diagnostics": [d.to_dict() for d in preflight.diagnostics],
        }])

    if preflight.ok and not (
        boundary_target_span(question)
        and (ihcg_ev.get("claimless") or ihcg_ev.get("quantifier_mode") != "BOUNDARY")
    ):
        validated_bp = parse_blueprint_fn(
            {**preflight.compiled_blueprint, "ihcg_evidence": preflight.compiled_ihcg_pack},
            question,
            require_evidence=True,
        )
        out: dict[str, Any] = {
            "feasibility": feasibility,
            "blueprint": validated_bp,
            "source": source,
            "claim_fidelity_warnings": [str(d) for d in fidelity_diags],
            "preflight": preflight,
        }
        if extra_result:
            out.update(extra_result)
        return out

    if diagnostics_out is not None:
        diagnostics_out.extend(d.to_dict() for d in preflight.diagnostics)
    return None
