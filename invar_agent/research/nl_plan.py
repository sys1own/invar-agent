"""Research Mode adapter for `invar_agent/nl/` (`INVAR_NL_ENGINE=v2`, Section 3.4)."""
from __future__ import annotations

import asyncio
from fractions import Fraction
import inspect
import re
from typing import Any, Callable, Optional

from invar_agent.ir.lower_uast import sciir_to_research_blueprint
from invar_agent.nl.contracts import IntentBlueprint
from invar_agent.nl.frontend import FrontendResult, NLCaller, run_frontend
from invar_agent.research.claims import (
    ClaimRecord,
    ClaimRole,
    ClaimSet,
    Relation,
    SpanRef,
    detect_contradiction,
)
from invar_agent.research.fidelity import compute_equilibrium_analytics
from invar_agent.research.formalization import FormalizationError
from invar_agent.research.sealed_plan import finalize_sealed_blueprint
from invar_agent.research.shbt_federation import resolve_shbt_solvability
from invar_agent.schemas.research import FeasibilityAssessment, FeasibilityVerdict

_SIMPLE_CLAIM_RE = re.compile(
    r"^\s*([A-Za-z][A-Za-z0-9_]*)\s*(<=|>=|<|>|==)\s*([+\-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+\-]?\d+)?)\s*$"
)
_REL_MAP = {
    "<=": Relation.LE,
    "<": Relation.LT,
    ">=": Relation.GE,
    ">": Relation.GT,
    "==": Relation.EQ,
}
_ROLE_MAP = {
    "HYPOTHESIS_CLAIM": ClaimRole.HYPOTHESIS,
    "OPERATING_DOMAIN": ClaimRole.OPERATING_DOMAIN,
    "SIMULATION_CONFIG": ClaimRole.SIMULATION_SETTING,
    "DEFINITIONAL_IDENTITY": ClaimRole.OPERATING_DOMAIN,
    "REQUESTED_QUANTITY": ClaimRole.REQUESTED_QUANTITY,
    "BUILDER_SOFTWARE_REQUIREMENT": ClaimRole.REQUESTED_QUANTITY,
}


def _build_claim_set(blueprint: IntentBlueprint, prompt: str) -> ClaimSet:
    records: list[ClaimRecord] = []
    for idx, item in enumerate(blueprint.intent_items, start=1):
        role = _ROLE_MAP.get(item.role, ClaimRole.REQUESTED_QUANTITY)
        m = _SIMPLE_CLAIM_RE.match(item.predicate_expr)
        sym = m.group(1) if m else ""
        rel = _REL_MAP[m.group(2)] if m else Relation.NONE
        val = m.group(3) if m else None
        q = item.source_quote or item.predicate_expr
        pos = prompt.find(q) if q else -1
        start = max(0, pos)
        end = start + max(1, len(q))
        records.append(
            ClaimRecord(
                id=f"c{idx}",
                role=role,
                modality="REQUIREMENT" if item.role in ("OPERATING_DOMAIN", "ASSUMPTION") else "CLAIM",
                subject=sym or item.id,
                symbol=sym or None,
                relation=rel,
                value=val,
                unit=item.unit or None,
                span=SpanRef(start=start, end=end, quote=q[:200] or item.id),
            )
        )
    qk_str = (
        blueprint.question_kind
        if blueprint.question_kind in ("POLAR", "EXISTENTIAL", "UNIVERSAL", "COMPUTE", "DESIGN", "MIXED")
        else "MIXED"
    )
    return ClaimSet(
        question_kind=qk_str,  # type: ignore[arg-type]
        records=records,
    )


def _make_feasibility(verdict_str: str, summary: str, clarification: tuple[str, ...] = ()) -> FeasibilityAssessment:
    try:
        v = FeasibilityVerdict(verdict_str)
    except ValueError:
        v = FeasibilityVerdict.OPTIMAL_DIRECT
    return FeasibilityAssessment(
        verdict=v,
        rationale=summary or verdict_str,
        violated_boundary=summary if verdict_str.startswith("REFUSED") else None,
        questions=list(clarification),
        assessed_by="llm",
    )


def _compute_analyses_if_requested(blueprint: IntentBlueprint, analyses: tuple[dict[str, Any], ...]) -> dict[str, Any]:
    if not analyses:
        return {}
    rhs_by_state: dict[str, str] = {}
    for eq in blueprint.equations:
        if eq.form == "ode" and eq.lhs.startswith("d(") and ")/" in eq.lhs:
            st = eq.lhs[2 : eq.lhs.index(")")]
            rhs_by_state[st] = eq.rhs
    params: dict[str, float] = {}
    init_guess: dict[str, float] = {}
    for s in blueprint.symbols:
        if s.value_expr.strip():
            try:
                v = float(s.value_expr)
                if s.role == "state":
                    init_guess[s.name] = v
                elif s.role in ("parameter", "constant"):
                    params[s.name] = v
            except ValueError:
                pass
    results: dict[str, Any] = {}
    for an in analyses:
        states = list(an.get("states") or [])
        if states and all(st in rhs_by_state for st in states):
            try:
                sens_p = [an["parameter"]] if an.get("parameter") else []
                res = compute_equilibrium_analytics(
                    states,
                    rhs_by_state,
                    params,
                    {st: init_guess.get(st, 1.0) for st in states},
                    sensitivity_params=sens_p,
                )
                results[str(an.get("id") or "analysis")] = res
            except Exception as exc:
                results[str(an.get("id") or "analysis")] = {"error": str(exc)}
    return results


async def plan_with_nl_frontend(
    question: str,
    *,
    nl_caller: NLCaller,
    literature: str = "",
    extra_context: str = "",
    progress_cb: Optional[Callable[[str, dict[str, Any]], Any]] = None,
    assume_feasible: bool = False,
    parse_blueprint_fn: Optional[Callable[..., dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Full Research Mode planning via `invar_agent/nl/` (`INVAR_NL_ENGINE=v2`).

    No silent fallback to legacy paths. Failure ends in refusal, clarification, or
    `FormalizationError` carrying diagnostics for `TotalBoundaryAdapter`.
    """
    from invar_agent.research.planner import _parse_planned_blueprint

    parse_fn = parse_blueprint_fn or _parse_planned_blueprint

    def _sync_progress(event: str, payload: dict[str, Any]) -> None:
        if progress_cb is None:
            return
        try:
            res = progress_cb(event, {"stage": "PLAN", **payload})
            if inspect.isawaitable(res):
                try:
                    loop = asyncio.get_running_loop()
                    loop.create_task(res)
                except RuntimeError:
                    pass
        except Exception:
            pass

    fe: FrontendResult = await run_frontend(
        question,
        mode="research",
        llm_caller=nl_caller,
        evidence_bundle=extra_context,
        literature=literature,
        progress_cb=_sync_progress,
    )
    nl_report = fe.to_report_dict()

    # Early refusal or clarification from Stage 1 / Stage 2 / Repair
    if fe.early_verdict is not None:
        feas = _make_feasibility(
            fe.early_verdict,
            fe.refusal_reason or (fe.compile_result.blueprint.problem_summary if fe.compile_result and fe.compile_result.blueprint else fe.early_verdict),
            fe.clarification_questions,
        )
        return {
            "feasibility": feas,
            "blueprint": None,
            "source": "llm_nl_v2",
            "nl_report": nl_report,
        }

    if not fe.ok or fe.compile_result is None or fe.compile_result.sealed_sciir is None or fe.compile_result.blueprint is None:
        raise FormalizationError([{
            "attempt": fe.compile_repair_count + 1,
            "ok": False,
            "error_type": "NLFrontendUnresolvedError",
            "code": fe.reason_code.value,
            "error": f"{fe.reason_code.value}: NL compiler could not lower request cleanly",
            "diagnostics": [d.model_dump(mode="json") for d in fe.diagnostics],
            "nl_report": nl_report,
        }])

    cres = fe.compile_result
    bp = cres.blueprint
    sealed = cres.sealed_sciir

    # SMT contradiction check on ClaimSet (Section 3.4: UNSAT overrides model verdict)
    claim_set = _build_claim_set(bp, question)
    contradiction, _adv = await asyncio.to_thread(detect_contradiction, claim_set)
    if contradiction is not None and not assume_feasible:
        feas = _make_feasibility(
            "REFUSED_IMPOSSIBLE",
            f"Contradictory constraints detected by SMT: {contradiction}",
        )
        return {
            "feasibility": feas,
            "blueprint": None,
            "source": "llm_nl_v2",
            "nl_report": {**nl_report, "smt_contradiction": contradiction},
        }

    feas = _make_feasibility(bp.feasibility_verdict, bp.problem_summary)

    # Unchanged SHBT gate evaluated strictly AFTER compilation (Section 3.4, G8)
    shbt_res = resolve_shbt_solvability(question)
    sciir_bp_dict = await asyncio.to_thread(
        sciir_to_research_blueprint,
        sealed,
        user_prompt=question,
        title=bp.problem_summary[:120],
        question_kind=bp.question_kind,
        horizon_override=cres.horizon_override,
        min_steps=cres.min_steps,
    )
    if shbt_res.should_activate:
        sciir_bp_dict["shbt_federation_enabled"] = True
        sciir_bp_dict["shbt_evidence_markdown"] = shbt_res.evidence_markdown

    # Optional equilibrium/Jacobian/sensitivity analytics
    analyses_res = await asyncio.to_thread(_compute_analyses_if_requested, bp, cres.analyses)

    finalized = await finalize_sealed_blueprint(
        sealed=sealed,
        sciir_bp_dict=sciir_bp_dict,
        question=question,
        feasibility=feas,
        source="llm_nl_v2",
        parse_blueprint_fn=parse_fn,
        extra_result={
            "nl_report": nl_report,
            "intent_blueprint_jcs": cres.blueprint_jcs,
            "compile_repair_count": fe.compile_repair_count,
            "equilibrium_analytics": analyses_res,
            "sci_ir": sealed.ir.model_dump(mode="json"),
        },
    )
    if finalized is None:
        raise FormalizationError([{
            "attempt": fe.compile_repair_count + 1,
            "ok": False,
            "error_type": "NLPreflightFailedError",
            "code": "NL_FRONTEND_UNRESOLVED",
            "error": "NL_FRONTEND_UNRESOLVED: compiled SciIR failed blueprint preflight",
            "diagnostics": [d.model_dump(mode="json") for d in fe.diagnostics],
            "nl_report": nl_report,
        }])

    return finalized
