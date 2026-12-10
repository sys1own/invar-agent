"""Research Mode adapter for `invar_agent/nl/` (single-path v2)."""
from __future__ import annotations

import asyncio
import inspect
from typing import Any, Callable, Optional

from invar_agent.ir.diagnostics import LoweringError
from invar_agent.nl.frontend import FrontendResult, NLCaller, project_blueprint_once, run_frontend
from invar_agent.research.equilibrium import analyze_equilibria
from invar_agent.research.plan_errors import FormalizationError
from invar_agent.research.sciir_blueprint import sciir_to_research_blueprint
from invar_agent.research.sealed_plan import finalize_sealed_blueprint
from invar_agent.research.shbt_federation import resolve_shbt_solvability
from invar_agent.research.smt import BlueprintSMTResult, check_blueprint_feasibility_smt
from invar_agent.schemas.research import FeasibilityAssessment, FeasibilityVerdict


def _make_feasibility(
    verdict_str: str, summary: str, clarification: tuple[str, ...] = (), *,
    assessed_by: str = "llm", smt_unsat_core: list[str] | None = None,
    smt_unsat_core_items: list[dict[str, Any]] | None = None,
    smt_status: str | None = None, advisories: list[str] | None = None,
) -> FeasibilityAssessment:
    try:
        v = FeasibilityVerdict(verdict_str)
    except ValueError:
        v = FeasibilityVerdict.OPTIMAL_DIRECT
    return FeasibilityAssessment(
        verdict=v, rationale=summary or verdict_str,
        violated_boundary=summary if verdict_str.startswith("REFUSED") else None,
        questions=list(clarification), assessed_by=assessed_by,  # type: ignore[arg-type]
        smt_unsat_core=smt_unsat_core, smt_unsat_core_items=list(smt_unsat_core_items or []),
        smt_status=smt_status, advisories=list(advisories or []),
    )


def _smt_refusal_outcome(
    smt_res: BlueprintSMTResult, rationale: str, clarification: tuple[str, ...],
    nl_report: dict[str, Any], *, advisories: list[str] | None = None,
) -> dict[str, Any]:
    core_labels = [it["source_quote"] for it in smt_res.core_items] or list(smt_res.core_ids)
    core_items = [dict(it) for it in smt_res.core_items]
    feas = _make_feasibility(
        "REFUSED_IMPOSSIBLE", rationale, clarification, assessed_by="deterministic_smt",
        smt_unsat_core=core_labels, smt_unsat_core_items=core_items,
        smt_status="UNSAT", advisories=advisories,
    )
    return {
        "feasibility": feas, "blueprint": None, "source": "llm_nl_v2",
        "nl_report": {**nl_report, "smt_status": "UNSAT", "smt_contradiction": core_labels,
                      "smt_unsat_core": core_labels, "smt_unsat_core_items": core_items},
    }


async def _plan_once(
    question: str,
    *,
    nl_caller: NLCaller,
    literature: str = "",
    extra_context: str = "",
    progress_cb: Optional[Callable[[str, dict[str, Any]], Any]] = None,
    assume_feasible: bool = False,
    parse_blueprint_fn: Optional[Callable[..., dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Full Research Mode planning via `invar_agent/nl/` (single-path v2).

    No silent fallback to legacy paths. Failure ends in refusal, clarification, or
    `FormalizationError` carrying diagnostics for `TotalBoundaryAdapter`.
    """
    from invar_agent.research.blueprint_parse import parse_planned_blueprint

    parse_fn = parse_blueprint_fn or parse_planned_blueprint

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

    # SHBT routing precedes projection so registry equations are available before any refusal or failure.
    shbt_res = resolve_shbt_solvability(question)
    if shbt_res.should_activate:
        extra_context = f"{extra_context.strip()}\n\n{shbt_res.evidence_markdown}".strip()

    fe: FrontendResult = await run_frontend(
        question, mode="research", llm_caller=nl_caller, evidence_bundle=extra_context,
        literature=literature, assume_feasible=assume_feasible, progress_cb=_sync_progress,
    )
    nl_report = fe.to_report_dict()
    blocked_advisories: list[str] = []
    smt_status_final: str | None = None

    # Pillar 3 (§4.2–4.4): verify REFUSED_IMPOSSIBLE with deterministic SMT BEFORE early return
    if fe.early_verdict == "REFUSED_IMPOSSIBLE" and not assume_feasible:
        cand_bp = fe.compile_result.blueprint if (fe.compile_result and fe.compile_result.blueprint) else None
        if cand_bp is None:
            cand_bp = await project_blueprint_once(question, mode="research", llm_caller=nl_caller, derivation=fe.stage1_markdown)
        orig_reason = fe.refusal_reason or (cand_bp.problem_summary if cand_bp else "") or "REFUSED_IMPOSSIBLE"
        if cand_bp is None:
            feas = _make_feasibility("REFUSED_IMPOSSIBLE", orig_reason, fe.clarification_questions, assessed_by="llm", smt_status="NOT_APPLICABLE")
            return {"feasibility": feas, "blueprint": None, "source": "llm_nl_v2", "nl_report": {**nl_report, "smt_status": "NOT_APPLICABLE"}}
        smt_res = await asyncio.to_thread(check_blueprint_feasibility_smt, cand_bp, question)
        if smt_res.status == "UNSAT":
            return _smt_refusal_outcome(smt_res, orig_reason, fe.clarification_questions, nl_report)
        if smt_res.status == "SAT" and smt_res.exact:
            blocked_advisories.append(f"LLM_IMPOSSIBILITY_NOT_REPRODUCED: {orig_reason}")
            smt_status_final = "SAT_EXACT"
            if cand_bp.equations or cand_bp.families:
                fe = await run_frontend(
                    question, mode="research", llm_caller=nl_caller, evidence_bundle=extra_context,
                    literature=literature, assume_feasible=True, initial_blueprint=cand_bp,
                    initial_derivation=fe.stage1_markdown, progress_cb=_sync_progress,
                )
            else:
                note = "Deterministic SMT proved constraints satisfiable; formalize full governing equations."
                fe = await run_frontend(
                    question, mode="research", llm_caller=nl_caller,
                    evidence_bundle=(f"{extra_context}\n\n{note}" if extra_context.strip() else note),
                    literature=literature, skip_stage1=True, assume_feasible=True,
                    initial_derivation=fe.stage1_markdown, progress_cb=_sync_progress,
                )
            nl_report = {**fe.to_report_dict(), "blocked_refusal": True, "smt_status": smt_status_final, "advisories": list(fe.advisories) + blocked_advisories}
            if fe.early_verdict is not None or not fe.ok or fe.compile_result is None or fe.compile_result.sealed_sciir is None or fe.compile_result.blueprint is None:
                raise FormalizationError([{
                    "attempt": fe.compile_repair_count + 1, "ok": False, "error_type": "NLBlockedRefusalUncompilableError",
                    "code": "LLM_IMPOSSIBILITY_NOT_REPRODUCED",
                    "error": f"LLM_IMPOSSIBILITY_NOT_REPRODUCED: refusal blocked by exact SMT but no compilable blueprint was produced ({orig_reason})",
                    "diagnostics": [d.model_dump(mode="json") for d in fe.diagnostics],
                    "advisories": blocked_advisories, "nl_report": nl_report,
                }])
        else:
            s_code = "NOT_APPLICABLE" if smt_res.status == "NOT_APPLICABLE" else "SMT_UNKNOWN"
            feas = _make_feasibility("REFUSED_IMPOSSIBLE", orig_reason, fe.clarification_questions, assessed_by="llm", smt_status=s_code)
            return {"feasibility": feas, "blueprint": None, "source": "llm_nl_v2", "nl_report": {**nl_report, "smt_status": s_code}}

    # Early refusal or clarification from Stage 1 / Stage 2 / Repair
    if fe.early_verdict is not None:
        feas = _make_feasibility(fe.early_verdict, fe.refusal_reason or (fe.compile_result.blueprint.problem_summary if fe.compile_result and fe.compile_result.blueprint else fe.early_verdict), fe.clarification_questions)
        return {"feasibility": feas, "blueprint": None, "source": "llm_nl_v2", "nl_report": nl_report}

    if not fe.ok or fe.compile_result is None or fe.compile_result.sealed_sciir is None or fe.compile_result.blueprint is None:
        raise FormalizationError([{
            "attempt": fe.compile_repair_count + 1, "ok": False, "error_type": "NLFrontendUnresolvedError",
            "code": fe.reason_code.value, "error": f"{fe.reason_code.value}: NL compiler could not lower request cleanly"
            + "".join(f"; {d.error_code}({d.offending_id}): {d.math_explanation[:140]}" for d in fe.diagnostics[:3]),
            "diagnostics": [d.model_dump(mode="json") for d in fe.diagnostics], "nl_report": nl_report,
        }])

    cres, bp, sealed = fe.compile_result, fe.compile_result.blueprint, fe.compile_result.sealed_sciir

    # SMT contradiction check on compiled blueprint (Section 4: UNSAT overrides model verdict)
    if not assume_feasible:
        smt_res = await asyncio.to_thread(check_blueprint_feasibility_smt, bp, question)
        smt_status_final = smt_status_final or smt_res.status
        if smt_res.status == "UNSAT":
            core_labels = [it["source_quote"] for it in smt_res.core_items] or list(smt_res.core_ids)
            return _smt_refusal_outcome(smt_res, f"Contradictory constraints detected by SMT: {', '.join(core_labels)}", (), nl_report, advisories=blocked_advisories)

    feas = _make_feasibility(bp.feasibility_verdict, bp.problem_summary, smt_status=smt_status_final, advisories=blocked_advisories)

    try:
        sciir_bp_dict = await asyncio.to_thread(
            sciir_to_research_blueprint, sealed, user_prompt=question, title=bp.problem_summary[:120],
            question_kind=bp.question_kind, horizon_override=cres.horizon_override, min_steps=cres.min_steps,
        )
    except LoweringError as exc:
        codes = [d.code for d in exc.diagnostics]
        raise FormalizationError([{
            "attempt": fe.compile_repair_count + 1, "ok": False, "error_type": "NLBlueprintLoweringError",
            "code": codes[0] if codes else "NL_FRONTEND_UNRESOLVED", "error": str(exc)[:600],
            "diagnostics": [d.model_dump(mode="json") for d in exc.diagnostics], "nl_report": nl_report,
        }]) from exc
    if shbt_res.should_activate:
        sciir_bp_dict["shbt_federation_enabled"] = True
        sciir_bp_dict["shbt_evidence_markdown"] = shbt_res.evidence_markdown

    analyses_res = await asyncio.to_thread(analyze_equilibria, sealed.ir, cres.analyses)

    preflight_diagnostics: list[dict[str, Any]] = []
    finalized = await finalize_sealed_blueprint(
        diagnostics_out=preflight_diagnostics, sealed=sealed, sciir_bp_dict=sciir_bp_dict, question=question, feasibility=feas,
        source="llm_nl_v2", parse_blueprint_fn=parse_fn,
        extra_result={
            "nl_report": nl_report, "intent_blueprint_jcs": cres.blueprint_jcs,
            "compile_repair_count": fe.compile_repair_count, "equilibrium_analytics": analyses_res,
            "sci_ir": sealed.ir.model_dump(mode="json"), "state_families": cres.state_families,
        },
    )
    if finalized is None:
        raise FormalizationError([{
            "attempt": fe.compile_repair_count + 1, "ok": False, "error_type": "NLPreflightFailedError",
            "code": "NL_FRONTEND_UNRESOLVED",
            "error": "NL_FRONTEND_UNRESOLVED: compiled SciIR failed blueprint preflight"
                     + "".join(f"; {d.get('code')}: {str(d.get('message', ''))[:160]}" for d in preflight_diagnostics[:3]),
            "diagnostics": [d.model_dump(mode="json") for d in fe.diagnostics] + preflight_diagnostics, "nl_report": nl_report,
        }])

    return finalized


MAX_FORMALIZATIONS = 3
# A failure the request itself causes does not improve on a fresh formalization.
_NOT_RESTARTABLE_CODES = frozenset({"RESOLUTION_UNRESOLVED", "TAUTOLOGICAL_TARGET"})
_RESTARTABLE_TYPES = frozenset({"NLFrontendUnresolvedError", "NLPreflightFailedError"})


def _restartable(attempts: Any) -> bool:
    for item in attempts:
        if item.get("error_type") not in _RESTARTABLE_TYPES:
            return False
        codes = {str(d.get("code") or d.get("error_code") or "") for d in item.get("diagnostics") or []}
        if codes & _NOT_RESTARTABLE_CODES or any(c in str(item.get("error", "")) for c in _NOT_RESTARTABLE_CODES):
            return False
    return bool(attempts)


_NL = chr(10)


def _restart_note(attempts: Any, number: int, total: int) -> str:
    reasons = "; ".join(str(item.get("error", ""))[:240] for item in list(attempts)[:2])
    return (f"Independent attempt {number} of {total}. The previous formalization of this request did not compile: {reasons}" + _NL
            + "Write a fresh formalization rather than patching the old one: declare every symbol the equations use, give every "
            "searched parameter its bracket from the request, state a question as a requested quantity, and use only supported syntax.")


async def plan_with_nl_frontend(
    question: str,
    *,
    nl_caller: NLCaller,
    literature: str = "",
    extra_context: str = "",
    progress_cb: Optional[Callable[[str, dict[str, Any]], Any]] = None,
    assume_feasible: bool = False,
    parse_blueprint_fn: Optional[Callable[..., dict[str, Any]]] = None,
    max_formalizations: int = MAX_FORMALIZATIONS,
) -> dict[str, Any]:
    """`_plan_once`, restarted from the original request when the front end could not compile a formalization.

    Every formalization passes the same sealed gates, so a restart adds chances and never relaxes a check. The first
    failure is not repaired again: a second draft is independent, informed only by what failed."""
    note = ""
    for number in range(1, max(1, max_formalizations) + 1):
        try:
            result = await _plan_once(
                question, nl_caller=nl_caller, literature=literature,
                extra_context=(extra_context + _NL + _NL + note).strip(),
                progress_cb=progress_cb, assume_feasible=assume_feasible, parse_blueprint_fn=parse_blueprint_fn)
        except FormalizationError as exc:
            attempts = exc.validation_attempts
            if number >= max_formalizations or not _restartable(attempts):
                if number == 1:
                    raise
                for item in attempts:
                    item["formalizations"] = number
                    item["error"] = f"{item['error']} (after {number} independent formalizations)"
                raise FormalizationError(attempts) from exc
            note = _restart_note(attempts, number + 1, max_formalizations)
            if progress_cb is not None:
                try:
                    res = progress_cb("nl_restart", {"stage": "PLAN", "formalization": number + 1, "of": max_formalizations})
                    if inspect.isawaitable(res):
                        await res
                except Exception:
                    pass
            continue
        report = result.get("nl_report") if isinstance(result, dict) else None
        if isinstance(report, dict):
            report["formalizations"] = number
        return result
    raise AssertionError("unreachable")
