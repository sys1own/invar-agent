"""Stage 1 / Stage 2 / Line 3 Repair Orchestrator (`invar_agent/nl/frontend.py`, layer 3).

Callables are injected by the caller (`research/nl_plan.py` or `builder/ingestion/pipeline.py`).
Never imports `research`, `builder`, `healing`, `server`, or `runtime`.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib.resources
import inspect
import re
import unicodedata
from typing import Any, Awaitable, Callable, Literal

from pydantic import ValidationError

from invar_agent.ir.evidence import InconclusiveReasonCode
from invar_agent.ir.json_recovery import recover_json_sap
from invar_agent.llm.structured import StructuredResult
from invar_agent.nl import CompileResult, compile_blueprint
from invar_agent.nl.contracts import (
    BlueprintPatch,
    DiagnosticItem,
    IntentBlueprint,
    blueprint_from_wire,
    to_portable_wire_schema,
)
from invar_agent.nl.fidelity import compute_claim_lock
from invar_agent.nl.normalize import pre_normalize_raw_blueprint
from invar_agent.nl.repair import (
    MAX_REPAIRS,
    FingerprintBreaker,
    apply_blueprint_patch,
    build_diagnostic_slice,
)

NLCaller = Callable[
    [str, list[dict[str, str]], dict[str, Any] | None],
    StructuredResult | Awaitable[StructuredResult],
]
ProgressCallback = Callable[[str, dict[str, Any]], None]


def load_prompt_text(filename: str) -> str:
    """Load a verbatim Block A prompt file via `importlib.resources`."""
    return (
        importlib.resources.files("invar_agent.nl.prompts")
        .joinpath(filename)
        .read_text(encoding="utf-8")
    )


def sap_recover_for_structured(raw: str, schema: dict[str, Any] | None) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Adapter passed into `llm.structured.call_structured_llm` so `llm` never imports `ir`."""
    res = recover_json_sap(raw, schema=schema)
    return res.data, res.recovery_steps


def _build_block_b(
    *,
    prompt: str,
    evidence_bundle: str = "",
    derivation: str = "",
    diagnostic_slice_json: str = "",
) -> str:
    """Fixed-order Block B user message (Section 6.3). Omit empty sections."""
    sections: list[str] = [f"ORIGINAL USER PROMPT\n{unicodedata.normalize('NFC', prompt)}"]
    if evidence_bundle.strip():
        sections.append(f"EVIDENCE BUNDLE\n{evidence_bundle.strip()}")
    if derivation.strip():
        sections.append(f"DERIVATION\n{derivation.strip()}")
    if diagnostic_slice_json.strip():
        sections.append(f"DIAGNOSTIC SLICE\n{diagnostic_slice_json.strip()}")
    return "\n\n".join(sections)


async def _invoke(
    caller: NLCaller,
    stage: str,
    messages: list[dict[str, str]],
    schema: dict[str, Any] | None,
) -> StructuredResult:
    res = caller(stage, messages, schema)
    if inspect.isawaitable(res):
        res = await res
    return res


def _emit(cb: ProgressCallback | None, event: str, payload: dict[str, Any]) -> None:
    if cb is not None:
        try:
            cb(event, payload)
        except Exception:
            pass


@dataclass(frozen=True)
class FrontendResult:
    ok: bool
    mode: Literal["research", "builder"]
    compile_result: CompileResult | None = None
    compile_repair_count: int = 0
    reason_code: InconclusiveReasonCode = InconclusiveReasonCode.NONE
    early_verdict: str | None = None
    refusal_reason: str = ""
    clarification_questions: tuple[str, ...] = ()
    diagnostics: tuple[DiagnosticItem, ...] = ()
    advisories: tuple[str, ...] = ()
    claim_drift_log: tuple[dict[str, str], ...] = ()
    stage1_markdown: str = ""
    tier_used: str = ""
    recovery_steps: tuple[str, ...] = ()

    def to_report_dict(self) -> dict[str, Any]:
        cr = self.compile_result
        return {
            "ok": self.ok,
            "mode": self.mode,
            "compile_repair_count": self.compile_repair_count,
            "reason_code": self.reason_code.value,
            "early_verdict": self.early_verdict,
            "refusal_reason": self.refusal_reason,
            "clarification_questions": list(self.clarification_questions),
            "diagnostics": [d.model_dump(mode="json") for d in self.diagnostics],
            "advisories": list(self.advisories),
            "claim_drift_log": list(self.claim_drift_log),
            "claim_lock": cr.claim_lock if cr else "",
            "blueprint_digest": cr.blueprint_digest if cr else "",
            "tier_used": self.tier_used,
            "recovery_steps": list(self.recovery_steps),
        }


def _classify_unresolved_reason(diagnostics: tuple[DiagnosticItem, ...]) -> InconclusiveReasonCode:
    codes = {d.error_code for d in diagnostics}
    if "E_UNSUPPORTED_FUNCTIONAL" in codes:
        return InconclusiveReasonCode.NL_UNSUPPORTED_FUNCTIONAL
    if "E_UNSUPPORTED_ARCHETYPE" in codes:
        return InconclusiveReasonCode.NL_UNSUPPORTED_ARCHETYPE
    if "E_UNGROUNDED_CLAIM" in codes:
        return InconclusiveReasonCode.NL_UNGROUNDED_CLAIM
    if "E_TEMPORAL_SCOPE_UNBOUND" in codes:
        return InconclusiveReasonCode.CLAIM_TEMPORAL_SCOPE_UNBOUND
    if "E_SCHEMA" in codes:
        return InconclusiveReasonCode.NL_SCHEMA_UNRECOVERABLE
    return InconclusiveReasonCode.NL_FRONTEND_UNRESOLVED


_NEEDS_BRACKET = re.compile(r"requires parameter '([^']+)' with domain_low < domain_high")
_UNKNOWN_UNIT = re.compile(r"Unknown unit symbol '([^']+)'")


def _missing_item_questions(diagnostics: tuple[DiagnosticItem, ...]) -> tuple[str, ...]:
    """Questions for diagnostics that name a value the request never supplied; empty unless every diagnostic is such a one.

    A search without a range to search and a unit the registry does not know are gaps in the request or the registry,
    not mistakes the model can repair by rewriting, so the user is asked rather than shown a compiler error."""
    questions: list[str] = []
    for d in diagnostics:
        bracket = _NEEDS_BRACKET.search(d.math_explanation) if d.error_code == "E_UNDERDETERMINED_SYSTEM" else None
        unit = _UNKNOWN_UNIT.search(d.math_explanation) if d.error_code == "E_UNIT_UNKNOWN" else None
        if bracket:
            questions.append(f"Over what range of {bracket.group(1)} should the search run? Give a lower and an upper value.")
        elif unit:
            questions.append(f"The unit '{unit.group(1)}' is not one I know. Which quantity does it measure, and what is it in SI units?")
        else:
            return ()
    return tuple(dict.fromkeys(questions))[:3]


def _asks_for_user_data(blueprint: IntentBlueprint, questions: list[str]) -> bool:
    """True when a question names a quantity the user referred to but never gave a number for."""
    missing = {
        s.name for s in blueprint.symbols
        if s.provenance == "user_explicit" and not s.value_expr.strip()
        and not (s.domain_low.strip() and s.domain_high.strip()) and not s.discrete_values
    }
    return any(missing & set(re.findall(r"[A-Za-z][A-Za-z0-9_]*", q)) for q in questions)


async def project_blueprint_once(
    prompt: str,
    *,
    mode: Literal["research", "builder"],
    llm_caller: NLCaller,
    derivation: str = "",
    evidence_bundle: str = "",
) -> IntentBlueprint | None:
    """Single Stage-2 projection (e.g. to extract formal constraints after a Stage-1 refusal)."""
    prompt_nfc = unicodedata.normalize("NFC", prompt or "")
    wire_schema = (
        to_portable_wire_schema(IntentBlueprint, exclude=("builder_overlay",))
        if mode == "research"
        else to_portable_wire_schema(IntentBlueprint)
    )
    s2_sys = load_prompt_text("stage2_project.txt")
    s2_user = _build_block_b(
        prompt=prompt_nfc,
        evidence_bundle=evidence_bundle if mode == "builder" else "",
        derivation=derivation,
    )
    res = await _invoke(
        llm_caller,
        "nl_stage2",
        [{"role": "system", "content": s2_sys}, {"role": "user", "content": s2_user}],
        wire_schema,
    )
    if not res.ok or res.parsed is None:
        return None
    try:
        return blueprint_from_wire(pre_normalize_raw_blueprint(res.parsed), mode=mode)
    except (ValidationError, ValueError):
        return None


async def run_frontend(
    prompt: str,
    *,
    mode: Literal["research", "builder"],
    llm_caller: NLCaller,
    evidence_bundle: str = "",
    literature: str = "",
    locked_symbols: frozenset[str] = frozenset(),
    locked_equation_ids: frozenset[str] = frozenset(),
    skip_stage1: bool = False,
    assume_feasible: bool = False,
    initial_blueprint: IntentBlueprint | None = None,
    initial_derivation: str = "",
    progress_cb: ProgressCallback | None = None,
) -> FrontendResult:
    """Execute Stage 1 (free Markdown) -> Stage 2 (invar.intent.v1) -> deterministic compile -> Line 3 repair."""
    prompt_nfc = unicodedata.normalize("NFC", prompt or "")
    derivation = initial_derivation
    tier_used = ""
    recovery_steps: list[str] = []

    if initial_blueprint is not None:
        bp: IntentBlueprint | None = initial_blueprint
    else:
        # ---- Stage 1: Free-form scientific / architecture derivation ----
        if not skip_stage1:
            _emit(progress_cb, "nl_stage1_dispatch", {"mode": mode})
            s1_sys = load_prompt_text("stage1_research.txt" if mode == "research" else "stage1_builder.txt")
            s1_ev = "\n\n".join(p for p in (evidence_bundle.strip(), literature.strip()) if p)
            s1_user = _build_block_b(prompt=prompt_nfc, evidence_bundle=s1_ev)
            s1_res = await _invoke(
                llm_caller,
                "nl_stage1",
                [{"role": "system", "content": s1_sys}, {"role": "user", "content": s1_user}],
                None,
            )
            _emit(progress_cb, "nl_stage1_done", {"ok": s1_res.ok, "refused": s1_res.refused})
            if s1_res.refused:
                return FrontendResult(
                    ok=True,
                    mode=mode,
                    early_verdict="REFUSED_UNSUITABLE",
                    refusal_reason=s1_res.refusal_reason or "Provider refused request",
                    tier_used=s1_res.tier_used,
                )
            if s1_res.ok:
                derivation = s1_res.raw_text

        # ---- Stage 2: Constrained blueprint projection (+ at most 1 schema re-ask) ----
        wire_schema = (
            to_portable_wire_schema(IntentBlueprint, exclude=("builder_overlay",))
            if mode == "research"
            else to_portable_wire_schema(IntentBlueprint)
        )
        s2_sys = load_prompt_text("stage2_project.txt")
        # Never pass literature or SHBT into Stage 2 (Section 3.4); only original prompt, evidence bundle, and derivation
        s2_user = _build_block_b(
            prompt=prompt_nfc,
            evidence_bundle=evidence_bundle if mode == "builder" else "",
            derivation=derivation,
        )

        bp = None
        last_schema_err = ""
        for stage_name in ("nl_stage2", "nl_stage2_reask"):
            _emit(progress_cb, "nl_stage2_dispatch", {"stage": stage_name})
            msgs = [{"role": "system", "content": s2_sys}, {"role": "user", "content": s2_user}]
            if stage_name == "nl_stage2_reask" and last_schema_err:
                msgs.append({
                    "role": "user",
                    "content": f"Your previous JSON failed schema validation: {last_schema_err}\nOutput a single valid invar.intent.v1 json object.",
                })
            s2_res = await _invoke(llm_caller, stage_name, msgs, wire_schema)
            tier_used = s2_res.tier_used or tier_used
            recovery_steps.extend(s2_res.recovery_steps)
            _emit(progress_cb, "nl_stage2_done", {"stage": stage_name, "ok": s2_res.ok, "tier": s2_res.tier_used})

            if s2_res.refused:
                return FrontendResult(
                    ok=True,
                    mode=mode,
                    early_verdict="REFUSED_UNSUITABLE",
                    refusal_reason=s2_res.refusal_reason or "Provider refused request",
                    stage1_markdown=derivation,
                    tier_used=tier_used,
                    recovery_steps=tuple(recovery_steps),
                )
            if not s2_res.ok or s2_res.parsed is None:
                last_schema_err = s2_res.error or "No valid JSON object returned"
                continue
            try:
                bp = blueprint_from_wire(pre_normalize_raw_blueprint(s2_res.parsed), mode=mode)
                break
            except (ValidationError, ValueError) as exc:
                last_schema_err = str(exc)

        if bp is None:
            _emit(progress_cb, "nl_unresolved", {"reason": InconclusiveReasonCode.NL_SCHEMA_UNRECOVERABLE.value})
            return FrontendResult(
                ok=False,
                mode=mode,
                reason_code=InconclusiveReasonCode.NL_SCHEMA_UNRECOVERABLE,
                diagnostics=(
                    DiagnosticItem(
                        error_code="E_SCHEMA",
                        offending_collection="root",
                        offending_id="root",
                        math_explanation=f"Stage 2 schema validation failed after re-ask: {last_schema_err}",
                        valid_options=[],
                    ),
                ),
                stage1_markdown=derivation,
                tier_used=tier_used,
                recovery_steps=tuple(recovery_steps),
            )

    # Recover exact numeric bindings that Stage 1 already reviewed but Stage 2
    # occasionally drops during projection.  This is deterministic transcription,
    # not model invention: only exact symbol-row matches in the derivation are used.
    if derivation.strip():
        rows: dict[str, str] = {}
        for line in derivation.splitlines():
            if "|" not in line:
                continue
            parts = [p.strip().strip("`") for p in line.strip().strip("|").split("|")]
            if len(parts) >= 4 and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", parts[0] or ""):
                mnum = re.search(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?", parts[3])
                if mnum:
                    rows[parts[0].lower()] = mnum.group(0)
        if rows:
            eq_target_names = {
                re.sub(r"\s+", "", e.lhs).split("[", 1)[0]
                for e in bp.equations
                if e.form in {"algebraic_explicit", "monte_carlo_estimand"}
            }
            def _transcribable(sym):
                if sym.name.lower() not in rows or sym.value_expr.strip():
                    return False
                if sym.role in {"state", "parameter", "constant", "auxiliary"}:
                    return True
                return sym.role in {"input_signal", "output_metric"} and sym.name not in eq_target_names
            bp = bp.model_copy(update={"symbols": [
                s.model_copy(update={"value_expr": rows[s.name.lower()]}) if _transcribable(s) else s
                for s in bp.symbols
            ]})

    # ---- Deterministic compile + Line 3 bounded surgical repair (<= 2) ----
    # ---- Deterministic compile + Line 3 bounded surgical repair (<= 2) ----
    breaker = FingerprintBreaker(max_repairs=MAX_REPAIRS)
    patch_schema = to_portable_wire_schema(BlueprintPatch)
    repair_sys = load_prompt_text("micro_repair.txt")
    drift_log: list[dict[str, str]] = []
    compile_repair_count = 0
    last_patch_error = ""
    # Repairs rewrite the working blueprint; the model's own request for data must outlive them.
    own_questions = tuple(bp.clarification_needed[:3]) if bp.feasibility_verdict == "NEEDS_CLARIFICATION" else ()

    while True:
        cres = compile_blueprint(
            bp,
            mode=mode,
            user_prompt=prompt_nfc,
            locked_symbols=locked_symbols,
            assume_feasible=assume_feasible,
        )
        if cres.ok:
            if cres.early_verdict is not None:
                return FrontendResult(
                    ok=True,
                    mode=mode,
                    compile_result=cres,
                    compile_repair_count=compile_repair_count,
                    early_verdict=cres.early_verdict,
                    refusal_reason=bp.problem_summary if cres.early_verdict.startswith("REFUSED") else "",
                    clarification_questions=cres.clarification_questions,
                    advisories=cres.advisories,
                    claim_drift_log=tuple(drift_log),
                    stage1_markdown=derivation,
                    tier_used=tier_used,
                    recovery_steps=tuple(recovery_steps),
                )
            _emit(progress_cb, "nl_sealed", {"blueprint_digest": cres.blueprint_digest, "repairs": compile_repair_count})
            return FrontendResult(
                ok=True,
                mode=mode,
                compile_result=cres,
                compile_repair_count=compile_repair_count,
                advisories=cres.advisories,
                claim_drift_log=tuple(drift_log),
                stage1_markdown=derivation,
                tier_used=tier_used,
                recovery_steps=tuple(recovery_steps),
            )

        _emit(
            progress_cb,
            "nl_diagnostics",
            {"codes": [d.error_code for d in cres.diagnostics], "attempt": compile_repair_count},
        )
        active_bp = cres.blueprint or bp
        unsupported = [d for d in cres.diagnostics if d.error_code.startswith("E_UNSUPPORTED_")]
        # Unsupported forms get exactly one repair, and only when the compiler can name an alternative.
        if unsupported and (compile_repair_count or not all(d.valid_options for d in unsupported)):
            reason = _classify_unresolved_reason(cres.diagnostics)
            _emit(progress_cb, "nl_unresolved", {"reason": reason.value, "repairs": compile_repair_count})
            return FrontendResult(
                ok=False,
                mode=mode,
                compile_result=cres,
                compile_repair_count=compile_repair_count,
                reason_code=reason,
                diagnostics=cres.diagnostics,
                advisories=cres.advisories,
                claim_drift_log=tuple(drift_log),
                stage1_markdown=derivation,
                tier_used=tier_used,
                recovery_steps=tuple(recovery_steps),
            )
        slc = build_diagnostic_slice(
            active_bp,
            cres.diagnostics,
            attempt_number=compile_repair_count + 1,
            locked_equation_ids=locked_equation_ids,
        )
        if last_patch_error and compile_repair_count < MAX_REPAIRS:
            stop = False
        else:
            stop, _stop_reason = breaker.should_stop(slc.diagnostic_fingerprint)
        if stop or not slc.allowed_patch_targets:
            # Only the model's own explicit request becomes a question to the user; surviving
            # compiler diagnostics are reported as unresolved.
            if own_questions:
                return FrontendResult(
                    ok=True,
                    mode=mode,
                    compile_result=cres,
                    compile_repair_count=compile_repair_count,
                    early_verdict="NEEDS_CLARIFICATION",
                    clarification_questions=own_questions,
                    diagnostics=cres.diagnostics,
                    advisories=cres.advisories,
                    claim_drift_log=tuple(drift_log),
                    stage1_markdown=derivation,
                    tier_used=tier_used,
                    recovery_steps=tuple(recovery_steps),
                )
            asks = _missing_item_questions(cres.diagnostics)
            if asks:
                return FrontendResult(
                    ok=True,
                    mode=mode,
                    compile_result=cres,
                    compile_repair_count=compile_repair_count,
                    early_verdict="NEEDS_CLARIFICATION",
                    clarification_questions=asks,
                    diagnostics=cres.diagnostics,
                    advisories=cres.advisories,
                    claim_drift_log=tuple(drift_log),
                    stage1_markdown=derivation,
                    tier_used=tier_used,
                    recovery_steps=tuple(recovery_steps),
                )
            reason = _classify_unresolved_reason(cres.diagnostics)
            _emit(progress_cb, "nl_unresolved", {"reason": reason.value, "repairs": compile_repair_count})
            return FrontendResult(
                ok=False,
                mode=mode,
                compile_result=cres,
                compile_repair_count=compile_repair_count,
                reason_code=reason,
                diagnostics=cres.diagnostics,
                advisories=cres.advisories,
                claim_drift_log=tuple(drift_log),
                stage1_markdown=derivation,
                tier_used=tier_used,
                recovery_steps=tuple(recovery_steps),
            )

        breaker.record_attempt()
        compile_repair_count += 1
        repair_stage = "nl_repair_1" if compile_repair_count == 1 else "nl_repair_2"
        _emit(
            progress_cb,
            "nl_repair",
            {
                "attempt": compile_repair_count,
                "fingerprint": slc.diagnostic_fingerprint,
                "targets": slc.allowed_patch_targets,
            },
        )
        rep_user = _build_block_b(
            prompt=prompt_nfc,
            derivation=derivation,
            diagnostic_slice_json=slc.model_dump_json(),
        )
        if last_patch_error:
            rep_user += f"\n\nPrevious patch was rejected by the deterministic applier: {last_patch_error}\nFix your patch operations using ONLY allowed_patch_targets."
            last_patch_error = ""
        rep_res = await _invoke(
            llm_caller,
            repair_stage,
            [{"role": "system", "content": repair_sys}, {"role": "user", "content": rep_user}],
            patch_schema,
        )
        recovery_steps.extend(rep_res.recovery_steps)
        if not rep_res.ok or rep_res.parsed is None:
            last_patch_error = rep_res.error or "No valid JSON patch returned"
            _emit(progress_cb, "nl_repair_rejected", {"attempt": compile_repair_count, "error": last_patch_error})
            continue

        try:
            patch = BlueprintPatch.model_validate(rep_res.parsed)
        except ValidationError as exc:
            last_patch_error = f"BlueprintPatch schema error: {exc}"
            _emit(progress_cb, "nl_repair_rejected", {"attempt": compile_repair_count, "error": last_patch_error})
            continue

        if not patch.operations and _asks_for_user_data(active_bp, patch.residual_clarification):
            return FrontendResult(
                ok=True,
                mode=mode,
                compile_result=cres,
                compile_repair_count=compile_repair_count,
                early_verdict="NEEDS_CLARIFICATION",
                clarification_questions=tuple(patch.residual_clarification[:3]),
                diagnostics=cres.diagnostics,
                advisories=cres.advisories,
                claim_drift_log=tuple(drift_log),
                stage1_markdown=derivation,
                tier_used=tier_used,
                recovery_steps=tuple(recovery_steps),
            )

        drift_claims = frozenset(
            d.offending_id
            for d in cres.diagnostics
            if d.offending_collection == "intent_items"
            and d.error_code in ("E_PREDICATE_DRIFT", "E_UNGROUNDED_CLAIM", "E_TEMPORAL_SCOPE_UNBOUND")
        )
        lock_before = cres.claim_lock or compute_claim_lock(active_bp)
        applied = apply_blueprint_patch(
            active_bp,
            patch,
            allowed_targets=slc.allowed_patch_targets,
            mode=mode,
            claim_lock_before=lock_before,
            drift_allowed_claim_ids=drift_claims,
            locked_equation_ids=locked_equation_ids,
            user_prompt=prompt_nfc,
        )
        if applied.ok:
            bp = applied.blueprint
            drift_log.extend(applied.claim_drift_log)
            last_patch_error = ""
        else:
            last_patch_error = applied.error
            _emit(progress_cb, "nl_repair_rejected", {"attempt": compile_repair_count, "error": applied.error})
