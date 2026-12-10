"""Unified Natural-Language Compiler (`invar_agent/nl/`, layer 3).

Pure deterministic compilation (`compile_blueprint`) makes zero LLM calls and
never raises uncaught exceptions.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, Literal

from pydantic import ValidationError

from invar_agent.ir.ihcg_bridge import SealedSciIR
from invar_agent.nl.builder_payload import BuilderPayload, lower_to_builder_payload
from invar_agent.nl.contracts import (
    DiagnosticItem,
    IntentBlueprint,
    blueprint_from_wire,
)
from invar_agent.nl.fidelity import FidelityResult, check_fidelity
from invar_agent.nl.lower_sciir import ResearchLoweringResult, lower_to_sciir
from invar_agent.nl.model_shape import declare_independent_variable, undeclared_independent_variable
from invar_agent.nl.normalize import NormalizationResult, normalize_blueprint
from invar_agent.nl.scenarios import expand_multivalued_parameters
from invar_agent.nl.structure import analyze_structure
from invar_agent.nl.unit_inference import infer_coefficient_units
from invar_agent.nl.time_reading import check_time_readings


@dataclass(frozen=True)
class CompileResult:
    ok: bool
    mode: Literal["research", "builder"]
    blueprint: IntentBlueprint | None = None
    diagnostics: tuple[DiagnosticItem, ...] = ()
    advisories: tuple[str, ...] = ()
    claim_lock: str = ""
    blueprint_jcs: str = ""
    blueprint_digest: str = ""
    # Research outputs
    sealed_sciir: SealedSciIR | None = None
    horizon_override: tuple[float, float] | None = None
    min_steps: int | None = None
    analyses: tuple[dict[str, Any], ...] = ()
    state_families: dict[str, dict[str, Any]] | None = None
    # Builder outputs
    builder_payload: BuilderPayload | None = None
    # Refusal / clarification passthrough
    early_verdict: str | None = None
    clarification_questions: tuple[str, ...] = ()


def compile_blueprint(
    payload_or_bp: dict[str, Any] | IntentBlueprint,
    *,
    mode: Literal["research", "builder"],
    user_prompt: str,
    locked_symbols: frozenset[str] = frozenset(),
    assume_feasible: bool = False,
    units_inferred: bool = False,
) -> CompileResult:
    """Run Line 1 -> Passes 1/3/4/5 -> Line 2 + Claim Lock -> Pass 2/6/7 deterministically.

    Never raises an uncaught exception; every failure returns `CompileResult(ok=False, diagnostics=...)`.
    """
    try:
        if isinstance(payload_or_bp, IntentBlueprint):
            bp = payload_or_bp
        else:
            bp = blueprint_from_wire(payload_or_bp, mode=mode)
    except (ValidationError, ValueError, TypeError) as exc:
        return CompileResult(
            ok=False,
            mode=mode,
            diagnostics=(
                DiagnosticItem(
                    error_code="E_SCHEMA",
                    offending_collection="root",
                    offending_id="root",
                    math_explanation=f"Schema validation error: {exc}",
                    valid_options=[],
                ),
            ),
        )

    if undeclared_independent_variable(bp):
        # Declare it with the first unit (fixed order) under which the model is dimensionally sound.
        attempts = []
        for unit in ("s", "1"):
            attempts.append(compile_blueprint(
                declare_independent_variable(bp, unit), mode=mode, user_prompt=user_prompt,
                locked_symbols=locked_symbols, assume_feasible=assume_feasible,
            ))
            if not any("DIMENSION" in d.error_code or "UNIT" in d.error_code for d in attempts[-1].diagnostics):
                return attempts[-1]
        return attempts[0]

    try:
        # Refusal always short-circuits immediately; NEEDS_CLARIFICATION short-circuits when
        # no formal model was produced (empty equations & families). If Stage 2 timidly set
        # NEEDS_CLARIFICATION alongside a complete model, attempt full compilation and record
        # any clarification_needed notes as non-blocking advisories (falling back to
        # NEEDS_CLARIFICATION in frontend.py if compilation fails).
        if bp.feasibility_verdict in ("REFUSED_IMPOSSIBLE", "REFUSED_UNSUITABLE"):
            if assume_feasible and bp.feasibility_verdict == "REFUSED_IMPOSSIBLE":
                bp = bp.model_copy(update={"feasibility_verdict": "OPTIMAL_DIRECT"})
            else:
                return CompileResult(
                    ok=True,
                    mode=mode,
                    blueprint=bp,
                    early_verdict=bp.feasibility_verdict,
                    clarification_questions=tuple(bp.clarification_needed[:3]),
                )
        # A model whose user-supplied inputs have no value (the data the user pointed at was never
        # provided) is genuinely incomplete: the clarification stands instead of being promoted.
        defined = {e.lhs.strip() for e in bp.equations}
        unbound_user_inputs = [
            s.name for s in bp.symbols
            if s.role in ("parameter", "constant", "input_signal") and s.provenance == "user_explicit" and s.name not in defined
            and not s.value_expr.strip() and not (s.domain_low.strip() and s.domain_high.strip())
            and not s.discrete_values
        ]
        invented = [s.name for s in bp.symbols if s.role in ("parameter", "constant") and s.provenance == "assumed_default"]
        # With no number in the request, a numeric answer could only be made of invented values.
        only_invented = not any(c.isdigit() for c in user_prompt or "") and (
            bp.question_kind == "COMPUTE"
            or bool(invented) and all(any(name in question for name in invented) for question in bp.clarification_needed))
        if bp.feasibility_verdict == "NEEDS_CLARIFICATION" and bp.clarification_needed and (unbound_user_inputs or only_invented):
            return CompileResult(
                ok=True,
                mode=mode,
                blueprint=bp,
                early_verdict="NEEDS_CLARIFICATION",
                clarification_questions=tuple(bp.clarification_needed[:3]),
            )
        # A computation whose every number would be invented, for a request that gives none, is a question to the user.
        # Values called standard count as given only when the request itself says to use standard ones.
        asks_standard = any(w in re.findall(r"[a-z]+", (user_prompt or "").lower())
                            for w in ("standard", "typical", "default", "usual", "textbook", "canonical", "nominal"))
        given = [s for s in bp.symbols if (s.provenance == "user_explicit" or asks_standard and s.provenance == "literature_standard")
                 and s.role != "independent" and (s.value_expr.strip() or s.domain_low.strip() or s.discrete_values)]
        if (mode == "research" and bp.feasibility_verdict != "NEEDS_CLARIFICATION" and (user_prompt or "").strip()
                and bp.question_kind == "COMPUTE" and invented and not given and not any(c.isdigit() for c in user_prompt)):
            described = ", ".join(f"{s.name} ({s.description.strip() or s.unit})" for s in bp.symbols if s.name in invented)
            return CompileResult(
                ok=True, mode=mode, blueprint=bp, early_verdict="NEEDS_CLARIFICATION",
                clarification_questions=tuple(bp.clarification_needed[:2]) + (f"Which values should be used for {described}?",),
            )
        if bp.feasibility_verdict == "NEEDS_CLARIFICATION" and not bp.equations and not bp.families:
            return CompileResult(
                ok=True,
                mode=mode,
                blueprint=bp,
                early_verdict="NEEDS_CLARIFICATION",
                clarification_questions=tuple(bp.clarification_needed[:3]),
            )

        # Deterministic scope gate: a model with no governing relation, measurable
        # trajectory functional, or numeric intent cannot be scientific evidence.
        # This is terminal and must not consume the semantic repair budget.
        import re as _re
        numeric_intent = bool(_re.search(r"\d|<=|>=|<|>|==", user_prompt or ""))
        if not bp.equations and not bp.families and not bp.functionals and not numeric_intent:
            return CompileResult(
                ok=True,
                mode=mode,
                blueprint=bp,
                early_verdict="NO_EQUATIONS_FOUND" if mode == "builder" else "REFUSED_UNSUITABLE",
            )

        promoted_advisories: list[str] = []
        if bp.feasibility_verdict == "NEEDS_CLARIFICATION" and (bp.equations or bp.families):
            promoted_advisories.extend(bp.clarification_needed)
            bp = bp.model_copy(update={"feasibility_verdict": "OPTIMAL_DIRECT"})

        # A parameter the user gave several values is several cases of one model: evaluate each, not the first.
        scenario_notes: tuple[str, ...] = ()
        if mode == "research":
            bp, scenario_notes = expand_multivalued_parameters(bp, user_prompt)

        # Line 1: Deterministic normalization
        norm = normalize_blueprint(bp, user_prompt=user_prompt)
        bp = norm.blueprint
        advisories = list(promoted_advisories) + list(scenario_notes) + list(norm.advisories)

        # Passes 1/3/4/5 and Line 2 are independent semantic audits.  Evaluate both
        # before returning so one repair slice shows the complete diagnostic set rather
        # than revealing one failure group per repair attempt.
        struct = analyze_structure(bp, mode=mode, locked_symbols=locked_symbols)
        fid = check_fidelity(bp, user_prompt=user_prompt, mode=mode)
        bp = fid.blueprint
        advisories.extend(fid.advisories)
        timing = check_time_readings(bp, norm.temporal_functional_bindings, user_prompt)
        if not struct.ok or not fid.ok or timing:
            combined: list[DiagnosticItem] = [*struct.diagnostics, *fid.diagnostics, *timing]
            return CompileResult(
                ok=False,
                mode=mode,
                blueprint=bp,
                diagnostics=tuple(combined),
                advisories=tuple(advisories),
                claim_lock=fid.claim_lock,
            )

        # Pass 2 + Pass 6–7: Lower & seal
        if mode == "research":
            lowered = lower_to_sciir(
                bp,
                struct,
                user_prompt=user_prompt,
                temporal_bindings=norm.temporal_functional_bindings,
                ledger_notes=norm.ledger_notes,
            )
            if not lowered.ok and not units_inferred and any(d.error_code == "E_DIMENSIONAL_MISMATCH" for d in lowered.diagnostics):
                # Coefficients the request wrote as bare numbers have the units its equations imply.
                inferred = infer_coefficient_units(bp, user_prompt)
                if inferred is not None:
                    retry = compile_blueprint(
                        inferred[0], mode=mode, user_prompt=user_prompt, locked_symbols=locked_symbols,
                        assume_feasible=assume_feasible, units_inferred=True,
                    )
                    if retry.ok:
                        return replace(retry, advisories=(*advisories, *inferred[1], *retry.advisories))
            if not lowered.ok:
                return CompileResult(
                    ok=False,
                    mode=mode,
                    blueprint=bp,
                    diagnostics=lowered.diagnostics,
                    advisories=tuple(advisories),
                    claim_lock=fid.claim_lock,
                    blueprint_jcs=lowered.blueprint_jcs,
                    blueprint_digest=lowered.blueprint_digest,
                )
            return CompileResult(
                ok=True,
                mode=mode,
                blueprint=bp,
                advisories=tuple(advisories),
                claim_lock=fid.claim_lock,
                blueprint_jcs=lowered.blueprint_jcs,
                blueprint_digest=lowered.blueprint_digest,
                sealed_sciir=lowered.sealed,
                horizon_override=lowered.horizon_override,
                min_steps=lowered.min_steps,
                analyses=lowered.analyses,
                state_families=lowered.state_families,
            )

        # Builder mode
        bpayload, bdiags = lower_to_builder_payload(bp, struct)
        if bdiags or bpayload is None:
            return CompileResult(
                ok=False,
                mode=mode,
                blueprint=bp,
                diagnostics=tuple(bdiags),
                advisories=tuple(advisories),
                claim_lock=fid.claim_lock,
            )
        return CompileResult(
            ok=True,
            mode=mode,
            blueprint=bp,
            advisories=tuple(advisories),
            claim_lock=fid.claim_lock,
            blueprint_jcs=bpayload.blueprint_jcs,
            blueprint_digest=bpayload.blueprint_digest,
            builder_payload=bpayload,
        )
    except Exception as exc:
        return CompileResult(
            ok=False,
            mode=mode,
            blueprint=bp,
            diagnostics=(
                DiagnosticItem(
                    error_code="E_CONTRACT_VIOLATION",
                    offending_collection="root",
                    offending_id="root",
                    math_explanation=f"Internal compiler diagnostic: {type(exc).__name__}: {exc}",
                    valid_options=[],
                ),
            ),
        )


from invar_agent.nl.frontend import (
    FrontendResult,
    NLCaller,
    load_prompt_text,
    run_frontend,
    sap_recover_for_structured,
)

def build_nl_llm_callable(state: Any):
    """Structured multi-tier LLM callable for `invar_agent/nl/` (single v2 path)."""
    import asyncio
    from invar_agent.config import load_nl_routing_overrides, load_provider_capabilities_overrides
    from invar_agent.llm.structured import call_structured_llm

    _local_providers = {"ollama", "vllm", "lmstudio", "local", "openai_compat"}
    api_key = getattr(state, "api_key", "") or ""
    provider = getattr(state, "provider", "") or ""
    if not api_key.strip() and provider.strip().lower() not in _local_providers:
        return None

    async def _call(stage: str, messages: list[dict[str, str]], schema: dict[str, Any] | None):
        schema_name = "invar_patch_v1" if "repair" in stage else "invar_intent_v1"
        return await asyncio.to_thread(
            call_structured_llm,
            stage=stage,
            messages=messages,
            schema=schema,
            schema_name=schema_name,
            provider=provider,
            api_key=api_key,
            tier_overrides=state.effective_tier_overrides(),
            capability_overrides=load_provider_capabilities_overrides(),
            routing_overrides=load_nl_routing_overrides(),
            recover_json_fn=sap_recover_for_structured,
        )

    return _call


__all__ = [
    "BuilderPayload",
    "CompileResult",
    "build_nl_llm_callable",
    "FidelityResult",
    "FrontendResult",
    "NLCaller",
    "NormalizationResult",
    "ResearchLoweringResult",
    "compile_blueprint",
    "load_prompt_text",
    "run_frontend",
    "sap_recover_for_structured",
]
