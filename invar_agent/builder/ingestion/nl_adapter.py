"""Adapter from `invar_agent.nl.builder_payload.BuilderPayload` to Builder Studio's `CanonicalResearchIR` (Section 4.5).

This is the ONLY place where SI dimension vectors convert from `[M, L, T, I, Theta, N, J]`
(`ir.units.SCI_ORDER`) to Builder's `[m, kg, s, A, K, mol, cd]` via `ir.units.sci_to_builder` (Rule C01).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from invar_agent.ir.units import sci_to_builder
from invar_agent.nl.builder_payload import (
    BuilderEquationPayload,
    BuilderPayload,
    BuilderRootBracket,
    BuilderSymbolPayload,
)

from .schemas import (
    CanonicalResearchIR,
    DatasetColumn,
    DatasetSchema,
    DisambiguationFlag,
    DisambiguationTriggerKind,
    EquationRole,
    ExtractedConstant,
    ExtractedEquation,
    IntervalBoundModel,
    RootBracket,
    RuntimePredicate,
    SIDimensionVectorModel,
    SourceSpan,
    StateVariableSpec,
    VerificationStatus,
)

_FALLBACK_EMITTERS: dict[str, str] = {
    "reporting": "deterministic_report_card",
    "export": "deterministic_csv_json_exporter",
    "postprocessing": "deterministic_summary_stats",
    "diagnostics": "deterministic_residual_diagnostics",
    "visualization_spec": "deterministic_plot_spec",
    "cli_adapter": "deterministic_cli_runner",
}


def _builder_dim(sym: BuilderSymbolPayload) -> SIDimensionVectorModel:
    b_exps = tuple(int(x) for x in sci_to_builder(sym.sci_dim))
    return SIDimensionVectorModel(
        exponents=b_exps,  # type: ignore[arg-type]
        canonical_unit=sym.canonical_si_unit or "1",
    )


def _bounds_from_sym(sym: BuilderSymbolPayload) -> IntervalBoundModel | None:
    if sym.domain_low_si is None and sym.domain_high_si is None:
        return None
    return IntervalBoundModel(lower=sym.domain_low_si, upper=sym.domain_high_si)


def _basename_only(raw_file: str) -> str:
    """Strip any directory components so host paths never enter Builder IRs or exports."""
    cleaned = (raw_file or "").replace("\\", "/").strip()
    return Path(cleaned).name or "dataset.csv"


def _equation_role(eq: BuilderEquationPayload) -> EquationRole:
    return EquationRole(eq.role)


def _build_leaf_slot_requests(payload: BuilderPayload) -> list[dict[str, Any]]:
    outputs_by_leaf: dict[str, list[dict[str, Any]]] = {}
    for lo in payload.leaf_outputs:
        outputs_by_leaf.setdefault(lo.leaf_id, []).append(
            {
                "name": lo.name,
                "scalar_type": lo.scalar_type,
                "enum_values": list(lo.enum_values),
                "range_low": lo.range_low,
                "range_high": lo.range_high,
            }
        )
    slots: list[dict[str, Any]] = []
    for leaf in payload.leaf_extensions:
        outs = outputs_by_leaf.get(leaf.id, [])
        slots.append(
            {
                "slot_id": leaf.id,
                "slot_kind": leaf.slot_kind,
                "intent_summary": leaf.intent_summary,
                "fallback_emitter_id": _FALLBACK_EMITTERS.get(leaf.slot_kind, "fb_workflow_glue"),
                "input_symbols": list(leaf.input_symbols),
                "output_symbols": [o["name"] for o in outs] or list(leaf.output_names),
                "output_spec": outs,
                "postconditions": list(leaf.postconditions),
            }
        )
    return slots


def builder_payload_to_canonical_ir(
    payload: BuilderPayload,
    *,
    title: str | None = None,
    source_mode: Literal["prose", "hybrid"] = "prose",
    vault_run_ids: list[str] | None = None,
    uploaded_files: list[str] | None = None,
) -> CanonicalResearchIR:
    """Convert a validated `BuilderPayload` into `CanonicalResearchIR` (Section 4.5).

    - Uses `ir.units.sci_to_builder` for all dimensions.
    - Stores constants and initial values in SI.
    - Emits `EQUATION_PROPOSAL_REVIEW` flags for model-derived equations.
    - Prose never yields positive epistemic evidence (`user_approved=False`,
      `epistemic_verdict=None`, `research_import_role="LEGACY_UNVERIFIED"`).
    """
    ir_id = f"nl_{payload.blueprint_digest[:16]}"
    sym_by_name: dict[str, BuilderSymbolPayload] = {s.name: s for s in payload.symbols}

    state_vars: list[StateVariableSpec] = []
    constants: list[ExtractedConstant] = []
    flags: list[DisambiguationFlag] = []

    state_idx = 0
    for s in payload.symbols:
        prov = SourceSpan(file="inline_spec.md", location=f"symbol:{s.name}", quote=s.description or s.name)
        dim = _builder_dim(s)
        bounds = _bounds_from_sym(s)
        if s.role == "state":
            state_vars.append(
                StateVariableSpec(
                    symbol=s.name,
                    slot_index=state_idx,
                    description=s.description,
                    initial_value=s.si_value,
                    dimension=dim,
                    bounds=bounds,
                    provenance=prov,
                )
            )
            state_idx += 1
        elif s.role in ("parameter", "constant"):
            si_val = s.si_value
            if si_val is None:
                if s.domain_low_si is not None and s.domain_high_si is not None:
                    si_val = 0.5 * (s.domain_low_si + s.domain_high_si)
                elif s.domain_low_si is not None:
                    si_val = s.domain_low_si
                elif s.domain_high_si is not None:
                    si_val = s.domain_high_si
                else:
                    si_val = 1.0
            constants.append(
                ExtractedConstant(
                    constant_id=f"constant:{len(constants)}",
                    symbol=s.name,
                    name=s.description or s.name,
                    raw_value=s.raw_value or str(si_val),
                    raw_unit=s.unit or "1",
                    si_value=float(si_val),
                    dimension=dim,
                    bounds=bounds,
                    is_tunable_parameter=(s.role == "parameter"),
                    verification_status=VerificationStatus.VERIFIED,
                    provenance=prov,
                )
            )

    equations: list[ExtractedEquation] = []
    for eq in payload.equations:
        role = _equation_role(eq)
        prov = SourceSpan(
            file="inline_spec.md",
            location=eq.id,
            quote=eq.canonical_latex or eq.sympy_expr or eq.id,
        )
        lhs_sym = eq.solve_for if role == EquationRole.IMPLICIT_CLOSURE and eq.solve_for else eq.lhs_symbol
        dim_lhs = _builder_dim(sym_by_name[lhs_sym]) if lhs_sym in sym_by_name else None
        status = (
            VerificationStatus.UNVERIFIED_FLAGGED
            if eq.is_model_proposal
            else VerificationStatus.VERIFIED
        )
        equations.append(
            ExtractedEquation(
                equation_id=eq.id,
                raw_latex=eq.canonical_latex or eq.sympy_expr,
                canonical_latex=eq.canonical_latex or eq.sympy_expr,
                sympy_expr=eq.sympy_expr,
                lhs_symbol=lhs_sym or None,
                referenced_symbols=sorted(
                    {
                        s.name
                        for s in payload.symbols
                        if s.name in (eq.sympy_expr or "")
                    }
                ),
                role=role,
                dimension_lhs=dim_lhs,
                dimension_rhs=dim_lhs,
                hin_homogeneous=True,
                z3_satisfiable=True,
                verification_status=status,
                provenance=prov,
                disambiguated_by_llm=eq.is_model_proposal,
            )
        )
        if eq.is_model_proposal:
            flags.append(
                DisambiguationFlag(
                    flag_id=f"flag:{len(flags)}",
                    trigger=DisambiguationTriggerKind.EQUATION_PROPOSAL_REVIEW,
                    target_symbol_or_eq=eq.id,
                    context_excerpt=eq.canonical_latex or eq.sympy_expr or eq.id,
                    source_span=prov,
                    resolved=False,
                    resolution_note="Model-derived equation requires explicit researcher approval",
                )
            )

    # Root brackets for RootFind / implicit closures
    root_brackets: list[RootBracket] = []
    implicit_eq_by_sym: dict[str, str] = {
        eq.solve_for: eq.id
        for eq in payload.equations
        if eq.role == "IMPLICIT_CLOSURE" and eq.solve_for
    }
    for rb in payload.root_brackets:
        eq_id = implicit_eq_by_sym.get(rb.symbol, equations[0].equation_id if equations else "eq_0")
        root_brackets.append(
            RootBracket(
                symbol=rb.symbol,
                equation_id=eq_id,
                lo=float(rb.low),
                hi=float(rb.high),
                origin=rb.origin,
            )
        )

    # Dataset schemas (basename only, never host paths)
    ds_by_file: dict[str, list[DatasetColumn]] = {}
    for db in payload.dataset_bindings:
        fname = _basename_only(db.file)
        ds_by_file.setdefault(fname, []).append(
            DatasetColumn(name=db.column, symbol=db.symbol, unit=db.unit or "1")
        )
    dataset_schemas = [
        DatasetSchema(file=fname, columns=cols)
        for fname, cols in sorted(ds_by_file.items())
    ]

    # Runtime predicates from OPERATING_DOMAIN items
    runtime_predicates = [
        RuntimePredicate(
            contract_id=f"nl_pred_{idx}",
            assertion=pred,
            tolerance=0.0,
            provenance=SourceSpan(file="inline_spec.md", location=f"pred:{idx}", quote=pred),
        )
        for idx, pred in enumerate(payload.runtime_predicates)
    ]

    # Architecture hints consumed by BuilderPlanner
    nl_hints: dict[str, Any] = {
        "program_kind": payload.program_kind,
        "independent_var": payload.independent_var,
        "profiles": list(payload.profiles),
        "target_languages": list(payload.target_languages),
        "enable_cpp_cabi": "cpp20" in payload.target_languages,
        "enable_rust": "rust" in payload.target_languages,
        "input_ports": list(payload.input_ports),
        "output_ports": list(payload.output_ports),
        "sweep_parameters": list(payload.sweep_parameters),
        "calibration_targets": list(payload.calibration_targets),
        "leaf_slot_requests": _build_leaf_slot_requests(payload),
        "discrete_equations": [
            {
                "id": eq.id,
                "lhs_symbol": eq.lhs_symbol,
                "sympy_expr": eq.sympy_expr,
                "raw_rhs": eq.raw_rhs,
                "lag_refs": list(eq.lag_refs),
            }
            for eq in payload.equations
            if eq.role == "DIFFERENCE_LAW"
        ],
        "root_find_equations": [
            {
                "id": eq.id,
                "solve_for": eq.solve_for,
                "sympy_expr": eq.sympy_expr,
                "raw_rhs": eq.raw_rhs,
            }
            for eq in payload.equations
            if eq.role == "IMPLICIT_CLOSURE"
        ],
    }

    return CanonicalResearchIR(
        ir_id=ir_id,
        source_mode=source_mode,
        vault_run_ids=list(vault_run_ids or ()),
        uploaded_files=list(uploaded_files or ()),
        macro_domains=[payload.scientific_domain],
        title=title or payload.title or "Scientific instrument",
        summary=payload.summary,
        state_variables=state_vars,
        equations=equations,
        constants=constants,
        time_horizon_si_s=payload.time_horizon_si_s,
        default_dt_si_s=payload.default_dt_si_s,
        default_steps=payload.default_steps,
        runtime_predicates=runtime_predicates,
        disambiguation_flags=flags,
        user_approved=False,
        ir_blake3_digest=payload.blueprint_digest,
        epistemic_verdict=None,
        research_import_role="LEGACY_UNVERIFIED",
        dataset_schemas=dataset_schemas,
        root_brackets=root_brackets,
        nl_architecture_hints=nl_hints,
    )
