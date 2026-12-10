"""Pass 7 (Builder): Builder-neutral payload produced by `invar_agent/nl/` (layer 3).

`nl` never imports `builder` (DAG rule Section 3.2). `builder/ingestion/nl_adapter.py`
converts `BuilderPayload` into `CanonicalResearchIR` (`BuilderIR`) and converts SI
dimension vectors via `ir.units.sci_to_builder`.
"""
from __future__ import annotations

from fractions import Fraction
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from invar_agent.ir.expr_ast import render_expr
from invar_agent.ir.unit_algebra import UnitAlgebraError, parse_unit_checked
from invar_agent.nl.contracts import (
    DiagnosticItem,
    IntentBlueprint,
    IntentColumnBinding,
    IntentLeaf,
    IntentLeafOutput,
)
from invar_agent.nl.expressions import ast_to_sympy, eval_constant_expr, parse_and_validate_expr
from invar_agent.nl.lower_sciir import canonicalize_blueprint
from invar_agent.nl.structure import StructuralAnalysis


class _StrictPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BuilderSymbolPayload(_StrictPayload):
    name: str
    role: str
    unit: str
    sci_dim: tuple[int, int, int, int, int, int, int]
    canonical_si_unit: str
    raw_value: str
    si_value: float | None
    domain_low_si: float | None
    domain_high_si: float | None
    positivity: str
    provenance: str
    description: str


class BuilderEquationPayload(_StrictPayload):
    id: str
    form: str
    role: Literal["EVOLUTION_LAW", "ALGEBRAIC_CLOSURE", "IMPLICIT_CLOSURE", "DIFFERENCE_LAW"]
    lhs_symbol: str
    solve_for: str
    sympy_expr: str
    canonical_latex: str
    raw_rhs: str
    lag_refs: list[tuple[str, int]] = Field(default_factory=list)
    provenance: str
    is_model_proposal: bool


class BuilderRootBracket(_StrictPayload):
    symbol: str
    low: float
    high: float
    origin: Literal["SOURCE", "USER", "DEFAULT_LEDGERED"]


class BuilderPayload(_StrictPayload):
    blueprint_digest: str
    blueprint_jcs: str
    title: str
    summary: str
    scientific_domain: str
    program_kind: Literal["AlgebraicMap", "RootFind", "ODE", "DiscreteTimeSystem"]
    independent_var: str
    symbols: list[BuilderSymbolPayload]
    equations: list[BuilderEquationPayload]
    root_brackets: list[BuilderRootBracket]
    profiles: list[str]
    target_languages: list[str]
    input_ports: list[str]
    output_ports: list[str]
    sweep_parameters: list[str]
    calibration_targets: list[str]
    dataset_bindings: list[IntentColumnBinding]
    leaf_extensions: list[IntentLeaf]
    leaf_outputs: list[IntentLeafOutput]
    runtime_predicates: list[str]
    time_horizon_si_s: float | None = None
    default_dt_si_s: float | None = None
    default_steps: int | None = None
    assumptions_ledger: list[dict[str, str]] = Field(default_factory=list)


_FORM_TO_ROLE: dict[str, Literal["EVOLUTION_LAW", "ALGEBRAIC_CLOSURE", "IMPLICIT_CLOSURE", "DIFFERENCE_LAW"]] = {
    "ode": "EVOLUTION_LAW",
    "algebraic_explicit": "ALGEBRAIC_CLOSURE",
    "implicit_residual": "IMPLICIT_CLOSURE",
    "fixed_point_map": "IMPLICIT_CLOSURE",
    "discrete_recurrence": "DIFFERENCE_LAW",
}


def _to_si_float(expr_str: str, unit_parse: Any, sym_name: str) -> tuple[float | None, DiagnosticItem | None]:
    s = expr_str.strip()
    if not s:
        return None, None
    val, diags = parse_and_validate_expr(s, declared_symbols=frozenset(), collection="symbols", item_id=sym_name)
    if diags or val is None:
        return None, diags[0] if diags else None
    frac = eval_constant_expr(val.ast)
    if frac is None:
        return None, DiagnosticItem(
            error_code="E_PARSE_SYNTAX",
            offending_collection="symbols",
            offending_id=sym_name,
            math_explanation=f"Symbol {sym_name!r} numeric field {expr_str!r} must be constant.",
            valid_options=[],
        )
    si_val = float(unit_parse.to_si_rational(frac))
    if not math.isfinite(si_val):
        return None, DiagnosticItem(
            error_code="E_PARSE_SYNTAX",
            offending_collection="symbols",
            offending_id=sym_name,
            math_explanation=f"Non-finite SI value for {sym_name!r}.",
            valid_options=[],
        )
    return (0.0 if si_val == 0.0 else si_val), None


def lower_to_builder_payload(
    blueprint: IntentBlueprint,
    analysis: StructuralAnalysis,
) -> tuple[BuilderPayload | None, list[DiagnosticItem]]:
    """Lower a validated Builder `IntentBlueprint` into a builder-neutral `BuilderPayload`."""
    import sympy as sp

    diags: list[DiagnosticItem] = []
    try:
        bp_jcs, bp_digest = canonicalize_blueprint(blueprint)
    except ValueError as exc:
        return None, [
            DiagnosticItem(
                error_code="E_SCHEMA",
                offending_collection="root",
                offending_id="root",
                math_explanation=str(exc),
                valid_options=[],
            )
        ]

    # Parse symbol units & convert values/bounds to SI
    sym_payloads: list[BuilderSymbolPayload] = []
    sym_dim_map: dict[str, Any] = {}
    for s in blueprint.symbols:
        try:
            up = parse_unit_checked(s.unit or "1")
        except UnitAlgebraError as exc:
            diags.append(
                DiagnosticItem(
                    error_code=exc.code,  # type: ignore[arg-type]
                    offending_collection="symbols",
                    offending_id=s.name,
                    math_explanation=exc.message,
                    valid_options=[],
                )
            )
            continue
        sym_dim_map[s.name] = up
        if any(e.denominator != 1 for e in up.dim):
            diags.append(
                DiagnosticItem(
                    error_code="E_UNIT_INCOHERENT",
                    offending_collection="symbols",
                    offending_id=s.name,
                    math_explanation=f"HIN_FRACTIONAL_DIMENSION: Builder requires integer SI exponents for {s.name!r}.",
                    valid_options=[],
                )
            )
            continue
        si_val, vd = _to_si_float(s.value_expr, up, s.name)
        lo_si, ld = _to_si_float(s.domain_low, up, s.name)
        hi_si, hd = _to_si_float(s.domain_high, up, s.name)
        for d in (vd, ld, hd):
            if d is not None:
                diags.append(d)
        sym_payloads.append(
            BuilderSymbolPayload(
                name=s.name,
                role=s.role,
                unit=s.unit or "1",
                sci_dim=tuple(int(e) for e in up.dim),  # type: ignore[arg-type]
                canonical_si_unit=up.canonical_si_unit(),
                raw_value=s.value_expr,
                si_value=si_val,
                domain_low_si=lo_si,
                domain_high_si=hi_si,
                positivity=s.positivity,
                provenance=s.provenance,
                description=s.description,
            )
        )

    # Validate dataset binding units match symbol dimensions (Section 4.5)
    for db in blueprint.builder_overlay.dataset_bindings:
        try:
            col_up = parse_unit_checked(db.unit or "1")
        except UnitAlgebraError as exc:
            diags.append(
                DiagnosticItem(
                    error_code=exc.code,  # type: ignore[arg-type]
                    offending_collection="dataset_bindings",
                    offending_id=db.column,
                    math_explanation=exc.message,
                    valid_options=[],
                )
            )
            continue
        if db.symbol in sym_dim_map and col_up.dim != sym_dim_map[db.symbol].dim:
            diags.append(
                DiagnosticItem(
                    error_code="E_DIMENSIONAL_MISMATCH",
                    offending_collection="dataset_bindings",
                    offending_id=db.column,
                    math_explanation=f"Dataset column {db.column!r} unit {db.unit!r} does not match symbol {db.symbol!r} dimension.",
                    valid_options=[],
                )
            )

    if diags:
        return None, diags

    # Lower equations from validated AST
    eq_payloads: list[BuilderEquationPayload] = []
    root_brackets: list[BuilderRootBracket] = []
    sym_payload_map = {sp_i.name: sp_i for sp_i in sym_payloads}

    for eq in blueprint.equations:
        val = analysis.parsed_equations.get(eq.id)
        plhs = analysis.parsed_lhs.get(eq.id)
        if val is None or plhs is None:
            continue
        role = _FORM_TO_ROLE.get(eq.form, "ALGEBRAIC_CLOSURE")
        lhs_sym = eq.solve_for.strip() if eq.form == "implicit_residual" else plhs.target
        sp_expr = ast_to_sympy(val.ast)
        rhs_str = str(sp_expr)
        # The emitters re-read this text with the ASCII/LaTeX equation parser. sympy's LaTeX writes multi-letter names
        # and subscripts (`height^{3}`, `T_{c out}`, `\pi d_{sym}`) that no LaTeX reader recovers, so the equation is
        # kept in the plain form the parser reads exactly.
        rhs_latex = rhs_str
        if eq.form == "ode":
            iv = blueprint.independent_var or "t"
            canon_latex = f"\\frac{{d{lhs_sym}}}{{d{iv}}} = {rhs_latex}"
        elif eq.form == "implicit_residual":
            canon_latex = f"0 = {rhs_latex}"
        elif eq.form == "discrete_recurrence":
            canon_latex = f"{lhs_sym}[n] = {render_expr(val.ast, 'formal')}"
        else:
            canon_latex = f"{lhs_sym} = {rhs_latex}"

        eq_payloads.append(
            BuilderEquationPayload(
                id=eq.id,
                form=eq.form,
                role=role,
                lhs_symbol=lhs_sym,
                solve_for=eq.solve_for,
                sympy_expr=rhs_str,
                canonical_latex=canon_latex,
                raw_rhs=eq.rhs,
                lag_refs=sorted(val.lag_refs),
                provenance=eq.provenance,
                is_model_proposal=(eq.provenance != "user_explicit"),
            )
        )
        if eq.form in ("implicit_residual", "fixed_point_map") and lhs_sym in sym_payload_map:
            sp_s = sym_payload_map[lhs_sym]
            if sp_s.domain_low_si is not None and sp_s.domain_high_si is not None:
                origin = "USER" if sp_s.provenance == "user_explicit" else "DEFAULT_LEDGERED"
                root_brackets.append(BuilderRootBracket(symbol=lhs_sym, low=sp_s.domain_low_si, high=sp_s.domain_high_si, origin=origin))

    # Horizon / steps
    h_si: float | None = None
    if blueprint.horizon_high.strip():
        indep_up = sym_dim_map.get(blueprint.independent_var)
        if indep_up is not None:
            lo_f = Fraction(blueprint.horizon_low.strip() or "0")
            hi_f = Fraction(blueprint.horizon_high.strip())
            h_si = float(indep_up.to_si_rational(hi_f - lo_f))

    runtime_preds = [
        it.predicate_expr
        for it in blueprint.intent_items
        if it.role == "OPERATING_DOMAIN" and it.predicate_expr.strip()
    ]

    ov = blueprint.builder_overlay
    pk = analysis.builder_program_kind or "AlgebraicMap"
    payload = BuilderPayload(
        blueprint_digest=bp_digest,
        blueprint_jcs=bp_jcs,
        title=blueprint.problem_summary[:120] or "Scientific Instrument",
        summary=blueprint.problem_summary,
        scientific_domain=blueprint.scientific_domain,
        program_kind=pk,  # type: ignore[arg-type]
        independent_var=blueprint.independent_var,
        symbols=sym_payloads,
        equations=eq_payloads,
        root_brackets=root_brackets,
        profiles=list(ov.profiles),
        target_languages=list(ov.target_languages) or ["python"],
        input_ports=list(ov.input_ports),
        output_ports=list(ov.output_ports),
        sweep_parameters=list(ov.sweep_parameters),
        calibration_targets=list(ov.calibration_targets),
        dataset_bindings=list(ov.dataset_bindings),
        leaf_extensions=list(ov.leaf_extensions),
        leaf_outputs=list(ov.leaf_outputs),
        runtime_predicates=runtime_preds,
        time_horizon_si_s=h_si,
        default_dt_si_s=(h_si / 200.0) if h_si and h_si > 0 else None,
        default_steps=200 if h_si else None,
        assumptions_ledger=[a.model_dump(mode="json") for a in blueprint.assumptions_ledger],
    )
    return payload, []
