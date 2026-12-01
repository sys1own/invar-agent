"""Invar-Agent vNext Scientific IR (`invar.sciir.v2`) package.

Uses PEP 562 lazy attribute loading so importing leaf `ir` modules (e.g. `ir.units`,
`ir.schema`, `ir.provenance`) never pulls in `research`, `healing`, or `builder`.
"""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    # evidence
    "AbsorbingVerdictState": ("invar_agent.ir.evidence", "AbsorbingVerdictState"),
    "EvidenceRecord": ("invar_agent.ir.evidence", "EvidenceRecord"),
    "InconclusiveReasonCode": ("invar_agent.ir.evidence", "InconclusiveReasonCode"),
    "VerdictReceipt": ("invar_agent.ir.evidence", "VerdictReceipt"),
    # ihcg_bridge
    "DOMAIN_EVIDENCE_RECORD": ("invar_agent.ir.ihcg_bridge", "DOMAIN_EVIDENCE_RECORD"),
    "DOMAIN_IHCG_V1": ("invar_agent.ir.ihcg_bridge", "DOMAIN_IHCG_V1"),
    "DOMAIN_KERNEL_SOURCE": ("invar_agent.ir.ihcg_bridge", "DOMAIN_KERNEL_SOURCE"),
    "DOMAIN_SCIIR": ("invar_agent.ir.ihcg_bridge", "DOMAIN_SCIIR"),
    "DOMAIN_VERDICT_RECEIPT": ("invar_agent.ir.ihcg_bridge", "DOMAIN_VERDICT_RECEIPT"),
    "SealedSciIR": ("invar_agent.ir.ihcg_bridge", "SealedSciIR"),
    "domain_commit_json": ("invar_agent.ir.ihcg_bridge", "domain_commit_json"),
    "domain_commit_raw": ("invar_agent.ir.ihcg_bridge", "domain_commit_raw"),
    "jcs_canonicalize": ("invar_agent.ir.ihcg_bridge", "jcs_canonicalize"),
    "project_to_ihcg_v1": ("invar_agent.ir.ihcg_bridge", "project_to_ihcg_v1"),
    "seal_sciir_ihcg": ("invar_agent.ir.ihcg_bridge", "seal_sciir_ihcg"),
    # json_recovery
    "EmptyWhitespaceResponseError": ("invar_agent.ir.json_recovery", "EmptyWhitespaceResponseError"),
    "JsonRecoveryResult": ("invar_agent.ir.json_recovery", "JsonRecoveryResult"),
    "is_whitespace_only_response": ("invar_agent.ir.json_recovery", "is_whitespace_only_response"),
    "recover_json_object": ("invar_agent.ir.json_recovery", "recover_json_object"),
    # lower_uast
    "lower_sciir_to_builder_uast": ("invar_agent.ir.lower_uast", "lower_sciir_to_builder_uast"),
    # schema
    "AlgebraicClosureConfig": ("invar_agent.ir.schema", "AlgebraicClosureConfig"),
    "Archetype": ("invar_agent.ir.schema", "Archetype"),
    "ArchetypeConfig": ("invar_agent.ir.schema", "ArchetypeConfig"),
    "AssumptionEntry": ("invar_agent.ir.schema", "AssumptionEntry"),
    "BuilderStudioSpec": ("invar_agent.ir.schema", "BuilderStudioSpec"),
    "CanonicalResearchIR": ("invar_agent.ir.schema", "CanonicalResearchIR"),
    "ConservationPoolSpec": ("invar_agent.ir.schema", "ConservationPoolSpec"),
    "EquationSpec": ("invar_agent.ir.schema", "EquationSpec"),
    "ExprBinary": ("invar_agent.ir.schema", "ExprBinary"),
    "ExprConst": ("invar_agent.ir.schema", "ExprConst"),
    "ExprIfThenElse": ("invar_agent.ir.schema", "ExprIfThenElse"),
    "ExprNode": ("invar_agent.ir.schema", "ExprNode"),
    "ExprRand": ("invar_agent.ir.schema", "ExprRand"),
    "ExprSym": ("invar_agent.ir.schema", "ExprSym"),
    "ExprUnary": ("invar_agent.ir.schema", "ExprUnary"),
    "FixedPointConfig": ("invar_agent.ir.schema", "FixedPointConfig"),
    "FrozenSymbolTable": ("invar_agent.ir.schema", "FrozenSymbolTable"),
    "IntervalBound": ("invar_agent.ir.schema", "IntervalBound"),
    "LetBinding": ("invar_agent.ir.schema", "LetBinding"),
    "ModelBodyDraft": ("invar_agent.ir.schema", "ModelBodyDraft"),
    "MonteCarloConfig": ("invar_agent.ir.schema", "MonteCarloConfig"),
    "ObligationSpec": ("invar_agent.ir.schema", "ObligationSpec"),
    "OdePdeConfig": ("invar_agent.ir.schema", "OdePdeConfig"),
    "ParamSweepConfig": ("invar_agent.ir.schema", "ParamSweepConfig"),
    "RawEquationDraft": ("invar_agent.ir.schema", "RawEquationDraft"),
    "RawLetDraft": ("invar_agent.ir.schema", "RawLetDraft"),
    "RawObligationDraft": ("invar_agent.ir.schema", "RawObligationDraft"),
    "SciIR": ("invar_agent.ir.schema", "SciIR"),
    "ScientificDomain": ("invar_agent.ir.schema", "ScientificDomain"),
    "SiDimension": ("invar_agent.ir.schema", "SiDimension"),
    "SingleSymbolRepairPayload": ("invar_agent.ir.schema", "SingleSymbolRepairPayload"),
    "SlotRole": ("invar_agent.ir.schema", "SlotRole"),
    "SymbolDecl": ("invar_agent.ir.schema", "SymbolDecl"),
    "from_macro_domain": ("invar_agent.ir.schema", "from_macro_domain"),
    "to_macro_domain": ("invar_agent.ir.schema", "to_macro_domain"),
    # staged_synthesizer
    "StagedSciIRSynthesizer": ("invar_agent.ir.staged_synthesizer", "StagedSciIRSynthesizer"),
    "StagedSynthesisResult": ("invar_agent.ir.staged_synthesizer", "StagedSynthesisResult"),
    # total_fsm
    "LyapunovBudget": ("invar_agent.ir.total_fsm", "LyapunovBudget"),
    "TotalBoundaryAdapter": ("invar_agent.ir.total_fsm", "TotalBoundaryAdapter"),
    "classify_exception_to_reason": ("invar_agent.ir.total_fsm", "classify_exception_to_reason"),
    # typechecker
    "ScopeCheckOutcome": ("invar_agent.ir.typechecker", "ScopeCheckOutcome"),
    "parse_sci_expr": ("invar_agent.ir.typechecker", "parse_sci_expr"),
    "scope_check_and_lower": ("invar_agent.ir.typechecker", "scope_check_and_lower"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
