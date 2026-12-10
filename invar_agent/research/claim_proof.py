"""Promote a claim the enclosure proved on its stated domain to `PROVED_ON_DOMAIN`.

The discovery gates ask whether an effect is new and owed to a mechanism. A request to show that a consequence of a fully
specified model holds asks neither, and a model whose parameters the request pinned has no mechanism to null. The
enclosure engine has proved such a claim by then (`state.claim_evaluation`), so this verdict reads that proof, after the
same integrity checks the discovery path applies, and never outranks a discovery."""
from __future__ import annotations

import json
import math
from typing import Any, Mapping

from . import meaningfulness as m
from .accretion import code_hash
from .claims import ClaimProofCertificate, ProvedAxis, seal_claim_proof_certificate

# Stops that mean "no mechanism to compare against", never a defect of the run.
NO_MECHANISM_REASONS = frozenset({
    "no declared mechanism is available for a deterministic null intervention",
    "MECHANISM_NOT_DECLARED",
})
# Gates of a finished certificate that may fail without touching the proof: novelty, mechanism and significance.
DISCOVERY_ONLY_GATES = frozenset({"phi_epistemic", "phi_novel", "phi_active"})
_PROVENANCE = {"user_explicit": "stated", "literature_standard": "standard"}


def _intent(planner_result: Mapping[str, Any]) -> dict[str, Any]:
    raw = planner_result.get("intent_blueprint_jcs")
    try:
        parsed = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _axes(record: Mapping[str, Any], intent: Mapping[str, Any]) -> tuple[tuple[ProvedAxis, ...], tuple[str, ...]]:
    """The inputs the proof holds over, each with where its value came from, and a condition for every one the
    request did not state. A proof on an assumed value is a proof under that assumption and says so."""
    symbols = {s.get("name"): s for s in intent.get("symbols") or [] if isinstance(s, dict)}
    axes: dict[str, ProvedAxis] = {}
    for name, (lo, hi) in (record.get("domain") or {}).items():
        axes[name] = ProvedAxis(name=name, lo=float(lo), hi=float(hi), provenance=_PROVENANCE.get(str(symbols.get(name, {}).get("provenance")), "assumed"))
    for name, symbol in symbols.items():
        if name in axes or symbol.get("role") not in {"parameter", "constant"}:
            continue
        try:
            value = float(symbol.get("value_expr"))
        except (TypeError, ValueError):
            continue
        axes[name] = ProvedAxis(name=name, lo=value, hi=value, provenance=_PROVENANCE.get(str(symbol.get("provenance")), "assumed"))
    conditions = tuple(
        f"holds for {a.name} = {a.lo:.8g}" + ("" if a.lo == a.hi else f" to {a.hi:.8g}")
        + (": the request did not state this value" if a.provenance == "assumed" else ": a standard value the request did not state")
        for a in axes.values() if a.provenance != "stated")
    return tuple(axes.values()), conditions


def refusal_reason(state: Any, planner_result: Mapping[str, Any]) -> str | None:
    """Why a run cannot be promoted, or None when every condition holds. Each condition is a named check."""
    graph, record = state.ihcg, state.claim_evaluation
    if graph is None or graph.claimless:
        return "NO_CLAIM"
    if graph.search is not None or getattr(graph, "quantifier_mode", None) not in {"FORALL", "EXISTS"}:
        return "CLAIM_SHAPE_NOT_PROVABLE"
    if state.epistemic_verdict in {"VERIFIED_DISCOVERY", "VERIFIED_BOUNDARY_DISCOVERY", "VERIFIED_FALSIFICATION"}:
        return "ALREADY_VERIFIED"
    if not record or record.get("status") != "PROVED_ON_DOMAIN" or record.get("engine") != "validated_flow":
        return "NO_PROOF"
    margin = record.get("margin") or [None, None]
    if margin[0] is None or not math.isfinite(margin[0]) or margin[0] <= 0.0 or not record.get("digest"):
        return "PROOF_MARGIN_NOT_ON_THE_PROVING_SIDE"
    certificate = state.meaningfulness_certificate
    if isinstance(certificate, m.MeaningfulnessCertificate):
        failed = {name for name, ok in m.meaningfulness_gates(certificate).items() if not ok}
        if failed - DISCOVERY_ONLY_GATES:
            return "RUN_GATE_FAILED:" + ",".join(sorted(failed - DISCOVERY_ONLY_GATES))
        if not certificate.fidelity_audit.passed:
            return "FIDELITY_NOT_PASSED"
    elif state.reason_code not in NO_MECHANISM_REASONS:
        return f"STOP_REASON_NOT_PROMOTABLE:{state.reason_code}"
    if not all(audit.passed for audit in state.preserved_vs_enforced.values()):
        return "PURITY_NOT_PASSED"
    return None


def _integrity_failure(state: Any) -> str | None:
    """The checks a finished certificate already carries, recomputed for a run that stopped before one existed."""
    from .epistemic import verify_blueprint_entailment_lock
    from .falsification import _model_constraints

    graph = state.ihcg
    claims = tuple(o.expression for o in graph.obligations if o.obligation_class == "HYPOTHESIS_TARGET")
    if not claims:
        return "NO_CLAIM"
    if not verify_blueprint_entailment_lock(state.blueprint, graph).entailment_locked:
        return "ENTAILMENT_LOCK_BROKEN"
    contract = m.classify_contract_vacuity(graph, list(_model_constraints(graph).values()))
    if contract.classification not in {"CONSTRAINING", "INFEASIBLE_UNDER_MODEL"} or contract.redundant_conjuncts:
        return f"CONTRACT_{contract.classification}"
    audit = m.verify_claim_nontriviality(graph, claims)
    return None if audit.passed else str(audit.failure_reason)


def seal_claim_proof(machine: Any, state: Any) -> str | None:
    """Replace an inconclusive outcome by the proved one. Returns the reason it did not, or None when it did."""
    planner_result = getattr(machine, "planner_result", None) or {}
    reason = refusal_reason(state, planner_result)
    if reason is None:
        try:
            reason = _integrity_failure(state)
        except (ValueError, KeyError, TypeError) as exc:
            reason = f"INTEGRITY_CHECK_UNAVAILABLE:{exc}"[:200]
    if reason is not None:
        return reason
    graph, record = state.ihcg, state.claim_evaluation
    axes, conditions = _axes(record, _intent(planner_result))
    margin = record["margin"]
    state.meaningfulness_certificate = seal_claim_proof_certificate(ClaimProofCertificate(
        run_id=state.blueprint.blueprint_id, ihcg_digest=graph.h_ihcg, uast_digest=code_hash(state.blueprint.code_template),
        hypothesis_quote=str(state.blueprint.falsifiable_hypothesis or ""),
        claim=tuple(o.expression for o in graph.obligations if o.obligation_class == "HYPOTHESIS_TARGET"),
        quantifier=record["quantifier"], domain=axes, margin_lo=float(margin[0]),
        margin_hi=None if margin[1] is None else float(margin[1]), witness=record.get("witness"),
        cover={k: record[k] for k in ("engine", "boxes", "calls", "digest") if k in record},
        conditions=conditions,
        purity_audit={tag: audit.model_dump(mode="json") for tag, audit in state.preserved_vs_enforced.items()},
        blake3_receipt="0" * 64))
    state.status = state.epistemic_verdict = "PROVED_ON_DOMAIN"
    state.reason_code = None
    return None
