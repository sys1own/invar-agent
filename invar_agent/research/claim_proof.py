"""Promote a claim the enclosure proved on its stated domain to `PROVED_ON_DOMAIN`.

The discovery gates ask whether an effect is new and owed to a mechanism. A request to show that a consequence of a fully
specified model holds asks neither, and a model whose parameters the request pinned has no mechanism to null. The
enclosure engine has proved such a claim by then (`state.claim_evaluation`), so this verdict reads that proof, after the
same integrity checks the discovery path applies, and never outranks a discovery."""
from __future__ import annotations

import json
import math
import re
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


_PROMPT_NUMBER = re.compile(r"(?<![A-Za-z_\d.])[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_TIME_UNIT_AFTER = re.compile(r"\s*(?:s|sec|secs|seconds?|min|mins|minutes?|h|hrs?|hours?|days?|weeks?|months?|yrs?|years?)\b", re.I)
_SENTENCES = re.compile(r"(?<!\d)[.;?!\n]|[.;?!](?!\d)")


def _request_text(state: Any) -> str:
    return str(getattr(getattr(state, "blueprint", None), "research_prompt", "") or "")


def _prompt_numbers(prompt: str) -> list[float]:
    return [float(n) for n in _PROMPT_NUMBER.findall(prompt or "")]


def _written(value: float, prompt_numbers: list[float]) -> bool:
    """Whether the request wrote this number, as it is or as a percentage."""
    return any(math.isclose(value, n, rel_tol=1e-9, abs_tol=1e-12) or math.isclose(value, n / 100.0, rel_tol=1e-9, abs_tol=1e-12)
               for n in prompt_numbers)


def _axes(record: Mapping[str, Any], intent: Mapping[str, Any], prompt: str = "") -> tuple[tuple[ProvedAxis, ...], tuple[str, ...]]:
    """The inputs the proof holds over, each with where its value came from, and a condition for every one the
    request did not state. A proof on an assumed value is a proof under that assumption and says so. A value counts
    as stated only if the request contains that number: the model's own provenance label is not evidence."""
    symbols = {s.get("name"): s for s in intent.get("symbols") or [] if isinstance(s, dict)}
    numbers = _prompt_numbers(prompt)

    def provenance(name: str, lo: float, hi: float) -> str:
        label = _PROVENANCE.get(str(symbols.get(name, {}).get("provenance")), "assumed")
        if label == "stated" and prompt and lo == hi and not _written(lo, numbers):
            return "assumed"
        return label

    axes: dict[str, ProvedAxis] = {}
    for name, (lo, hi) in (record.get("domain") or {}).items():
        axes[name] = ProvedAxis(name=name, lo=float(lo), hi=float(hi), provenance=provenance(name, float(lo), float(hi)))
    for name, symbol in symbols.items():
        if name in axes or symbol.get("role") not in {"parameter", "constant"}:
            continue
        try:
            value = float(symbol.get("value_expr"))
        except (TypeError, ValueError):
            continue
        axes[name] = ProvedAxis(name=name, lo=value, hi=value, provenance=provenance(name, value, value))
    conditions = [
        f"holds for {a.name} = {a.lo:.8g}" + ("" if a.lo == a.hi else f" to {a.hi:.8g}")
        + (": the request did not state this value" if a.provenance == "assumed" else ": a standard value the request did not state")
        for a in axes.values() if a.provenance != "stated"]
    for name, symbol in symbols.items():
        if symbol.get("role") == "state" and symbol.get("provenance") in {"assumed_default", "derived"} and str(symbol.get("value_expr") or "").strip():
            conditions.append(f"holds for the initial value {name} = {symbol.get('value_expr')}: the request did not state this value")
    for equation in intent.get("equations") or []:
        if isinstance(equation, dict) and equation.get("provenance") in {"assumed_default", "derived"}:
            conditions.append(f"holds for the law {equation.get('lhs')} = {equation.get('rhs')}: written by the interpreter, not quoted from the request")
    return tuple(axes.values()), tuple(conditions)


def _unrealized_range(prompt: str, state: Any, record: Mapping[str, Any]) -> str | None:
    """A range the request states that the proved domain does not cover, as a short quote; None when every stated range is covered.

    A proof over one value is not a proof over "between 0.4 and 0.6". The pairs of numbers tied to a range word, and the
    values written with a tolerance, must each lie inside some proved axis; a pair that belongs to the claim or to a time
    span is not a domain."""
    from .claim_ledger import _SPREAD_CUE_RE, _SPREAD_PAIR_RE, _SPREAD_PCT_RE, _SPREAD_PM_RE, _SPREAD_FACTOR_RE, _stated_spreads

    domain = {name: (float(lo), float(hi)) for name, (lo, hi) in (record.get("domain") or {}).items()}

    def covered(lo: float, hi: float, name: str | None = None) -> bool:
        slack = 1e-9 * max(1.0, abs(lo), abs(hi))
        return any(a <= lo + slack and b >= hi - slack for n, (a, b) in domain.items() if name is None or n == name)

    for name, (lo, hi) in _stated_spreads(prompt).items():
        if not covered(lo, hi, name):
            return f"{name} in [{lo:.6g}, {hi:.6g}]"
    claim_numbers = set()
    for o in getattr(state.ihcg, "obligations", ()):
        claim_numbers |= {round(n, 9) for n in _prompt_numbers(str(o.expression))}
    for sentence_match in re.finditer(r"[^.;?!\n]*(?:\.\d[^.;?!\n]*)*", prompt):
        sentence = sentence_match.group(0)
        if not _SPREAD_CUE_RE.search(sentence):
            continue
        for pair in _SPREAD_PAIR_RE.finditer(sentence):
            lo, hi = (float(x) for x in ((pair.group(1), pair.group(2)) if pair.group(1) else (pair.group(3), pair.group(4))))
            if not lo < hi or _TIME_UNIT_AFTER.match(sentence, pair.end()):
                continue
            if {round(lo, 9), round(hi, 9)} <= claim_numbers or covered(lo, hi):
                continue
            return f"between {lo:.6g} and {hi:.6g}"
    for sentence_match in re.finditer(r"[^.;?!\n]*(?:\.\d[^.;?!\n]*)*", prompt):
        sentence = sentence_match.group(0)
        if (_SPREAD_PM_RE.search(sentence) or _SPREAD_PCT_RE.search(sentence) or _SPREAD_FACTOR_RE.search(sentence)) \
                and not any(a < b for a, b in domain.values()):
            return sentence.strip()[:80]
    return None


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
    stated = _unrealized_range(_request_text(state), state, record)
    if stated is not None:
        return f"STATED_RANGE_NOT_COVERED:{stated}"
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
    axes, conditions = _axes(record, _intent(planner_result), _request_text(state))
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
