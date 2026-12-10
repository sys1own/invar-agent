"""Final Verified Quantitative Research Report synthesis.

Deterministic (no LLM): every number is pulled directly from the verified
sandbox execution telemetry (``obs_<metric>`` observables published from the
blueprint ``variable_map`` plus the standard final-state telemetry), so the
report can never invent values.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

from ..schemas.research import SimulationResult


def extract_observables(variable_map: Dict[str, int],
                        results: List[SimulationResult]) -> Dict[str, Dict[str, Any]]:
    """Collect ``obs_<name>`` telemetry values per verified result.

    Returns {metric_name: {"value": float, "contract_id": str, "stage": int, "status": str}}.
    Later (higher-stage) VERIFIED results win; a FALSIFIED result never
    downgrades a metric that was already VERIFIED.
    """
    if not variable_map:
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for result in sorted(results, key=lambda r: (r.stage or 0)):
        if result.status != 'VERIFIED':
            continue
        for name in variable_map:
            if name.lower().endswith(('_positivity', '_nonnegative', '_nonneg', '_conservation', '_window', '_bound', '_finite', '_check')):
                continue
            key = f"obs_{name}"
            value = result.telemetry.get(key)
            if isinstance(value, (int, float)) and math.isfinite(value):
                prev = out.get(name)
                if prev is not None and prev.get("status") == "VERIFIED" and result.status != "VERIFIED":
                    continue
                out[name] = {
                    "value": float(value),
                    "contract_id": result.contract_id,
                    "stage": result.stage or 0,
                    "status": result.status,
                }
    return out


def _fmt_value(value: float) -> str:
    if value != value or value in (float("inf"), float("-inf")):  # NaN/inf guard
        return "n/a"
    magnitude = abs(value)
    if magnitude != 0 and (magnitude >= 1e6 or magnitude < 1e-4):
        return f"{value:.6e}"
    return f"{value:.6g}"


def rank_literature_by_relevance(
    literature: List[Dict[str, Any]],
    *,
    prompt: str = "",
    title: str = "",
    hypothesis: str = "",
) -> List[Dict[str, Any]]:
    """Rank deduplicated literature hits by prompt/domain relevance and Stage 1 priority."""
    import re as _re
    stop = {
        "with", "from", "that", "this", "into", "over", "under", "between",
        "using", "model", "models", "system", "state", "stage", "stages",
        "verify", "verification", "simulate", "simulation", "sweep", "protocol",
        "across", "explicit", "euler", "step", "steps", "time", "initial",
        "final", "range", "values", "bound", "bounds", "finite", "nonneg",
    }
    ctx_tokens = {
        tok for tok in _re.findall(r"[a-z]{4,}", f"{prompt} {title} {hypothesis}".lower())
        if tok not in stop
    }
    off_re = _re.compile(
        r"\b(?:covid[- ]?19|sars[- ]?cov[- ]?2|burn\s+contracture|post[- ]?burn|"
        r"wound\s+healing|randomized\s+controlled\s+trial|case\s+report)\b",
        _re.I,
    )
    clinical_ctx = bool(off_re.search(prompt or "") or off_re.search(hypothesis or ""))
    scored: List[Tuple[float, int, Dict[str, Any]]] = []
    seen: set = set()
    for idx, item in enumerate(literature or []):
        if not isinstance(item, dict):
            continue
        title_s = str(item.get("title") or "untitled")
        source_s = str(item.get("source") or "?")
        url_s = str(item.get("url") or "").strip().lower().rstrip("/")
        norm_t = _re.sub(r"[^a-z0-9]+", " ", title_s.lower()).strip()
        key = ("url", url_s) if url_s else ("title", source_s, norm_t or title_s)
        if key in seen:
            continue
        seen.add(key)
        summary_s = str(item.get("summary") or "")
        t_toks = set(_re.findall(r"[a-z]{4,}", title_s.lower()))
        s_toks = set(_re.findall(r"[a-z]{4,}", summary_s.lower()))
        score = 3.0 * len(ctx_tokens & t_toks) + 1.0 * len(ctx_tokens & s_toks)
        if int(item.get("stage", 1) or 1) == 1:
            score += 4.0
        if item.get("equations"):
            score += 1.5
        if item.get("constants"):
            score += 1.0
        if not clinical_ctx and off_re.search(f"{title_s} {summary_s}"):
            score -= 8.0
        scored.append((score, -idx, item))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [x[2] for x in scored]


def _render_end(record: Dict[str, Any], key: str) -> str:
    end = record.get(key)
    if not end:
        return ""
    value = end.get("value")
    bound = f"in [{value[0]:.12g}, {value[1]:.12g}]" if value else (
        f"later than {end['at_least']:.12g}" if end.get("at_least") is not None else f"undecided (`{end['status']}`)")
    return f"- At `{record['parameter']} = {end['p']:.12g}` the quantity is {bound}."


def render_claim_evaluation(record: Dict[str, Any]) -> List[str]:
    """What the enclosures proved about the claim, stated apart from the verdict."""
    lines = ["### Claim on its declared domain", "", f"**Evaluation:** `{record.get('status')}`" + (
        f" (`{record['reason']}`)" if record.get("reason") else ""), ""]
    if record.get("margin"):
        point = "Counterexample" if record.get("status") == "REFUTED" else "Example"
        where = f"at the {point.lower()}" if record.get("witness") else "everywhere on the domain"
        ends = ", ".join("unbounded" if v is None else f"{v:.12g}" for v in record["margin"])
        lines.append(f"- Claim margin {where}: [{ends}] (positive means it holds).")
    if record.get("domain"):
        lines.append("- Constants covered: " + ", ".join(f"`{n}` in [{lo:g}, {hi:g}]" for n, (lo, hi) in record["domain"].items())
                     + f" ({record.get('boxes')} boxes).")
    if record.get("witness"):
        lines.append(f"- {point}: " + ", ".join(f"`{n}={v:.12g}`" for n, v in record["witness"].items()) + ".")
    return [*lines, "", "_This evaluation is evidence; the verdict above also requires every gate._"]


def render_boundary(record: Dict[str, Any]) -> List[str]:
    """A threshold search in words: what is proven, over what, and what is only estimated."""
    name, status = record.get("parameter"), record.get("status")
    condition = f"`{record.get('op')}({record.get('body')}) {record.get('comparator')} {record.get('threshold')}`"
    which = "smallest" if record.get("want") == "min" else "largest"
    lines = [f"### Threshold search: {which} `{name}` with {condition}", "", f"**Status:** `{status}`"
             + (f" (`{record['reason']}`)" if record.get("reason") else ""), ""]
    span, excluded = record.get("range"), record.get("excluded") or {}
    if span:
        lines.append(f"- Declared range: [{span[0]:.12g}, {span[1]:.12g}].")
    if status == "BOUNDARY_CERTIFIED":
        lo, hi = record["bracket"]
        lines.append(f"- The {which} such `{name}` lies in [{lo:.12g}, {hi:.12g}] (width {hi - lo:.3g}).")
    elif status == "SATISFIED_AT_RANGE_END":
        lines.append(f"- The condition already holds at the {'lower' if which == 'smallest' else 'upper'} end of the range.")
    elif status == "NOT_SATISFIABLE_IN_RANGE":
        lines.append(f"- Proven: no `{name}` in the declared range meets the condition.")
    elif status == "BOUNDARY_MINIMALITY_NOT_CERTIFIED":
        lo, hi = record["crossing"]
        lines.append(f"- A boundary lies in [{lo:.12g}, {hi:.12g}]; it is **not** proven to be the {which}.")
    else:
        lines.append("- No boundary is certified.")
    if excluded and excluded["from"] != excluded["to"]:
        lo, hi = sorted((excluded["from"], excluded["to"]))
        lines.append(f"- Proven free of satisfying values: [{lo:.12g}, {hi:.12g}] ({excluded['boxes']} boxes).")
    lines += [text for text in (_render_end(record, "unsatisfied"), _render_end(record, "satisfied")) if text]
    if record.get("held"):
        lines.append("- Other inputs held at: " + ", ".join(f"`{k}={v}`" for k, v in record["held"].items()) + ".")
    scan = record.get("scan")
    if scan:
        estimate = f" near {scan['p_star']:.9g}" if scan.get("p_star") is not None else ""
        lines.append(f"- Sampling scan, an estimate and not a proof: `{scan['status']}`{estimate}.")
    return lines


def render_claim_proof(certificate, trust_boundary) -> List[str]:
    """A proof of the stated claim, said as that and no more: it asserts neither novelty nor a mechanism."""
    quantifier = "For every value" if certificate.quantifier == "FORALL" else "For some value"
    lines = ["## Claim Proved on the Stated Domain", "", "**Verdict:** `PROVED_ON_DOMAIN` (a proof of the claim, not a discovery)",
             f"**BLAKE3 receipt:** `{certificate.blake3_receipt}`", "",
             f"{quantifier} of the declared inputs in the domain below, the model as formalized satisfies the claim. This was proved by a "
             "rigorous enclosure of the claim margin. It makes no claim of novelty or of a mechanism.", "",
             f"**Claim:** {certificate.hypothesis_quote or '; '.join(certificate.claim)}", f"**Formalized as:** `{'; '.join(certificate.claim)}`"]
    ends = ", ".join("unbounded" if v is None else f"{v:.12g}" for v in (certificate.margin_lo, certificate.margin_hi))
    lines += [f"**Claim margin over the domain:** [{ends}] (positive means it holds).", ""]
    if certificate.witness:
        lines += ["**Example:** " + ", ".join(f"`{n}` = {v:.9g}" for n, v in certificate.witness.items()), ""]
    if certificate.domain:
        lines += ["| Input | Range | Source |", "|---|---|---|"]
        lines += [f"| `{a.name}` | {a.lo:.9g}" + ("" if a.lo == a.hi else f" to {a.hi:.9g}") + f" | {a.provenance} |" for a in certificate.domain]
        lines.append("")
    if certificate.conditions:
        lines += ["**Conditions of this proof:**", *(f"- {c}" for c in certificate.conditions), ""]
    lines += [f"Cover: `{certificate.cover.get('engine')}`, {certificate.cover.get('boxes')} boxes, digest `{str(certificate.cover.get('digest'))[:16]}`.",
              "", "**Trust Boundary (TCB):** " + "; ".join(trust_boundary) + "."]
    return lines


def render_meaningfulness_certificate(certificate, preserved=None, equilibria=None) -> str:
    from .epistemic import TRUST_BOUNDARY, parse_run_certificate
    certificate = parse_run_certificate(certificate)
    if getattr(certificate, "schema_version", "") in ("computation_certificate.v1", "computation_no_claim.v1"):
        _v = getattr(certificate, "epistemic_verdict", None) or getattr(certificate, "verdict", None)
        _v_str = _v.value if hasattr(_v, "value") else str(_v)
        lines = [
            "## Computation Certificate (Compute-Only)",
            "",
            f"**Verdict:** `{_v_str}`",
            f"**BLAKE3 receipt:** `{certificate.blake3_receipt}`",
            "",
        ]
        if getattr(certificate, "quantities", ()):
            lines += ["| Quantity | Value | Interval [lo, hi] | Epsilon | Unit | Method |", "|---|---:|---|---:|---|---|"]
            for q in certificate.quantities:
                lines.append(
                    f"| `{q.name}` | {q.value:.6g} | [{q.lo:.6g}, {q.hi:.6g}] | {q.epsilon_total:.3g} | `{q.unit}` | `{q.method}` |"
                )
            # An equilibrium's stability and the extent of the search are part of what was found, not a footnote.
            roots = [q for q in certificate.quantities if q.method == "FIXED_POINT_KRAWCZYK"]
            if roots:
                lines += ["", "**Equilibria: stability and scope**", ""]
                lines += [f"- `{q.name}`: {q.expression}" for q in roots]
            sampled = [q for q in certificate.quantities if q.method == "MC_EMPIRICAL_BERNSTEIN"]
            if sampled:
                lines += ["", "**Statistical estimates (not proofs)**", ""]
                lines += [f"- `{q.name}`: {q.expression}" for q in sampled]
            audits = getattr(certificate, "fidelity_audits", {})
            for q in certificate.quantities:
                if q.method == "TRAJECTORY_FUNCTIONAL" and q.name in audits:
                    lines += ["", f"`{q.name}` is a grid-refinement estimate, not an enclosure: `{audits[q.name]['status']}`."]
        if getattr(certificate, "boundary", None):
            lines += ["", *render_boundary(certificate.boundary)]
        lines += ["", "**Trust Boundary (TCB):** " + "; ".join(TRUST_BOUNDARY) + "."]
        return "\n".join(lines)
    if getattr(certificate, "schema_version", "") == "claim_proved_on_domain.v1":
        return "\n".join(render_claim_proof(certificate, TRUST_BOUNDARY))
    lines = ["## Epistemic Meaningfulness Certificate", "", f"**Epistemic verdict:** `{certificate.epistemic_verdict.value}`",
             f"**BLAKE3 receipt:** `{certificate.blake3_receipt}`", ""]
    if hasattr(certificate, "ihcg_anchor"):
        from .meaningfulness import meaningfulness_gates
        lines += ["| Gate | Passed |", "|---|---|"]
        lines += [f"| `{gate}` | {passed} |" for gate, passed in meaningfulness_gates(certificate).items()]
    else: lines += [f"Unverified: {certificate.failure_reason}. No formal hypothesis was fabricated for this legacy run."]
    evidence = getattr(certificate, "computed_evidence", None) or getattr(certificate, "diagnostics", None) or {}
    if evidence.get("claim_evaluation"):
        lines += ["", *render_claim_evaluation(evidence["claim_evaluation"])]
    if evidence.get("boundary"):
        lines += ["", *render_boundary(evidence["boundary"])]
        if hasattr(certificate, "ihcg_anchor"):
            lines += ["", "_This search is computed evidence beside the verdict; no gate reads it._"]
    if evidence.get("quantities"):
        lines += ["", "| Quantity | Interval [lo, hi] | Method |", "|---|---|---|"]
        lines += [f"| `{q['name']}` | [{q['lo']:.9g}, {q['hi']:.9g}] | `{q['method']}` |" for q in evidence["quantities"]]
    audits = preserved or getattr(certificate, "preserved_vs_enforced", {})
    if audits:
        lines += ["", "| Stage/domain | Total | Preserved | Projected | Stabilized | Enforcement ratio |", "|---|---:|---:|---:|---:|---:|"]
        for domain, audit in sorted(audits.items()):
            lines.append(f"| {domain} | {audit.total_steps} | {audit.preserved_steps} | {audit.projected_steps} | {audit.stabilized_steps} | {audit.enforcement_ratio:.6g} |")
    ledger = getattr(certificate, "assumptions_ledger", None) or getattr(getattr(certificate, "ihcg_anchor", None), "assumptions_ledger", None) or ()
    if ledger:
        lines += ["", "### Formalization Assumptions Ledger", "", "| Kind | Symbol / Field | Value / Expression | Source | Rationale |", "|---|---|---|---|---|"]
        for item in ledger:
            kind = getattr(item, "kind", None) or (item.get("kind") if isinstance(item, dict) else "")
            sym = getattr(item, "symbol_or_field", None) or (item.get("symbol_or_field") if isinstance(item, dict) else "")
            val = str(getattr(item, "value_or_expr", None) or (item.get("value_or_expr") if isinstance(item, dict) else "")).replace("|", "/")
            src = getattr(item, "source", None) or (item.get("source") if isinstance(item, dict) else "")
            rat = str(getattr(item, "rationale", None) or (item.get("rationale") if isinstance(item, dict) else "")).replace("|", "/")
            lines.append(f"| `{kind}` | `{sym}` | `{val}` | `{src}` | {rat} |")
    lines += ["", "**Trust Boundary (TCB):** " + "; ".join(TRUST_BOUNDARY) + "."]
    if equilibria:
        from .equilibrium import render_equilibrium_section
        lines += ["", render_equilibrium_section(equilibria)]
    lines += ["", "_Formal conclusions are conditional on the TCB. Rewrite sampling and differential/FD checks are empirical; libm bounds are assumed, and cooperative deadlines are not hard preemption. Unsupported interval operations fail closed._"]
    return "\n".join(lines)
