"""Compacted Research Vault context builder for Research planning."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from .vault import ResearchVaultManager

_RESEARCH_REF_RE = re.compile(r"@research:([A-Za-z0-9_.-]+)")


def _referenced_ids(user_query: str, explicit: Optional[List[str]]) -> List[str]:
    ids = list(explicit or [])
    ids.extend(_RESEARCH_REF_RE.findall(user_query or ""))
    seen: List[str] = []
    for item in ids:
        if item and item not in seen:
            seen.append(item)
    return seen


def _keyword_match(run: Dict[str, Any], user_query: str) -> bool:
    """True when the query strongly matches a run's title keywords."""
    query = (user_query or "").lower()
    if not query or len(query) < 12:
        return False
    title = str(run.get("title", "")).lower()
    words = [w for w in re.split(r"[^a-z0-9]+", title) if len(w) >= 5]
    if not words:
        return False
    hits = sum(1 for w in words if w in query)
    return hits >= max(2, len(words) // 2)


def _metric_lines(metrics: Dict[str, Any], limit: int = 8) -> List[str]:
    lines: List[str] = []
    for name, entry in list(metrics.items())[:limit]:
        if not isinstance(entry, dict):
            continue
        value = entry.get("value")
        unit = entry.get("unit") or ""
        status = "verified" if entry.get("verified") else "unverified"
        lines.append(f"  - {name} = {value} {unit} ({status})".rstrip())
    return lines


def _contracts_digest_lines(
    contracts: List[Dict[str, Any]],
    indent: str = "  ",
) -> List[str]:
    """Render contracts_summary (initial_state / dt / steps / variable_map)."""
    lines: List[str] = []
    for contract in contracts[:4]:
        cid = contract.get("contract_id") or "contract"
        initial = contract.get("initial_state") or []
        lines.append(
            f"{indent}- {cid}: dt={contract.get('dt')} steps={contract.get('steps')}"
        )
        lines.append(f"{indent}  initial_state={initial}")
        variable_map = contract.get("variable_map") or {}
        if variable_map:
            compact = {
                slot: (entry.get("name") if isinstance(entry, dict) else entry)
                for slot, entry in variable_map.items()
            }
            lines.append(f"{indent}  variable_map={compact}")
    return lines


def _uploaded_research_directive(runs: List[Dict[str, Any]]) -> str:
    ids = ", ".join("@research:" + str(r.get("run_id")) for r in runs)
    return (
        "<uploaded_research_verification_directive>\n"
        f"The user attached USER-UPLOADED research ({ids}). Stage 1 MUST "
        "computationally verify the uploaded equations, constants and baseline "
        "unified_module.py exactly as provided (Sandbox_Execute + "
        "SMT_Concolic_Verify), reusing the extracted SI constants verbatim. "
        "Accrete any requested extensions or literature comparisons in Stage 2+.\n"
        "</uploaded_research_verification_directive>"
    )


def build_research_vault_context(
    workspace_dir: str | Path,
    referenced_ids: Optional[List[str]] = None,
    user_query: str = "",
    max_chars: int = 8000,
) -> str:
    """Compacted digest of all vault runs + full code for referenced runs (research mode)."""
    vault = ResearchVaultManager(workspace_dir)
    runs = vault.list_runs()
    if not runs:
        return (
            "<research_vault_context>\nSTATUS: EMPTY (no completed research runs "
            "in the Research Vault yet).\n</research_vault_context>"
        )

    explicit = _referenced_ids(user_query, referenced_ids)
    digest_lines: List[str] = []
    details: List[str] = []
    for run in runs:
        run_id = str(run.get("run_id", ""))
        title = str(run.get("title", run_id))
        verdict = run.get("verdict", "")
        status = run.get("status", "")
        backend = run.get("target_backend", "")
        origin = run.get("origin") or ""
        digest_lines.append(
            f"- @research:{run_id} | {title} | verdict={verdict or 'n/a'} | "
            f"status={status} | backend={backend or 'n/a'}"
            + (f" | origin={origin}" if origin else "")
        )
        metrics = _metric_lines(run.get("key_metrics") or {})
        if metrics:
            digest_lines.append("  key_metrics:")
            digest_lines.extend(metrics)
        constants = run.get("extracted_constants") or {}
        if constants:
            digest_lines.append("  extracted_constants:")
            digest_lines.extend(
                f"  - {k} = {v}" for k, v in list(constants.items())[:12]
            )
        equations = run.get("governing_equations") or []
        if equations:
            digest_lines.append("  governing_equations:")
            digest_lines.extend(f"  - {e}" for e in equations[:8])
        evidence = run.get("structured_evidence") or {}
        evidence_params = evidence.get("parameters") or {}
        if evidence_params:
            digest_lines.append("  structured_evidence_si_constants:")
            for name, p in list(evidence_params.items())[:12]:
                digest_lines.append(
                    f"  - {name} = {p.get('si_value')} {p.get('si_unit') or ''}".rstrip()
                )
        evidence_eqs = evidence.get("equations") or []
        if evidence_eqs:
            digest_lines.append("  structured_evidence_equations (python hints):")
            for e in evidence_eqs[:6]:
                hint = e.get("rhs_python_hint") or e.get("rhs_latex") or ""
                digest_lines.append(f"  - {e.get('lhs', '')} = {hint}")
        functions = run.get("verified_functions") or []
        if functions:
            digest_lines.append(f"  verified_functions: {', '.join(functions[:10])}")
        digest_lines.extend(_contracts_digest_lines(run.get("contracts_summary") or []))

        referenced = run_id in explicit or _keyword_match(run, user_query)
        if referenced:
            detail = vault.get_run(run_id)
            if detail is not None:
                code = detail.get("unified_module_code") or ""
                spec_parts = [
                    f"title: {title}",
                    f"verdict: {verdict}",
                    f"status: {status}",
                ]
                metrics_block = "\n".join(
                    _metric_lines(run.get("key_metrics") or {}, limit=16)
                )
                if metrics_block:
                    spec_parts.append("verified_metrics:\n" + metrics_block)
                constants_block = "\n".join(
                    f"- {k} = {v}" for k, v in list(constants.items())[:24]
                )
                if constants_block:
                    spec_parts.append("extracted_constants:\n" + constants_block)
                equations_block = "\n".join(f"- {e}" for e in equations[:16])
                if equations_block:
                    spec_parts.append("governing_equations:\n" + equations_block)
                contracts_block = "\n".join(
                    _contracts_digest_lines(
                        run.get("contracts_summary") or [], indent="  "
                    )
                )
                if contracts_block:
                    spec_parts.append(
                        "simulation_contracts (initial_state, "
                        "dt, steps, variable_map — reproduce these "
                        "EXACTLY, never bisect):\n" + contracts_block
                    )
                details.append(
                    f'<referenced_research_detail id="{run_id}">\n'
                    + "\n".join(spec_parts)
                    + "\n\n# unified_module.py (verified)\n```python\n"
                    + (code[:6000] or "# (no unified module archived)")
                    + "\n```\n</referenced_research_detail>"
                )

    body = (
        "<research_vault_context>\nCOMPACTED RESEARCH DIGEST:\n"
        + "\n".join(digest_lines)
    )
    if details:
        body += "\n\nAUTO-EXPANDED REFERENCED RESEARCH:\n" + "\n\n".join(details)
    body += "\n</research_vault_context>"
    if len(body) > max_chars:
        body = body[:max_chars] + "\n…(truncated)\n</research_vault_context>"
    uploaded = [
        r
        for r in runs
        if r.get("origin") == "user_upload" and str(r.get("run_id")) in explicit
    ]
    if uploaded:
        body += "\n\n" + _uploaded_research_directive(uploaded)
    return body
