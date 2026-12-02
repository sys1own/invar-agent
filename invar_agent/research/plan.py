"""Single-path v2 Research planning entry point."""

from __future__ import annotations

import inspect
import sys
from typing import Any, Callable, Dict, List, Optional

from ..nl.frontend import NLCaller
from ..schemas.research import FeasibilityVerdict
from .feasibility import _QUANTITATIVE_HINTS, _heuristic_verdict, truncate_at_sentence
from .nl_plan import plan_with_nl_frontend


class ProviderUnconfigured(RuntimeError):
    """Raised when Research planning is requested without an LLM provider configured."""


async def _emit(
    progress_cb: Optional[Callable[[str, Dict[str, Any]], Any]],
    step: str,
    message: str,
    **extra: Any,
) -> None:
    """Emit immediate, flushed console & SSE progress logs during blueprint planning."""
    line = f"[PLAN_PROGRESS:{step}] {message}"
    try:
        sys.stderr.write(line + "\n")
        sys.stderr.flush()
    except Exception:
        pass
    if progress_cb is not None:
        payload = {"event": "activity", "stage": "PLAN", "step": step, "message": message, **extra}
        try:
            res = progress_cb("search_log", payload)
            if inspect.isawaitable(res):
                await res
        except Exception:
            pass


def compact_literature_digest(
    items: List[Dict[str, Any]],
    limit: int = 6,
    max_chars: int = 2800,
    *,
    question: str = "",
    title: str = "",
    hypothesis: str = "",
) -> str:
    """Bounded, relevance-ranked evidence digest (top-K citations, equations, SI constants)."""
    if not items:
        return "(none retrieved)"
    try:
        from .report import rank_literature_by_relevance

        ranked = rank_literature_by_relevance(
            items, prompt=question, title=title, hypothesis=hypothesis
        )
    except Exception:  # noqa: BLE001
        ranked = list(items)
    lines: List[str] = []
    total_chars = 0
    for it in ranked[:limit]:
        if not isinstance(it, dict):
            continue
        year = f" ({it.get('year')})" if it.get("year") else ""
        summary = truncate_at_sentence(str(it.get("summary") or ""), 220)
        eqs = [str(e) for e in (it.get("equations") or [])[:2] if str(e).strip()]
        consts = it.get("constants") or {}
        const_bits = (
            [f"{k}={v}" for k, v in list(consts.items())[:4]]
            if isinstance(consts, dict)
            else []
        )
        extra_bits: List[str] = []
        if eqs:
            extra_bits.append("eqs: " + "; ".join(eqs)[:160])
        if const_bits:
            extra_bits.append("consts: " + ", ".join(const_bits)[:120])
        extra_str = f" [{'; '.join(extra_bits)}]" if extra_bits else ""
        line = f"- [{it.get('source')}] {it.get('title')}{year}: {summary}{extra_str}"
        if total_chars + len(line) + 1 > max_chars and lines:
            break
        lines.append(line[:max_chars])
        total_chars += len(line) + 1
    return "\n".join(lines) if lines else "(none retrieved)"


async def plan_research(
    question: str,
    *,
    nl_caller: Optional[NLCaller],
    literature: Optional[List[Dict[str, Any]]] = None,
    literature_digest: Optional[str] = None,
    literature_status: str = "OK",
    assume_feasible: bool = False,
    extra_context: str = "",
    progress_cb: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
) -> Dict[str, Any]:
    """Single-path v2 Research planning: qualitative gate -> literature digest -> NL frontend."""
    heuristic = _heuristic_verdict(question)
    await _emit(
        progress_cb,
        "feasibility_precheck",
        f"Heuristic feasibility pre-check: verdict={heuristic.verdict}",
        verdict=str(heuristic.verdict),
    )

    # Deterministic qualitative / no-computable-intent gate: purely qualitative or
    # subjective prompts never consume LLM budget or get math-washed.
    if (
        heuristic.verdict == FeasibilityVerdict.REFUSED_UNSUITABLE
        and not assume_feasible
        and not _QUANTITATIVE_HINTS.search(question.lower())
    ):
        return {
            "feasibility": heuristic,
            "blueprint": None,
            "source": "heuristic_offline",
        }

    if nl_caller is None:
        if heuristic.verdict.startswith("REFUSED") and not assume_feasible:
            return {
                "feasibility": heuristic,
                "blueprint": None,
                "source": "heuristic_offline",
            }
        raise ProviderUnconfigured(
            "Research planning requires a configured LLM provider."
        )

    compacted_lit = (
        literature_digest
        if literature_digest is not None
        else compact_literature_digest(literature or [], question=question)
    )
    await _emit(
        progress_cb,
        "evidence_compaction",
        f"Compacted {len(literature or [])} literature sources into {len(compacted_lit)} chars.",
        raw_sources=len(literature or []),
        compacted_chars=len(compacted_lit),
        literature_status=literature_status,
    )

    return await plan_with_nl_frontend(
        question,
        nl_caller=nl_caller,
        literature=compacted_lit,
        extra_context=extra_context,
        progress_cb=progress_cb,
        assume_feasible=assume_feasible,
    )
