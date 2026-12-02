"""Minimal deterministic ResearchBlueprint validation and IHCG sealing (post-S1.4 fixed-point collapse)."""

from __future__ import annotations

from typing import Any, Dict

from ..schemas.research import ResearchBlueprint
from .epistemic import compile_blueprint_ihcg
from .formal_evidence import attach_formal_evidence


def parse_blueprint(
    payload: Dict[str, Any], *, question_kind: str = "MIXED"
) -> ResearchBlueprint:
    """Validate a compiled v2 ResearchBlueprint payload and attach formal evidence."""
    blueprint = ResearchBlueprint.model_validate(payload)
    return attach_formal_evidence(blueprint, question_kind=question_kind)


def parse_planned_blueprint(
    payload: Dict[str, Any],
    question: str,
    *,
    require_evidence: bool = False,
    question_kind: str | None = None,
) -> ResearchBlueprint:
    """Validate a planned v2 ResearchBlueprint and verify its compiled IHCG."""
    blueprint = parse_blueprint(
        {**payload, "research_prompt": question},
        question_kind=question_kind or "MIXED",
    )
    pack = blueprint.ihcg_evidence
    if pack is None:
        if require_evidence:
            raise ValueError(
                "FORMAL_EVIDENCE_MISSING: planned blueprint requires compiled ihcg_evidence"
            )
    else:
        if pack["evidence"].get("claimless"):
            blueprint = blueprint.model_copy(update={"falsifiable_hypothesis": question})
        compile_blueprint_ihcg(blueprint)
    return blueprint


_parse_planned_blueprint = parse_planned_blueprint
