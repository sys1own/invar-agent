"""Verbatim prompt provenance, quantitative clause scanning, and temporal scope (layer 2: ir)."""
from __future__ import annotations

import ast
from decimal import Decimal
import re
import unicodedata
from typing import Any, Mapping

from pydantic import BaseModel, ConfigDict, ValidationError

from invar_agent.ir.schema import ObligationProvenance

_NUMBER = re.compile(
    r"(?<![\w.])[+\-−]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+\-−]?\d+)?(?!\d|\.\d|[eE][+\-−]?\d)"
)
_CLAIM = re.compile(
    r"[<>≤≥≠=]|\b(?:claim|hypothesis|whether|prove|disprove|falsify|verify|at least|at most|"
    r"more than|less than|greater than|no (?:more|less) than|exceed\w*|below|above|"
    r"equal\w*|reach\w*|between|within|remain\w*|always|never)\b",
    re.I,
)

_QUANT_PHRASE_RE = re.compile(
    r"(?:<=|>=|<|>|==|≤|≥|"
    r"\b(?:never\s+exceeds?|exceeds?|at\s+least|at\s+most|no\s+more\s+than|"
    r"less\s+than|greater\s+than|below|above|under|over)\b)",
    re.IGNORECASE,
)
_NUM_TOKEN_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


_LITERAL_QUOTIENT = re.compile(r"\(\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*\)")


def _fold_quotient(match: re.Match[str]) -> str:
    """`(1.0 / 20.0)` -> `0.05`, only when the quotient is an exact finite decimal."""
    num, den = Decimal(match[1]), Decimal(match[2])
    if den == 0 or (num / den) * den != num:
        return match[0]
    return format(num / den, "f")


class QuantitativeClause(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: int
    end: int
    comparator: str
    number_text: str
    quote: str


def bind_obligation_provenance(prompt: str, obligation: dict, *, question_kind: str) -> dict:
    """Bind a verbatim model quote to its first valid occurrence in the prompt."""
    try:
        provenance = ObligationProvenance.model_validate(obligation.get("provenance"))
    except ValidationError:
        provenance = ObligationProvenance(origin="MODEL_DEFAULT", span=None)
    prompt = unicodedata.normalize("NFC", prompt)
    quote = unicodedata.normalize("NFC", provenance.quote)
    quote_matches = tuple(_NUMBER.finditer(quote))
    quote_numbers = {match[0] for match in quote_matches}
    expression = str(obligation.get("expression") or "")
    quoted = {Decimal(value.replace("−", "-")) for value in quote_numbers}
    # The lowering renders the user's `0.05` as the exact rational `(1.0 / 20.0)`: fold it back.
    numbers_grounded = any(
        {Decimal(value.replace("−", "-")) for value in _NUMBER.findall(text)} <= quoted
        for text in (expression, _LITERAL_QUOTIENT.sub(_fold_quotient, expression))
    )
    span = None
    if (
        question_kind != "COMPUTE"
        and provenance.origin == "USER_PROMPT"
        and _CLAIM.search(quote) is not None
        and set(provenance.thresholds) <= quote_numbers
        and numbers_grounded
    ):
        prompt_number_spans = {match.span() for match in _NUMBER.finditer(prompt)}
        start = prompt.find(quote)
        while start >= 0:
            if all((start + m.start(), start + m.end()) in prompt_number_spans for m in quote_matches):
                span = (start, start + len(quote))
                break
            start = prompt.find(quote, start + 1)
    grounded = span is not None
    provenance = provenance.model_copy(update={"quote": quote, "span": span})
    return {
        **obligation,
        "provenance": provenance.model_dump(mode="json"),
        "obligation_class": "HYPOTHESIS_TARGET" if grounded else "AUXILIARY",
        "prompt_quote": quote if grounded else "",
        "prompt_span": list(span) if grounded else None,
    }


def scan_quantitative_clauses(prompt: str) -> list[QuantitativeClause]:
    """Scan prompt for comparator tokens/phrases within 40 chars of a number."""
    if not prompt:
        return []
    clauses: list[QuantitativeClause] = []
    for m_cmp in _QUANT_PHRASE_RE.finditer(prompt):
        win_end = min(len(prompt), m_cmp.end() + 40)
        after = prompt[m_cmp.end():win_end]
        m_num = _NUM_TOKEN_RE.search(after)
        if m_num is not None:
            num_end = m_cmp.end() + m_num.end()
            quote_start = max(0, m_cmp.start() - 24)
            quote_end = min(len(prompt), num_end + 12)
            clauses.append(
                QuantitativeClause(
                    start=m_cmp.start(),
                    end=num_end,
                    comparator=m_cmp.group(0),
                    number_text=m_num.group(0),
                    quote=prompt[quote_start:quote_end].strip(),
                )
            )
    return clauses


OUTPUT_SYMBOL_ROLES = frozenset({
    "STATE",
    "DYNAMIC_STATE",
    "DERIVED_OBSERVABLE",
    "OBSERVABLE",
    "state",
    "output_metric",
})


def enforce_role_admissibility(
    claims: Any,
    symbol_roles: Mapping[str, str],
) -> tuple[Any, list[dict[str, Any]]]:
    """UPG-002 / anti-gaming: Out/In/Cfg role admissibility.

    Any ClaimRecord with a comparison (`relation != NONE`) whose bound symbol is an
    Output cannot be downgraded to `OPERATING_DOMAIN` or `SIMULATION_SETTING`;
    escalate it to `HYPOTHESIS` and record `ROLE_ESCALATED`.
    """
    updated = []
    ledger: list[dict[str, Any]] = []
    for rec in claims.records:
        sym = rec.symbol or rec.subject
        srole = symbol_roles.get(sym, "")
        rel_val = rec.relation.value if hasattr(rec.relation, "value") else str(rec.relation)
        role_val = rec.role.value if hasattr(rec.role, "value") else str(rec.role)
        if (
            rel_val != "NONE"
            and srole in OUTPUT_SYMBOL_ROLES
            and role_val in ("OPERATING_DOMAIN", "SIMULATION_SETTING")
        ):
            hyp_role = rec.role.__class__("HYPOTHESIS") if hasattr(rec.role, "value") else "HYPOTHESIS"
            updated.append(rec.model_copy(update={"role": hyp_role}))
            ledger.append({
                "code": "ROLE_ESCALATED",
                "claim_id": rec.id,
                "symbol": sym,
                "from_role": role_val,
                "to_role": "HYPOTHESIS",
            })
        else:
            updated.append(rec)
    return claims.model_copy(update={"records": updated}), ledger


_TRAJECTORY_FUNCTIONALS = frozenset({
    "TRAJECTORY_MAX",
    "TRAJECTORY_MIN",
    "TRAJECTORY_PEAK_ABS",
    "TRAJECTORY_PERIOD",
    "TRAJECTORY_INTEGRAL",
    "TRAJECTORY_FIRST_TIME",
})
_TEMPORAL_SCOPE = re.compile(
    r"\b(?:always|ever|never|peaks?|peak[- ]to[- ]peak|windows?|"
    r"remains?|stays?|for all t|for every t|at every (?:time|step)|during|"
    r"throughout|at any time|at all times|over (?:the |a )?(?:time |entire )?(?:window|trajectory|horizon))\b",
    re.I,
)
_CLAUSE_BREAK = re.compile(r"(?<!\d)\.(?=\s|$)|\.(?=\s+[A-Z]|\s*$)|[;!?\n]")


def _uses_trajectory_functional(expression: str, reductions: Mapping[str, str]) -> bool:
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return False
    targets = {name for name, reduction in reductions.items() if reduction in _TRAJECTORY_FUNCTIONALS}
    comparisons = [node for node in ast.walk(tree) if isinstance(node, ast.Compare)]
    return bool(comparisons) and all(
        all(
            any(isinstance(operand, ast.Name) and operand.id in targets for operand in (lhs, rhs))
            for lhs, rhs in zip([cmp.left, *cmp.comparators], cmp.comparators)
        )
        for cmp in comparisons
    )


def check_bound_temporal_scope(prompt: str, obligations: Any, temporal_reductions: Mapping[str, str]) -> list[dict[str, Any]]:
    """Apply the temporal-scope check to already grounded, verbatim obligations."""
    prompt = unicodedata.normalize("NFC", prompt)
    breaks = list(_CLAUSE_BREAK.finditer(prompt))
    diagnostics: list[dict[str, Any]] = []
    for ob in obligations:
        if ob.get("obligation_class") != "HYPOTHESIS_TARGET" or not ob.get("prompt_span"):
            continue
        start, end = ob["prompt_span"]
        left = max((match.end() for match in breaks if match.end() <= start), default=0)
        right = min((match.start() for match in breaks if match.start() >= end), default=len(prompt))
        if _TEMPORAL_SCOPE.search(prompt[left:right]) and not _uses_trajectory_functional(
            ob["expression"], temporal_reductions
        ):
            diagnostics.append({
                "code": "CLAIM_TEMPORAL_SCOPE_UNBOUND",
                "claim_id": ob.get("id"),
                "message": "Temporal claim requires a trajectory functional, not a final-value expression.",
            })
    return diagnostics
