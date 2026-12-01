"""Pure structural JSON recovery for LLM structured outputs.

Strictly performs lossless structural cleanup (markdown fence stripping,
balanced brace extraction, trailing comma removal, single missing closing brace
repair, and DeepSeek `U+0020` whitespace-only empty-response detection).
NEVER mutates mathematical expressions, numeric constants, or domain semantics.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


class EmptyWhitespaceResponseError(ValueError):
    """Raised when an LLM returns only whitespace (e.g. DeepSeek U+0020 stall)."""


@dataclass(frozen=True)
class JsonRecoveryResult:
    data: dict[str, Any]
    recovery_steps: tuple[str, ...]


_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*([\s\S]*?)```", re.MULTILINE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def is_whitespace_only_response(raw: str | None) -> bool:
    """Detect DeepSeek empty / U+0020 whitespace-only responses."""
    if raw is None:
        return True
    return len(raw.strip()) == 0


def _extract_balanced_object(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    if depth == 1:
        return text[start:] + "}"
    return None


def recover_json_object(raw: str) -> JsonRecoveryResult:
    """Parse a JSON object from raw LLM text using bounded structural recovery."""
    if is_whitespace_only_response(raw):
        raise EmptyWhitespaceResponseError(
            "LLM returned empty or whitespace-only (U+0020) response"
        )

    steps: list[str] = []
    candidate = raw.strip()

    # 1. Direct parse fast-path
    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return JsonRecoveryResult(data=parsed, recovery_steps=())
    except json.JSONDecodeError:
        pass

    # 2. Strip markdown fences if present
    fence_match = _FENCE_RE.search(candidate)
    if fence_match:
        candidate = fence_match.group(1).strip()
        steps.append("strip_markdown_fence")
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return JsonRecoveryResult(data=parsed, recovery_steps=tuple(steps))
        except json.JSONDecodeError:
            pass

    # 3. Extract first balanced JSON object (also repairs single missing closing brace)
    extracted = _extract_balanced_object(candidate)
    if extracted is not None and extracted != candidate:
        if not candidate.rstrip().endswith("}") and extracted.endswith("}"):
            steps.append("close_single_missing_brace")
        else:
            steps.append("extract_balanced_object")
        candidate = extracted
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return JsonRecoveryResult(data=parsed, recovery_steps=tuple(steps))
        except json.JSONDecodeError:
            pass

    # 4. Strip trailing commas before '}' or ']'
    cleaned = _TRAILING_COMMA_RE.sub(r"\1", candidate)
    if cleaned != candidate:
        steps.append("strip_trailing_commas")
        candidate = cleaned
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return JsonRecoveryResult(data=parsed, recovery_steps=tuple(steps))
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Unrecoverable JSON object after steps {steps}: {candidate[:240]}")


_TAGGED_BLOCK_RE = re.compile(r"<BLUEPRINT_JSON>\s*([\s\S]*?)\s*</BLUEPRINT_JSON>", re.IGNORECASE)
_VALID_JSON_ESCAPES = frozenset({'"', "\\", "/", "b", "f", "n", "r", "t", "u"})


def _escape_raw_string_issues(text: str) -> tuple[str, bool, bool]:
    """Escape raw newlines and invalid backslashes inside JSON string literals only."""
    out: list[str] = []
    in_str = False
    fixed_nl = False
    fixed_bs = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if not in_str:
            out.append(ch)
            if ch == '"':
                in_str = True
            i += 1
            continue
        if ch == '"':
            out.append(ch)
            in_str = False
            i += 1
            continue
        if ch == "\n":
            out.append("\\n")
            fixed_nl = True
            i += 1
            continue
        if ch == "\r":
            out.append("\\r")
            fixed_nl = True
            i += 1
            continue
        if ch == "\\":
            if i + 1 < n and text[i + 1] in _VALID_JSON_ESCAPES:
                out.append(ch)
                out.append(text[i + 1])
                i += 2
            else:
                out.append("\\\\")
                fixed_bs = True
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out), fixed_nl, fixed_bs


def _coerce_by_schema(obj: Any, schema: dict[str, Any] | None, steps: list[str]) -> Any:
    """Wrap scalar into 1-item list where schema wants array; restore int for integer fields (e.g. grid_points)."""
    if not isinstance(schema, dict):
        return obj
    stype = schema.get("type")
    if stype == "integer":
        if isinstance(obj, str) and re.fullmatch(r"[+\-]?\d+", obj.strip()):
            return int(obj.strip())
        return obj
    if stype == "number":
        if isinstance(obj, str):
            try:
                return float(obj)
            except ValueError:
                return obj
        return obj
    if stype == "array":
        if not isinstance(obj, list):
            steps.append("wrap_scalar_to_list")
            obj = [obj]
        item_schema = schema.get("items")
        return [_coerce_by_schema(x, item_schema, steps) for x in obj]
    if stype == "object" and isinstance(obj, dict):
        props = schema.get("properties") or {}
        return {
            k: _coerce_by_schema(v, props.get(k), steps) if k in props else v
            for k, v in obj.items()
        }
    return obj


def recover_json_sap(raw: str, *, schema: dict[str, Any] | None = None) -> JsonRecoveryResult:
    """Tier-D SAP recovery (Section 6.2): tagged block, fences, trailing commas, escapes,
    single missing brace, literal-preserving numeric parse, scalar-to-list coercion.
    Never invents keys or edits expression text.
    """
    if is_whitespace_only_response(raw):
        raise EmptyWhitespaceResponseError("LLM returned empty or whitespace-only response")

    steps: list[str] = []
    candidate = raw.strip()

    m_tag = _TAGGED_BLOCK_RE.search(candidate)
    if m_tag:
        candidate = m_tag.group(1).strip()
        steps.append("extract_tagged_block")

    m_fence = _FENCE_RE.search(candidate)
    if m_fence:
        candidate = m_fence.group(1).strip()
        steps.append("strip_markdown_fence")

    extracted = _extract_balanced_object(candidate)
    if extracted is not None and extracted != candidate:
        if not candidate.rstrip().endswith("}") and extracted.endswith("}"):
            steps.append("close_single_missing_brace")
        else:
            steps.append("extract_balanced_object")
        candidate = extracted

    cleaned = _TRAILING_COMMA_RE.sub(r"\1", candidate)
    if cleaned != candidate:
        steps.append("strip_trailing_commas")
        candidate = cleaned

    escaped, fixed_nl, fixed_bs = _escape_raw_string_issues(candidate)
    if fixed_nl:
        steps.append("escape_raw_newlines")
    if fixed_bs:
        steps.append("escape_invalid_backslashes")
    candidate = escaped

    if schema is not None:
        parsed = json.loads(candidate, parse_int=str, parse_float=str)
        if not isinstance(parsed, dict):
            raise ValueError("Recovered JSON is not an object")
        coerced = _coerce_by_schema(parsed, schema, steps)
        return JsonRecoveryResult(data=coerced, recovery_steps=tuple(steps))

    parsed = json.loads(candidate)
    if not isinstance(parsed, dict):
        raise ValueError("Recovered JSON is not an object")
    return JsonRecoveryResult(data=parsed, recovery_steps=tuple(steps))
