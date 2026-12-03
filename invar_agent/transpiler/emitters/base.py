"""Shared UAST expression/statement rendering helpers for polyglot emitters."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional


class EmitterError(ValueError):
    pass


def render_literal(value: Any, lang: str) -> str:
    if value is None:
        return "nullptr" if lang == "cpp" else "None"
    if value is True:
        return "true" if lang == "cpp" else "true"
    if value is False:
        return "false" if lang == "cpp" else "false"
    if isinstance(value, float):
        if math.isnan(value):
            return "NAN" if lang == "cpp" else "float('nan')"
        if math.isinf(value):
            return ("INFINITY" if value > 0 else "-INFINITY") if lang == "cpp" else repr(value)
        text = repr(value)
        if lang == "cpp" and "." not in text and "e" not in text and "E" not in text:
            text += ".0"
        return text
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"' if lang == "cpp" else repr(value)
    raise EmitterError(f"cannot render literal {value!r}")


def node_name(node: Optional[Dict[str, Any]]) -> Optional[str]:
    if isinstance(node, dict) and node.get("type") == "reference":
        return node.get("name")
    return None
