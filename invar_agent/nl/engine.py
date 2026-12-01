"""`INVAR_NL_ENGINE` rollout gate resolution (Section 3.5)."""
from __future__ import annotations

import os
from typing import Literal

EngineMode = Literal["legacy", "shadow", "v2"]

DEFAULT_NL_ENGINE: EngineMode = "legacy"
VALID_NL_ENGINES: frozenset[str] = frozenset({"legacy", "shadow", "v2"})


def resolve_engine(env_value: str | None = None) -> EngineMode:
    """Resolve `INVAR_NL_ENGINE` (`legacy` | `shadow` | `v2`). Invalid values fail startup."""
    raw = os.environ.get("INVAR_NL_ENGINE") if env_value is None else env_value
    if raw is None or not raw.strip():
        return DEFAULT_NL_ENGINE
    norm = raw.strip().lower()
    if norm not in VALID_NL_ENGINES:
        raise ValueError(
            f"Invalid INVAR_NL_ENGINE={raw!r}; expected one of {sorted(VALID_NL_ENGINES)}"
        )
    return norm  # type: ignore[return-value]
