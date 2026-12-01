"""Backward-compatible re-export of forcing helpers moved to `invar_agent.ir.forcing`."""
from __future__ import annotations

from invar_agent.ir.forcing import (
    aligned_steps,
    apply_forcing,
    forcing_grid,
    merge_segment_result,
)

__all__ = [
    "aligned_steps",
    "apply_forcing",
    "forcing_grid",
    "merge_segment_result",
]
