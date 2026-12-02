"""Pure piecewise-forcing schema, grid alignment, and segment merging (layer 1: ir)."""
from __future__ import annotations

from fractions import Fraction
import math
from math import ceil, gcd, lcm
from pydantic import BaseModel, ConfigDict, model_validator


class ForcingSegment(BaseModel):
    """Exact-rational time segment for piecewise-constant time forcing (UPG-006 / NF-04)."""

    model_config = ConfigDict(extra="forbid")
    t_start: str
    t_end: str
    values: dict[str, str]


class ForcingSchedule(BaseModel):
    """Contiguous, ordered time-forcing schedule covering the integration horizon."""

    model_config = ConfigDict(extra="forbid")
    symbols: tuple[str, ...]
    segments: tuple[ForcingSegment, ...]

    @model_validator(mode="after")
    def validate_segments(self):
        names = set(self.symbols)
        if not names or len(names) != len(self.symbols) or not self.segments:
            raise ValueError("forcing schedule requires unique symbols and nonempty segments")
        end = None
        for segment in self.segments:
            start, stop = Fraction(segment.t_start), Fraction(segment.t_end)
            if (end is not None and start != end) or start >= stop or set(segment.values) != names:
                raise ValueError("forcing segments must be contiguous and bind every forcing symbol")
            for value in segment.values.values():
                if not math.isfinite(float(Fraction(value))):
                    raise ValueError("forcing values must be finite")
            end = stop
        return self


def aligned_steps(schedule, minimum_steps: int, *, budget: int) -> int:
    durations = [Fraction(s.t_end) - Fraction(s.t_start) for s in schedule.segments]
    denominator = lcm(*(d.denominator for d in durations))
    ticks = [int(d * denominator) for d in durations]
    quantum = gcd(*ticks)
    base = 2 * sum(ticks) // quantum
    steps = base * ceil(Fraction(minimum_steps, base))
    if steps > budget:
        raise ValueError(f"SEGMENT_GRID_UNALIGNED: requires {steps} steps, budget is {budget}")
    return steps


def forcing_grid(schedule, slots, dt, steps):
    start = Fraction(schedule.segments[0].t_start)
    horizon = Fraction(schedule.segments[-1].t_end) - start
    if abs(float(horizon) - dt * steps) > 1e-12 * float(horizon):
        raise ValueError("SEGMENT_GRID_UNALIGNED: execution horizon differs from forcing schedule")
    for segment in schedule.segments:
        count = (Fraction(segment.t_end) - Fraction(segment.t_start)) * steps / horizon
        if count.denominator != 1 or count <= 0:
            raise ValueError(f"SEGMENT_GRID_UNALIGNED: {count} steps in [{segment.t_start}, {segment.t_end}]")
        yield int(count), {slots[symbol]: float(Fraction(value)) for symbol, value in segment.values.items()}


def apply_forcing(initial, values):
    state = list(initial)
    for slot, value in values.items():
        state[slot] = value
    return state


def merge_segment_result(previous, current):
    if not current.get("finite") or previous is None:
        return current
    merged = dict(current)
    for key, combine in (("trace_min", min), ("trace_max", max)):
        if key in previous and key in current:
            merged[key] = [combine(a, b) for a, b in zip(previous[key], current[key])]
    merged["trace_values"] = [*(previous.get("trace_values") or ()), *(current.get("trace_values") or ())]
    for key in ("steps", "execution_time_ms"):
        if key in previous and key in current:
            merged[key] = previous[key] + current[key]
    if previous.get("fallback"):
        merged["fallback"] = previous["fallback"]
    if "diag" in previous and "diag" in current:
        old_diag, new_diag = previous["diag"], current["diag"]
        merged["diag"] = [a + b if i < 5 else max(a, b) if i == 5 else b
                          for i, (a, b) in enumerate(zip(old_diag, new_diag))]
    return merged
