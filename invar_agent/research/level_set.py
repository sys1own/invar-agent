"""Inverse threshold / level-set boundary search.

`certify_level_set` decides a search from enclosures over parameter boxes: it covers the range from
the end the search starts at and excludes every box that provably misses the condition, so "smallest"
or "largest" needs neither monotonicity nor continuity. `search_level_set` is the sampling scan used
where nothing can be enclosed; it locates crossings and proves nothing about points it did not visit.
`cover_domain` decides the sign of a claim margin over a whole box of constants the same way.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import time
from typing import Any, Callable, Container, Literal, Mapping

# What a box or point proves about the condition; `REFUSED` means no box of this model can be judged.
Truth = Literal["TRUE", "FALSE", "UNKNOWN", "REFUSED"]
_NARROWEST = 1e-6  # of the range: an undecided box this narrow is not split further
_RESOLUTION = 1e-3  # of the range: a wider bracket is reported but not certified
_CROSSING_SAMPLES = 8


class _Spent(Exception):
    pass


@dataclass(frozen=True)
class BoundaryCover:
    """`excluded` holds closed boxes, walked from the starting end up to `excluded_to`, that provably
    miss the condition. `satisfied` is a point that provably meets it."""

    status: Literal["BOUNDARY_CERTIFIED", "SATISFIED_AT_RANGE_END", "NOT_SATISFIABLE_IN_RANGE",
                    "BOUNDARY_MINIMALITY_NOT_CERTIFIED", "BOUNDARY_NOT_CERTIFIED"]
    excluded_to: float
    excluded: tuple[tuple[float, float], ...]
    calls: int
    reason: str = ""
    satisfied: tuple[float, Any] | None = None
    unsatisfied: tuple[float, Any] | None = None
    crossing: tuple[float, float] | None = None


def certify_level_set(
    enclose: Callable[[float, float], Any], judge: Callable[[Any], Truth], *, p_min: float, p_max: float,
    want: Literal["min", "max"], continuous: bool, max_calls: int = 600, deadline_s: float = 60.0,
) -> BoundaryCover:
    """Bracket the first parameter, seen from `p_min` (`want="min"`) or `p_max`, that meets the condition.

    `enclose(a, b)` bounds the quantity for every parameter in `[a, b]` (`a == b` for a point) and
    `judge` reads from it what holds on all of them. `continuous` says that the quantity depends
    continuously on the parameter wherever it is enclosed."""
    if not (math.isfinite(p_min) and math.isfinite(p_max) and p_max > p_min):
        raise ValueError(f"Invalid level-set parameter domain [{p_min}, {p_max}]")
    span = p_max - p_min
    narrow = max(1e-15 * max(1.0, abs(p_min), abs(p_max)), _NARROWEST * span)
    start, end, sign = (p_min, p_max, 1.0) if want == "min" else (p_max, p_min, -1.0)
    began = time.monotonic()
    calls = 0
    points: dict[float, tuple[Truth, Any]] = {}
    excluded: list[tuple[float, float]] = []
    cursor = start  # everything from `start` to here is proven to miss the condition

    def ask(near: float, far: float, share: float = 1.0) -> tuple[Truth, Any]:
        nonlocal calls
        if calls >= share * max_calls or time.monotonic() - began >= share * deadline_s:
            raise _Spent
        calls += 1
        answer = enclose(min(near, far), max(near, far))
        truth = judge(answer)
        if near == far:
            points[near] = (truth, answer)
        return truth, answer

    def done(status: str, reason: str = "", **found: Any) -> BoundaryCover:
        if cursor != start and cursor not in points:
            try:
                ask(cursor, cursor, 1.25)  # the enclosure at the excluded end, for the record
            except _Spent:
                pass
        if cursor != start and points.get(cursor, ("",))[0] == "TRUE":
            status, reason, found = "BOUNDARY_NOT_CERTIFIED", "ENCLOSURE_INCONSISTENT", {}
        if cursor in points:
            found.setdefault("unsatisfied", (cursor, points[cursor][1]))
        return BoundaryCover(status, cursor, tuple(excluded), calls, reason, **found)

    stack = [(start, end)]  # (near, far) as seen from `start`; the nearest box is on top
    stuck = ""
    try:
        while stack:
            near, far = stack.pop()
            truth, answer = ask(near, far, 0.75)  # the rest is kept for finding a satisfying point
            if truth == "REFUSED":
                return done("BOUNDARY_NOT_CERTIFIED", answer.status)
            if truth == "FALSE":
                excluded.append((near, far))
                cursor = far
                continue
            if truth == "TRUE":  # a neighbour excluded before this box would share a point with it
                if near != start:
                    return done("BOUNDARY_NOT_CERTIFIED", "ENCLOSURE_INCONSISTENT")
                return done("SATISFIED_AT_RANGE_END", satisfied=(start, ask(start, start, 1.25)[1]))
            middle = near + 0.5 * (far - near)
            if abs(far - near) > narrow and middle not in (near, far):
                stack += [(middle, far), (near, middle)]
                continue
            stuck = "MARGIN_WITHIN_ENCLOSURE" if answer.status == "ENCLOSED" else answer.status
            break
        else:
            return done("NOT_SATISFIABLE_IN_RANGE")
    except _Spent:
        stuck = "BUDGET_EXHAUSTED"

    satisfied: tuple[float, Any] | None = None
    try:
        if cursor == start:
            truth, answer = ask(start, start)
            if truth == "TRUE":
                return done("SATISFIED_AT_RANGE_END", satisfied=(start, answer))
        distance, below = narrow, cursor
        while True:
            probe = cursor + sign * distance
            if sign * (probe - end) >= 0:
                probe = end
            truth, answer = ask(probe, probe)
            if truth == "TRUE":
                satisfied = (probe, answer)
                break
            below, distance = probe, 2 * distance
            if probe == end:
                break
        while satisfied is not None and abs(satisfied[0] - below) > narrow:
            middle = below + 0.5 * (satisfied[0] - below)
            if middle in (below, satisfied[0]):
                break
            truth, answer = ask(middle, middle)
            if truth == "TRUE":
                satisfied = (middle, answer)
            else:
                below = middle
    except _Spent:
        pass
    anchored = cursor != start or points.get(start, ("",))[0] == "FALSE"
    if satisfied is not None and anchored:
        if abs(satisfied[0] - cursor) <= _RESOLUTION * span:
            return done("BOUNDARY_CERTIFIED", satisfied=satisfied)
        stuck = f"BRACKET_WIDER_THAN_RESOLUTION:{stuck}"

    if continuous:  # a boundary between two certified opposite points, without a claim that it is the first
        try:
            for k in range(_CROSSING_SAMPLES + 1):
                sample = end if k == _CROSSING_SAMPLES else start + (end - start) * k / _CROSSING_SAMPLES
                if sample not in points:
                    ask(sample, sample)
            ordered = sorted((p for p, (t, _) in points.items() if t in ("TRUE", "FALSE")), key=lambda p: sign * p)
            pair = next(((a, b) for a, b in zip(ordered, ordered[1:])
                         if points[a][0] == "FALSE" and points[b][0] == "TRUE"), None)
            if pair is not None:
                low, high = pair
                while abs(high - low) > narrow:
                    middle = low + 0.5 * (high - low)
                    truth = ask(middle, middle)[0] if middle not in (low, high) else "UNKNOWN"
                    if truth not in ("TRUE", "FALSE"):
                        break
                    low, high = (middle, high) if truth == "FALSE" else (low, middle)
                over = ask(low, high)[1]  # the quantity exists on the whole box
                if over.status == "ENCLOSED" and abs(high - low) <= _RESOLUTION * span:
                    return done("BOUNDARY_MINIMALITY_NOT_CERTIFIED", stuck, crossing=(low, high), satisfied=satisfied)
        except _Spent:
            pass
    return done("BOUNDARY_NOT_CERTIFIED", stuck, satisfied=satisfied)


@dataclass(frozen=True)
class DomainCover:
    """`COMPLETE`: every leaf box has a margin of the asked sign. `OPPOSITE`: `witness` is a point of a box
    whose margin has the other sign. Anything else is undecided."""

    status: Literal["COMPLETE", "OPPOSITE", "UNDECIDED"]
    leaves: tuple[tuple[dict[str, tuple[float, float]], float, float], ...]
    calls: int
    reason: str = ""
    witness: dict[str, float] | None = None


def cover_domain(
    enclose: Callable[[dict[str, tuple[float, float]]], Any], domain: Mapping[str, tuple[float, float]], sign: int,
    *, refused: Container[str] = (), max_calls: int = 256, deadline_s: float = 60.0,
) -> DomainCover:
    """Prove `sign * margin > 0` on all of `domain` by splitting it, or find a part where it is negative.

    `enclose(box)` bounds the margin for every point of the box; an unbounded or declined box is split,
    never discarded. A box too narrow to split stays open while the rest is searched for a negative part."""
    queue = deque([dict(domain)])  # widest first, so a violation is met well inside the part it fills
    leaves: list[tuple[dict[str, tuple[float, float]], float, float]] = []
    began, calls, stuck = time.monotonic(), 0, ""
    while queue:
        if calls >= max_calls or time.monotonic() - began >= deadline_s:
            return DomainCover("UNDECIDED", tuple(leaves), calls, stuck or "BUDGET_EXHAUSTED")
        box = queue.popleft()
        answer = enclose(box)
        calls += 1
        if answer.status in refused:
            return DomainCover("UNDECIDED", tuple(leaves), calls, answer.status)
        if answer.lo is not None:
            lowest, highest = (answer.lo, answer.hi) if sign > 0 else (-answer.hi, -answer.lo)
            if lowest > 0.0 or highest < 0.0:
                leaves.append((box, answer.lo, answer.hi))
                if lowest > 0.0:
                    continue
                return DomainCover("OPPOSITE", tuple(leaves), calls,
                                   witness={n: a + 0.5 * (b - a) for n, (a, b) in box.items()})
        widths = {n: (b - a) / (domain[n][1] - domain[n][0]) for n, (a, b) in box.items() if domain[n][1] > domain[n][0]}
        name = max(widths, key=lambda n: widths[n], default=None)
        if name is None or widths[name] <= _NARROWEST:
            stuck = "MARGIN_WITHIN_ENCLOSURE" if answer.lo is not None else answer.status
            continue
        a, b = box[name]
        middle = a + 0.5 * (b - a)
        queue.extend(({**box, name: (a, middle)}, {**box, name: (middle, b)}))
    return DomainCover("UNDECIDED" if stuck else "COMPLETE", tuple(leaves), calls, stuck)


@dataclass(frozen=True)
class EvalPoint:
    p: float; value: float; eps: float; margin: float; sign: int; n_pairs: int = 0


@dataclass(frozen=True)
class LevelSetResult:
    status: Literal["CERTIFIED", "BOUNDARY_NOT_IN_DOMAIN", "VERIFIED_EVERYWHERE", "VERIFIED_NOWHERE", "INCONCLUSIVE_UNVERIFIED"]
    want: Literal["min", "max"]
    p_lo: float | None; p_hi: float | None; p_star: float | None
    all_brackets: tuple[tuple[float, float], ...]
    evaluations: int
    left_eval: EvalPoint | None = None
    right_eval: EvalPoint | None = None
    failure_reason: str | None = None


def _signed_margin(value: float, threshold: float, comparator: str) -> float:
    return (value - threshold) if comparator in (">", ">=") else (threshold - value)


def _point_sign(margin: float, eps: float) -> int:
    return 1 if margin - eps > 0.0 else (-1 if margin + eps < 0.0 else 0)


def search_level_set(
    eval_fn: Callable[..., tuple[float, float]], *, p_min: float, p_max: float, comparator: str,
    threshold: float, want: Literal["min", "max"] = "min", tol_rel: float = 1e-6, max_evals: int = 200,
    is_mc: bool = False, user_samples: int = 0, interval_proof_fn: Callable[[float, float], str | None] | None = None,
) -> LevelSetResult:
    """Locate min or max parameter satisfying `F(p) <cmp> tau` with guaranteed containment."""
    if not (math.isfinite(p_min) and math.isfinite(p_max) and p_max > p_min):
        raise ValueError(f"Invalid level-set parameter domain [{p_min}, {p_max}]")
    span = p_max - p_min
    eps_p = max(1e-15 * max(1.0, abs(p_min), abs(p_max)), float(tol_rel) * span)
    evals = 0

    def _evaluate(p: float, *, adaptive_mc: bool = False) -> EvalPoint:
        nonlocal evals
        n_pairs = max(int(user_samples), 4000) if is_mc else 0
        evals += 1
        val, eps = eval_fn(p, n_pairs) if is_mc else eval_fn(p)
        marg = _signed_margin(val, threshold, comparator)
        sgn = _point_sign(marg, eps)
        while is_mc and adaptive_mc and sgn == 0 and n_pairs < 65536 and evals < max_evals:
            n_pairs = min(65536, n_pairs * 4); evals += 1
            val, eps = eval_fn(p, n_pairs)
            marg = _signed_margin(val, threshold, comparator)
            sgn = _point_sign(marg, eps)
        return EvalPoint(p, val, eps, marg, sgn, n_pairs)

    scan = [_evaluate(p_min + k * span / 32.0, adaptive_mc=False) for k in range(33)]
    end_idx = 0 if want == "min" else -1
    if is_mc and scan[end_idx].sign == 0 and evals < max_evals:
        scan[end_idx] = _evaluate(scan[end_idx].p, adaptive_mc=True)
    det = [pt for pt in scan if pt.sign != 0]
    brackets = [(det[i], det[i + 1]) for i in range(len(det) - 1) if det[i].sign != det[i + 1].sign]
    raw_brackets = [(a.p, b.p) for a, b in brackets]

    if want == "min" and scan[0].sign == 1:
        return LevelSetResult("BOUNDARY_NOT_IN_DOMAIN", want, p_min, p_min, p_min, tuple(raw_brackets), evals, scan[0], scan[0])
    if want == "max" and scan[-1].sign == 1:
        return LevelSetResult("BOUNDARY_NOT_IN_DOMAIN", want, p_max, p_max, p_max, tuple(raw_brackets), evals, scan[-1], scan[-1])
    if want == "min" and scan[0].sign == 0 and det and det[0].sign == 1 and not any(a.sign == -1 and b.sign == 1 for a, b in brackets):
        return LevelSetResult("INCONCLUSIVE_UNVERIFIED", want, p_min, det[0].p, 0.5 * (p_min + det[0].p), tuple(raw_brackets), evals, scan[0], det[0], "ENDPOINT_INDETERMINATE")
    if want == "max" and scan[-1].sign == 0 and det and det[-1].sign == 1 and not any(a.sign == 1 and b.sign == -1 for a, b in brackets):
        return LevelSetResult("INCONCLUSIVE_UNVERIFIED", want, det[-1].p, p_max, 0.5 * (det[-1].p + p_max), tuple(raw_brackets), evals, det[-1], scan[-1], "ENDPOINT_INDETERMINATE")

    if not brackets:
        proof = interval_proof_fn(p_min, p_max) if interval_proof_fn is not None else None
        if proof in ("EVERYWHERE", "NOWHERE"):
            return LevelSetResult("VERIFIED_EVERYWHERE" if proof == "EVERYWHERE" else "VERIFIED_NOWHERE", want, None, None, None, (), evals, scan[0], scan[-1])
        return LevelSetResult("INCONCLUSIVE_UNVERIFIED", want, None, None, None, (), evals, scan[0], scan[-1], "NO_SIGN_CHANGE_AT_SCAN_RESOLUTION")

    if want == "min":
        t_idx = next((i for i, (a, b) in enumerate(brackets) if a.sign == -1 and b.sign == 1), 0)
    else:
        t_idx = next((len(brackets) - 1 - i for i, (a, b) in enumerate(reversed(brackets)) if a.sign == 1 and b.sign == -1), len(brackets) - 1)
    a_ev, b_ev = brackets[t_idx]

    def _updated_brackets() -> tuple[tuple[float, float], ...]:
        out = list(raw_brackets); out[t_idx] = (a_ev.p, b_ev.p); return tuple(out)

    while (b_ev.p - a_ev.p) > eps_p:
        if evals >= max_evals:
            return LevelSetResult("INCONCLUSIVE_UNVERIFIED", want, a_ev.p, b_ev.p, 0.5 * (a_ev.p + b_ev.p), _updated_brackets(), evals, a_ev, b_ev, "BUDGET_EXHAUSTED")
        progressed = False
        for frac in (0.5, 0.25, 0.75):
            if evals >= max_evals:
                break
            mid_p = a_ev.p + frac * (b_ev.p - a_ev.p)
            if not (a_ev.p < mid_p < b_ev.p):
                continue
            pt = _evaluate(mid_p, adaptive_mc=is_mc)
            if pt.sign == a_ev.sign:
                a_ev, progressed = pt, True; break
            if pt.sign == b_ev.sign:
                b_ev, progressed = pt, True; break
        if not progressed:
            if evals >= max_evals:
                return LevelSetResult("INCONCLUSIVE_UNVERIFIED", want, a_ev.p, b_ev.p, 0.5 * (a_ev.p + b_ev.p), _updated_brackets(), evals, a_ev, b_ev, "BUDGET_EXHAUSTED")
            return LevelSetResult("CERTIFIED", want, a_ev.p, b_ev.p, 0.5 * (a_ev.p + b_ev.p), _updated_brackets(), evals, a_ev, b_ev)

    return LevelSetResult("CERTIFIED", want, a_ev.p, b_ev.p, 0.5 * (a_ev.p + b_ev.p), _updated_brackets(), evals, a_ev, b_ev)
