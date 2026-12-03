"""Inverse threshold / level-set boundary search (Pillar 2: fail-closed bracket certifier)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Literal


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
