"""ARCH-002 Claim Ledger & Fidelity Gate (BUG-005, BUG-006, BUG-024, BUG-026).

Deterministically extracts span-anchored numeric literals, units, intervals,
comparators, and time durations from the user's natural-language prompt so:
1. User-fixed values (e.g. `T_hot = 600 K`, `gamma = 0.1/day`) are pinned to
   immutable point domains `[v, v]` and never widened by the LLM (BUG-026).
2. Tautological obligations entailed by guards/environment alone (e.g. replacing
   a 4 K tipping claim with mass conservation) are rejected as `TAUTOLOGICAL_TARGET`
   (BUG-005).
3. Missing or weakened thresholds are flagged as `CLAIM_UNCOVERED` / `CLAIM_WEAKENED`.
4. SI time horizons match explicit user durations or span >= 10x the slowest
   characteristic timescale (`1 / min_rate`) so unit-rescaled models (e.g. SIR in
   seconds) always cover the true peak (BUG-006).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from invar_agent.ir.units import parse_unit


TIME_UNIT_TO_SECONDS: Dict[str, float] = {
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "ms": 1e-3,
    "us": 1e-6,
    "ns": 1e-9,
    "min": 60.0,
    "mins": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "hrs": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
    "d": 86400.0,
    "day": 86400.0,
    "days": 86400.0,
    "wk": 7.0 * 86400.0,
    "week": 7.0 * 86400.0,
    "weeks": 7.0 * 86400.0,
    "mo": 2629746.0,
    "month": 2629746.0,
    "months": 2629746.0,
    "quarter": 7889238.0,
    "quarters": 7889238.0,
    "yr": 365.25 * 86400.0,
    "yrs": 365.25 * 86400.0,
    "year": 365.25 * 86400.0,
    "years": 365.25 * 86400.0,
}


@dataclass(frozen=True)
class PinnedLiteral:
    symbol: str
    value: float
    raw_unit: str
    si_value: float
    span: Tuple[int, int]


@dataclass(frozen=True)
class ClaimClause:
    raw_text: str
    comparator: str  # "<=", ">=", "<", ">", "=="
    threshold: float
    symbol_hint: Optional[str]
    span: Tuple[int, int]


@dataclass(frozen=True)
class ClaimFidelityViolation:
    code: str  # "TAUTOLOGICAL_TARGET" | "CLAIM_UNCOVERED" | "CLAIM_WEAKENED" | "HORIZON_INSUFFICIENT"
    message: str
    detail: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ClaimLedger:
    prompt: str
    pinned_literals: List[PinnedLiteral] = field(default_factory=list)
    intervals: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    claim_clauses: List[ClaimClause] = field(default_factory=list)
    ranges: Dict[str, Tuple[float, float]] = field(default_factory=dict)  # `lo < x <= hi`; binds inputs only
    duration_si_s: Optional[float] = None
    duration_raw: Optional[str] = None


_NUM_RE = r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"

_INTERVAL_RE = re.compile(
    rf"\b([A-Za-z][A-Za-z0-9_]{{0,24}})\s*(?:in|∈)\s*\[\s*({_NUM_RE})\s*,\s*({_NUM_RE})\s*\]"
)
_PROSE_INTERVAL_RE = re.compile(
    rf"\b([A-Za-z][A-Za-z0-9_]{{0,24}})\s+(?:between\s+({_NUM_RE})\s+and\s+({_NUM_RE})|"
    rf"from\s+({_NUM_RE})\s+to\s+({_NUM_RE}))\b"
)

# The unit written after a range, compound ones included (`m/s`, `m per s`, `mol m^-3`).
_UNIT_ATOM = r"[A-Za-z°µμ]+(?:\^?-?\d+|⁻?[¹²³])?"
_TRAILING_UNIT_RE = re.compile(
    rf"[ \t]*({_UNIT_ATOM}(?:(?:\s*[/*·]\s*|\s+per\s+){_UNIT_ATOM}|\s+[A-Za-z]+\^-\d+)*)"
)
_TIME_DIM = parse_unit("s").dim

_CHAINED_RANGE_RE = re.compile(rf"({_NUM_RE})\s*(<=|<)\s*([A-Za-z][A-Za-z0-9_]{{0,24}})\s*(<=|<)\s*({_NUM_RE})")

_PINNED_ASSIGN_RE = re.compile(
    rf"\b([A-Za-z][A-Za-z0-9_]{{0,24}})\s*=\s*({_NUM_RE})\s*(?:/\s*(day|days|hr|hour|hours|min|s|sec|yr|year|years)\b|(K|kg|m|s|W|J|Pa|Hz|V|mV|mol|F/m\^?2|W/\(m\^?2\*?K\)|GtC|%))?"
)

_UNIT_CHAIN_RE = re.compile(
    rf"\s*(?:(?!(?:and|or|with|at|for|if|then|where|over|to)\b)[A-Za-z][A-Za-z]*\s+){{1,3}}?=\s*{_NUM_RE}"
)

_CLAIM_CMP_RE = re.compile(
    rf"\b([A-Za-z][A-Za-z0-9_]{{0,24}})\s*(<=|>=|<|>)\s*({_NUM_RE})\s*(%|K|W|nW|mV|V)?"
)

_EXPLICIT_CLAIM_PREFIX_RE = re.compile(
    r"\b(?:claim|hypothesis)\s*(?:is(?:\s+that)?\s+|:\s*)$",
    re.I,
)
_BOUNDARY_TARGET_RE = re.compile(
    rf"\b(?:find|determine|identify)\s+(?:the\s+)?[\w -]+?"
    rf"\s+at\s+which\s+\w+(?:\(\s*{_NUM_RE}\s*\))?\s*"
    rf"(?:==?|equals\s+|reaches\s+)\s*{_NUM_RE}",
    re.I,
)
_PCT_CLAIM_RE = re.compile(
    rf"\b(?:at\s+least|exceed\w*|>=?|above|greater\s+than|reach\w*|achieve\w*)\s+({_NUM_RE})\s*%",
    re.I,
)

_DURATION_RE = re.compile(
    rf"\b(?:over|for|during|up\s+to|horizon\s*(?:of|=)?|t\s*(?:in|from\s+0\s+to|<=|=)\s*(?:\[0\s*,\s*)?)?\s*({_NUM_RE})\s*(seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|years?|yrs?|s|ms)\b",
    re.I,
)


def _convert_rate_or_unit(value: float, rate_unit: Optional[str], unit: Optional[str]) -> Tuple[float, str]:
    if rate_unit:
        scale = TIME_UNIT_TO_SECONDS.get(rate_unit.lower(), 1.0)
        return (value / scale, f"1/{rate_unit}")
    if unit == "%":
        return (value / 100.0, "%")
    if unit == "mV":
        return (value * 1e-3, "V")
    return (value, unit or "")


def _is_window(text: str, end: int, dim: Any, clock_dims: set) -> bool:
    """A range of a `dim` quantity written in a duration or independent-variable unit says where to look."""
    match = _TRAILING_UNIT_RE.match(text, end)
    if dim is None or not match or match[1].split()[0] in ("am", "as"):  # words that also spell attounits
        return False
    try:
        unit = parse_unit(match[1]).dim
    except (ValueError, ArithmeticError):
        return False
    return any(unit) and unit != dim and unit in clock_dims | {_TIME_DIM}


_SENTENCE_TAIL_RE = re.compile(r"[^.;?!\n]*(?:\.\d[^.;?!\n]*)*")
_SPREAD_PM_RE = re.compile(rf"(?:\+\s*/\s*-|\+-|±|plus\s+or\s+minus)\s*({_NUM_RE})\s*(%|percent)?", re.I)
_SPREAD_PCT_RE = re.compile(rf"({_NUM_RE})\s*(?:%|percent)\s*(?:higher|lower|more|less|up|down|above|below|either\s+way)", re.I)
_SPREAD_FACTOR_RE = re.compile(rf"factor\s+of\s+({_NUM_RE})", re.I)
_SPREAD_PAIR_RE = re.compile(
    rf"(?:\[\s*({_NUM_RE})\s*,\s*({_NUM_RE})\s*\]|(?:between\s+)?({_NUM_RE})\s+(?:and|to)\s+({_NUM_RE}))", re.I)
_SPREAD_CUE_RE = re.compile(r"\b(?:vari(?:es|ed)|vary|rang(?:es|ing|e)|anywhere|somewhere|between|uncertain|spans?|lies|stays|within)\b", re.I)


def _stated_spreads(text: str) -> dict[str, tuple[float, float]]:
    """A value written with a spread in the same sentence (`k = 0.5 +/- 20%`, `k = 0.5 ... ranges over [0.1, 0.9]`, `k = 0.5,
    uncertain by a factor of 5`) is an interval, not a pin. The nominal value must lie inside a stated pair, which keeps
    a time span ("over 5 to 10 days") from being read as the range of a parameter."""
    found: dict[str, tuple[float, float]] = {}
    assigns = list(_PINNED_ASSIGN_RE.finditer(text))
    for index, match in enumerate(assigns):
        name = match.group(1)
        try:
            value = float(match.group(2))
        except ValueError:
            continue
        # The spread belongs to the nearest assignment before it, so the clause ends where the next assignment starts.
        stop = assigns[index + 1].start() if index + 1 < len(assigns) else len(text)
        tail = _SENTENCE_TAIL_RE.match(text, match.end()).group(0)[:max(0, stop - match.end())]
        bounds: tuple[float, float] | None = None
        pm = _SPREAD_PM_RE.search(tail)
        pct = _SPREAD_PCT_RE.search(tail)
        factor = _SPREAD_FACTOR_RE.search(tail)
        if pm:
            half = float(pm.group(1)) * (abs(value) / 100.0 if pm.group(2) else 1.0)
            bounds = (value - half, value + half)
        elif pct:
            half = abs(value) * float(pct.group(1)) / 100.0
            bounds = (value - half, value + half)
        elif factor and float(factor.group(1)) > 1.0:
            f = float(factor.group(1))
            bounds = (min(value / f, value * f), max(value / f, value * f))
        elif _SPREAD_CUE_RE.search(tail):
            for pair in _SPREAD_PAIR_RE.finditer(tail):
                lo, hi = (float(x) for x in ((pair.group(1), pair.group(2)) if pair.group(1) else (pair.group(3), pair.group(4))))
                if lo < hi and lo <= value <= hi:
                    bounds = (lo, hi)
                    break
        if bounds and bounds[0] < bounds[1]:
            found.setdefault(name, bounds)
    return found


def extract_claim_ledger(prompt: str, symbols: Iterable[Any] = ()) -> ClaimLedger:
    """Deterministically extract span-anchored literals, intervals, comparators, and SI durations.

    `symbols` are the model's declarations; without them no prose range can be told from a window.
    """
    declared = {s.name: (tuple(Fraction(n, d) for n, d in s.dimension.exponents), s.role) for s in symbols}
    clock_dims = {dim for dim, role in declared.values() if role == "INDEPENDENT_VAR"}
    text = str(prompt or "")
    ledger = ClaimLedger(prompt=text)

    for m_iv in _INTERVAL_RE.finditer(text):
        sym = m_iv.group(1)
        try:
            lo, hi = float(m_iv.group(2)), float(m_iv.group(3))
            if lo < hi:
                ledger.intervals[sym] = (lo, hi)
        except ValueError:
            pass
    for match in _PROSE_INTERVAL_RE.finditer(text):
        name, lower, upper, from_value, to_value = match.groups()
        lo, hi = float(lower or from_value), float(upper or to_value)
        if _is_window(text, match.end(), declared.get(name, (None,))[0], clock_dims):
            continue
        if math.isfinite(lo) and math.isfinite(hi) and lo < hi:
            ledger.intervals.setdefault(name, (lo, hi))

    for name, bounds in _stated_spreads(text).items():
        ledger.intervals.setdefault(name, bounds)

    for m in _CHAINED_RANGE_RE.finditer(text):
        lo, hi = float(m[1]), float(m[5])
        if lo < hi:  # a strict end excludes the endpoint itself
            ledger.ranges.setdefault(m[3], (math.nextafter(lo, hi) if m[2] == "<" else lo, math.nextafter(hi, lo) if m[4] == "<" else hi))

    for m_as in _PINNED_ASSIGN_RE.finditer(text):
        sym = m_as.group(1)
        if sym in ledger.intervals or sym.lower() in {"if", "and", "or", "is", "for", "over", "at"}:
            continue
        # NF-10: Reject equation fragments preceded/followed by arithmetic operators or inside parenthesised equations
        pre = text[:m_as.start()].rstrip()
        post = text[m_as.end():].lstrip()
        if pre and pre[-1] in "+-*/^":
            continue
        if post and post[0] in "+-*/^":
            continue
        # Check if inside an unclosed parenthesis (e.g., `(u_c = 1.0 - ...)` or `f(x = 1.0)`)
        if pre.count("(") > pre.count(")") and ")" in post[:40]:
            continue
        # `M = 1.0 solar mass = 1.98847e30 kg`: `1.0` is the multiplier of a named unit, not M's value.
        if _UNIT_CHAIN_RE.match(text, m_as.end(2)):
            continue
        try:
            raw_val = float(m_as.group(2))
        except ValueError:
            continue
        si_val, unit_str = _convert_rate_or_unit(raw_val, m_as.group(3), m_as.group(4))
        ledger.pinned_literals.append(
            PinnedLiteral(
                symbol=sym,
                value=raw_val,
                raw_unit=unit_str,
                si_value=si_val,
                span=(m_as.start(), m_as.end()),
            )
        )

    for m_cmp in _CLAIM_CMP_RE.finditer(text):
        sym, op, num_s, unit = m_cmp.group(1), m_cmp.group(2), m_cmp.group(3), m_cmp.group(4)
        if sym.lower() in {
            "if", "and", "or", "for", "over", "t",
            "n_steps", "steps", "max_steps", "min_steps",
            "dt", "step_size", "atol", "rtol", "tol", "tolerance",
            "horizon", "t_end", "t_max",
        }:
            continue
        try:
            val = float(num_s)
        except ValueError:
            continue
        if unit == "%":
            val = val / 100.0
        ledger.claim_clauses.append(
            ClaimClause(
                raw_text=m_cmp.group(0),
                comparator=op,
                threshold=val,
                symbol_hint=sym,
                span=(m_cmp.start(), m_cmp.end()),
            )
        )

    for m_pct in _PCT_CLAIM_RE.finditer(text):
        try:
            val = float(m_pct.group(1)) / 100.0
        except ValueError:
            continue
        if not any(abs(c.threshold - val) < 1e-9 for c in ledger.claim_clauses):
            ledger.claim_clauses.append(
                ClaimClause(
                    raw_text=m_pct.group(0),
                    comparator=">=",
                    threshold=val,
                    symbol_hint=None,
                    span=(m_pct.start(), m_pct.end()),
                )
            )

    # Prefer an explicit duration to a time marker; multiple time markers include integration stops.
    best_dur: Optional[Tuple[int, float, str]] = None
    for m_dur in _DURATION_RE.finditer(text):
        prefix = text[m_dur.start():m_dur.start(1)].strip().lower()
        unit = m_dur.group(2).lower()
        if unit not in TIME_UNIT_TO_SECONDS:
            continue
        # Avoid matching rate denominators like "/day" or "per day"
        if m_dur.start() > 0 and text[m_dur.start() - 1] == "/":
            continue
        try:
            num = float(m_dur.group(1))
        except ValueError:
            continue
        if num <= 0:
            continue
        si_s = num * TIME_UNIT_TO_SECONDS[unit]
        priority = 2 if prefix and not re.match(r"t\s*=", prefix) else 1
        if best_dur is None or (priority, si_s) > best_dur[:2]:
            best_dur = (priority, si_s, m_dur.group(0).strip())
    if best_dur is not None:
        ledger.duration_si_s = best_dur[1]
        ledger.duration_raw = best_dur[2]

    return ledger


def boundary_target_span(prompt: str) -> tuple[int, int] | None:
    match = _BOUNDARY_TARGET_RE.search(prompt)
    return match.span() if match else None


_DESIGN_IMPERATIVE_RE = re.compile(r"(?:^|[.;:]\s+)(?:please\s+)?(?:choose|select|design|size|pick|specify|dimension)\b", re.I)


def is_design_request(prompt: str) -> bool:
    """An order to construct something, not a question whether it exists."""
    return "?" not in prompt and bool(_DESIGN_IMPERATIVE_RE.search(prompt.strip()))


def reconcile_question_kind(prompt: str, question_kind: str) -> str:
    if boundary_target_span(prompt):
        return "DESIGN"
    if question_kind != "COMPUTE":
        return question_kind
    if any(
        _EXPLICIT_CLAIM_PREFIX_RE.search(prompt[:match.start()])
        for match in _CLAIM_CMP_RE.finditer(prompt)
    ):
        return "MIXED"
    return question_kind


def user_locked_constants(ledger: ClaimLedger, symbols: Iterable[str]) -> Dict[str, float]:
    """Resolve only user-fixed scalar inputs, without consulting a candidate box."""
    pinned_by_sym: Dict[str, PinnedLiteral] = {}
    for lit in ledger.pinned_literals:
        pinned_by_sym.setdefault(lit.symbol, lit)
        pinned_by_sym.setdefault(lit.symbol.lower(), lit)

    locked = {}
    for sym in symbols:
        if sym in ledger.intervals:
            continue
        lit = pinned_by_sym.get(sym) or pinned_by_sym.get(sym.lower())
        if lit is None:
            # Also match unit-suffixed names like T_hot_K -> T_hot
            base = re.sub(r"_(?:K|s|m|kg|W|J|Pa|V|Hz|mol)$", "", sym)
            lit = pinned_by_sym.get(base) or pinned_by_sym.get(base.lower())
        if lit is None:
            continue
        locked[sym] = lit.si_value
    return locked


def pin_user_literals_in_domain(
    ledger: ClaimLedger, domain: Mapping[str, Sequence[float]],
) -> Dict[str, List[float]]:
    locked = user_locked_constants(ledger, domain)
    return {name: [locked[name], locked[name]] if name in locked else list(bounds)
            for name, bounds in domain.items()}


def _inline_static_algebraic_observables(
    expr: str,
    equations: Optional[Mapping[str, Any]],
) -> str:
    """ARCH-008: Inline algebraic observable definitions that do not depend on dynamics."""
    if not equations:
        return expr
    alg_defs: Dict[str, str] = {}
    for name, eq in equations.items():
        if isinstance(eq, Mapping):
            kind = str(eq.get("kind") or "")
            rhs = str(eq.get("expression") or "").strip()
        else:
            kind = str(getattr(eq, "kind", "") or "")
            rhs = str(getattr(eq, "expression", "") or "").strip()
        if kind == "ALGEBRAIC" and rhs:
            alg_defs[str(name)] = rhs
    if not alg_defs:
        return expr
    out = expr
    for _ in range(len(alg_defs) + 1):
        changed = False
        for name, rhs in sorted(alg_defs.items(), key=lambda kv: len(kv[0]), reverse=True):
            replaced = re.sub(rf"\b{re.escape(name)}\b", f"({rhs})", out)
            if replaced != out:
                out = replaced
                changed = True
        if not changed:
            break
    return out


def _is_symbolic_identity_tautology(expr: str) -> bool:
    """Detect algebraic/trigonometric identities (e.g. sin(x)**2 + cos(x)**2 <= 1.05) via SymPy trigsimp."""
    import ast as _ast
    import sympy as sp
    try:
        node = _ast.parse(expr, mode="eval").body
    except SyntaxError:
        return False
    if not isinstance(node, _ast.Compare) or len(node.ops) != 1:
        return False
    op = node.ops[0]
    try:
        lhs = sp.sympify(_ast.unparse(node.left))
        rhs = sp.sympify(_ast.unparse(node.comparators[0]))
        diff = sp.trigsimp(sp.simplify(lhs - rhs))
    except Exception:
        return False
    if not diff.is_number or not diff.is_real:
        return False
    val = float(diff.evalf())
    if not math.isfinite(val):
        return False
    if isinstance(op, _ast.LtE):
        return val <= 0.0
    if isinstance(op, _ast.Lt):
        return val < 0.0
    if isinstance(op, _ast.GtE):
        return val >= 0.0
    if isinstance(op, _ast.Gt):
        return val > 0.0
    if isinstance(op, _ast.Eq):
        return abs(val) <= 1e-12
    return False


def verify_claim_fidelity(
    ledger: ClaimLedger,
    obligations: Sequence[Mapping[str, Any]],
    environmental_assumptions: Sequence[str],
    domain: Mapping[str, Sequence[float]],
    *,
    equations: Optional[Mapping[str, Any]] = None,
    locked_constants: Optional[Mapping[str, float]] = None,
) -> List[ClaimFidelityViolation]:
    """Verify obligations against the prompt's ClaimLedger (ARCH-008 / BUG-012).

    1. Inlines algebraic observable definitions (without dynamics) and checks
       symbolic/trig identities before Z3, rejecting tautologies as `TAUTOLOGICAL_TARGET`.
    2. Converts solver exceptions into `NONTRIVIALITY_UNDECIDED` (never silent pass).
    3. Checks that explicit numeric claim thresholds from the prompt are covered
       by at least one HYPOTHESIS_TARGET obligation.
    """
    from .meaningfulness import _and, _parse, _variables, solve_claim_query

    violations: List[ClaimFidelityViolation] = []
    hyp_obs = [
        ob for ob in obligations
        if isinstance(ob, Mapping)
        and str(ob.get("obligation_class") or "HYPOTHESIS_TARGET") == "HYPOTHESIS_TARGET"
        and str(ob.get("expression") or "").strip()
    ]
    if not hyp_obs:
        violations.append(ClaimFidelityViolation(
            code="CLAIM_UNCOVERED",
            message="No HYPOTHESIS_TARGET obligation was emitted.",
        ))
        return violations

    box = {k: (float(v[0]), float(v[1])) for k, v in domain.items()}
    env_list = [str(e) for e in environmental_assumptions if str(e).strip()]
    for ob in hyp_obs:
        expr = str(ob["expression"]).strip()
        inlined_expr = _inline_static_algebraic_observables(expr, equations)
        if _is_symbolic_identity_tautology(inlined_expr):
            violations.append(ClaimFidelityViolation(
                code="TAUTOLOGICAL_TARGET",
                message=f"HYPOTHESIS_TARGET {expr!r} simplifies to a mathematical identity ({inlined_expr!r}).",
                detail={"obligation_id": ob.get("id"), "expression": expr, "inlined": inlined_expr},
            ))
            continue
        audit = {}
        detail = {"obligation_id": ob.get("id"), "expression": expr, "inlined": inlined_expr, "query_audit": audit}
        try:
            query = _and([*env_list, f"not ({inlined_expr})"])
            q_neg = solve_claim_query(query, box, timeout_ms=800, audit=audit)
            if q_neg.status == "UNKNOWN" and locked_constants:
                missing = _variables(_parse(query)) - box.keys()
                fixed = {name: (value, value) for name, value in locked_constants.items() if name in missing}
                if fixed:
                    fixed_audit: dict[str, Any] = {}
                    detail["locked_constant_query_audit"] = fixed_audit
                    fixed_neg = solve_claim_query(query, {**box, **fixed}, timeout_ms=800, audit=fixed_audit)
                    if fixed_neg.status == "UNSAT":
                        q_neg = fixed_neg
            if q_neg.status == "UNSAT":
                violations.append(ClaimFidelityViolation(
                    code="TAUTOLOGICAL_TARGET",
                    message=f"HYPOTHESIS_TARGET {expr!r} is already entailed by domain/environment alone (tautology).",
                    detail=detail,
                ))
            elif q_neg.status != "SAT":
                violations.append(ClaimFidelityViolation(
                    code="NONTRIVIALITY_UNDECIDED",
                    message=f"Nontriviality solver returned {q_neg.status}: {q_neg.reason}",
                    detail=detail,
                ))
        except Exception as exc:
            violations.append(ClaimFidelityViolation(
                code="NONTRIVIALITY_UNDECIDED",
                message=f"Nontriviality check raised {type(exc).__name__}: {exc}",
                detail=detail,
            ))

    # Check threshold coverage for explicit prompt claim clauses
    all_hyp_text = " ".join(str(ob.get("expression") or "") for ob in hyp_obs)
    hyp_nums = [float(x) for x in re.findall(_NUM_RE, all_hyp_text)]
    for clause in ledger.claim_clauses:
        declared = box.get(clause.symbol_hint or "", ())
        if clause.symbol_hint not in (equations or {}) and any(math.isclose(clause.threshold, edge, rel_tol=1e-9) for edge in declared):
            continue  # the stated range of an input is its domain, already part of the box
        matched = any(
            math.isclose(n, clause.threshold, rel_tol=1e-3, abs_tol=1e-6)
            for n in hyp_nums
        )
        if not matched:
            violations.append(ClaimFidelityViolation(
                code="CLAIM_UNCOVERED",
                message=f"Prompt claim threshold {clause.raw_text!r} ({clause.threshold}) is not represented in HYPOTHESIS_TARGET obligations.",
                detail={"raw_text": clause.raw_text, "threshold": clause.threshold},
            ))
    return violations


def reconcile_si_horizon(
    ledger: ClaimLedger,
    dt: float,
    steps: int,
    *,
    rate_constants_si: Sequence[float] = (),
    min_timescales: float = 10.0,
    max_steps: int = 20000,
    time_unit_scale_s: float = 1.0,
) -> Tuple[float, int]:
    """Ensure simulation horizon (in model time units) covers explicit user duration or >= 10x slowest rate timescale."""
    cur_dt = max(1e-12, float(dt))
    cur_steps = max(1, int(steps))
    cur_horizon = cur_dt * cur_steps
    scale_s = float(time_unit_scale_s) if float(time_unit_scale_s) > 0 else 1.0

    target_horizon = cur_horizon
    if ledger.duration_si_s is not None and ledger.duration_si_s > 0:
        target_horizon = ledger.duration_si_s / scale_s
    else:
        positive_rates = [abs(float(r)) for r in rate_constants_si if abs(float(r)) > 0]
        if positive_rates:
            slowest_tau = 1.0 / min(positive_rates)
            min_required = min_timescales * slowest_tau
            if target_horizon < min_required:
                target_horizon = min_required

    if math.isclose(target_horizon, cur_horizon, rel_tol=1e-3):
        return (cur_dt, cur_steps)

    # Preserve step count within safe bounds and adjust dt to hit target_horizon exactly
    new_steps = max(200, min(max_steps, cur_steps))
    new_dt = target_horizon / float(new_steps)
    return (new_dt, new_steps)
