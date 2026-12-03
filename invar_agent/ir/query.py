"""Pure data models and target-grammar parser for 3-axis trajectory queries & level sets."""
from __future__ import annotations

import ast
from fractions import Fraction
import re
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from .expr_ast import Expr, parse_expr
from .state_family import _node_name

QueryOp = Literal["max", "min", "final", "peak_abs", "period", "point", "integral", "first_time"]
QueryAgg = Literal["NONE", "MEAN", "VARIANCE", "STD", "PROB"]
CmpOp = Literal[">", ">=", "<", "<="]

_COORD_TOK = r"(?:[+\-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?|[A-Za-z][A-Za-z0-9_]*)"
_PROBE_AT_RE = re.compile(rf"\b([A-Za-z][A-Za-z0-9_]*)@({_COORD_TOK}(?:\s*;\s*{_COORD_TOK})*)")
_INDEX_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_]*)\[\s*([A-Za-z0-9_;\s]+?)\s*\]")
_AGG_HEAD_RE = re.compile(r"^\s*(mean|variance|std|prob)\s*\(([\s\S]*)\)\s*$")
_CMP_OPS = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "=="}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SpatialProbe(_Strict):
    family: str
    coords: list[str]


class TrajectoryQuery(_Strict):
    output: str
    op: QueryOp
    body: str
    probes: list[SpatialProbe] = Field(default_factory=list)
    aggregator: QueryAgg = "NONE"
    t_start: str = ""
    t_end: str = ""


class LevelSetSpec(_Strict):
    parameter: str
    query_output: str
    comparator: CmpOp
    threshold: float
    want: Literal["min", "max"]


class ProbeOutOfDomainError(ValueError):
    def __init__(self, message: str, *, valid_options: Sequence[str] = (), offending_id: str = "") -> None:
        super().__init__(message)
        self.valid_options = list(valid_options)
        self.offending_id = offending_id


def resolve_rational_token(tok: str, constants: Mapping[str, str] | None = None, depth: int = 4) -> Fraction:
    s = (tok or "").strip()
    if constants and s in constants and depth > 0 and str(constants[s]).strip() not in ("", s):
        return resolve_rational_token(str(constants[s]).strip(), constants, depth - 1)
    return Fraction(s)


def _balanced_outer_call(text: str) -> tuple[QueryAgg, str]:
    s = text.strip()
    m = _AGG_HEAD_RE.fullmatch(s)
    if not m:
        return "NONE", s
    head, inner, depth = m.group(1), m.group(2), 0
    for ch in inner:
        depth += (ch == "(") - (ch == ")")
        if depth < 0:
            return "NONE", s
    return (head.upper(), inner.strip()) if depth == 0 else ("NONE", s)  # type: ignore[return-value]


def _check_expr_ast(expr_text: str, allowed: set[str]) -> Expr:
    parsed = parse_expr(expr_text, "formal")
    stack: list[Any] = [parsed]
    ok_syms = (allowed | {"pi", "e"}) if allowed else set()
    while stack:
        cur = stack.pop()
        if getattr(cur, "kind", None) == "sym" and ok_syms and cur.name not in ok_syms:
            raise ValueError(f"Undeclared identifier {cur.name!r} in functional target")
        for attr in ("arg", "lhs", "rhs", "then_expr", "else_expr", "then_branch", "else_branch"):
            if (sub := getattr(cur, attr, None)) is not None:
                stack.append(sub)
        if (seq := getattr(cur, "args", None)):
            stack.extend(seq)
    return parsed


def _check_window(
    op: str, wl: str, wh: str, h_lo: str, h_hi: str, constants: Mapping[str, str] | None, output: str
) -> tuple[str, str]:
    wl_s, wh_s = (wl or "").strip(), (wh or "").strip()
    hl = resolve_rational_token(h_lo, constants) if (h_lo or "").strip() else None
    hh = resolve_rational_token(h_hi, constants) if (h_hi or "").strip() else None

    def _chk(val_str: str, label: str) -> tuple[Fraction, str]:
        try:
            f = resolve_rational_token(val_str, constants)
        except Exception as exc:
            raise ValueError(f"Functional {output!r} {label}={val_str!r} is not rational: {exc}") from exc
        if (hl is not None and f < hl) or (hh is not None and f > hh):
            rng = f"[{hl}, {hh}]"
            raise ProbeOutOfDomainError(f"Functional {output!r} {label}={f} outside {rng}.", valid_options=[rng], offending_id=output)
        return f, str(f)

    if op == "point":
        if not wl_s:
            raise ValueError(f"Functional {output!r} (op='point') requires window_low.")
        fl, ts = _chk(wl_s, "window_low")
        if wh_s:
            fh, te = _chk(wh_s, "window_high")
            if fh != fl:
                raise ValueError(f"Functional {output!r} (op='point') requires empty or equal window_high.")
            return ts, te
        return ts, ts
    ts_f, ts = _chk(wl_s, "window_low") if wl_s else (hl, "")
    te_f, te = _chk(wh_s, "window_high") if wh_s else (hh, "")
    if ts_f is not None and te_f is not None and ts_f > te_f:
        raise ValueError(f"Functional {output!r} window [{ts_f}, {te_f}] is inverted.")
    return ts, te


def parse_functional_target(
    target: str, *, output: str, op: str, window_low: str = "", window_high: str = "",
    horizon_low: str = "", horizon_high: str = "", declared_symbols: Sequence[str] = (),
    families: Mapping[str, Mapping[str, Any]] | None = None, constants: Mapping[str, str] | None = None,
    is_monte_carlo: bool = False,
) -> TrajectoryQuery:
    """Validate and lift 3-axis functional target (`fam[idx]`, `fam@coord`, `AGG(body)`, `[t0,t1]`)."""
    fam_map = dict(families or {})
    agg, body_src = _balanced_outer_call(target)
    if agg != "NONE" and not is_monte_carlo:
        raise ValueError(f"Functional {output!r} aggregator {agg.lower()}() is valid only in MONTE_CARLO.")
    if not body_src:
        raise ValueError(f"Functional {output!r} has empty target body.")
    t_start, t_end = _check_window(op, window_low, window_high, horizon_low, horizon_high, constants, output)
    expanded: set[str] = set()

    def _lift_index(m: re.Match[str]) -> str:
        fam, raw = m.group(1), m.group(2).strip()
        if fam not in fam_map:
            raise ValueError(f"Functional {output!r} references unknown family {fam!r}.")
        shape = list(fam_map[fam]["shape"])
        parts = [p.strip() for p in raw.split(";")]
        if len(parts) == 1 and len(shape) > 1 and parts[0] in ("first", "last"):
            parts = [parts[0]] * len(shape)
        if len(parts) != len(shape):
            raise ValueError(f"Family {fam!r} expects {len(shape)} index axis/axes, got {len(parts)}.")
        idxs: list[int] = []
        for tok, n in zip(parts, shape):
            idx = 0 if tok == "first" else (n - 1 if tok == "last" else int(tok)) if (tok in ("first", "last") or re.fullmatch(r"-?\d+", tok)) else None
            if idx is None or not (0 <= idx < n):
                raise ProbeOutOfDomainError(f"Index {tok!r} for {fam!r} outside [0, {n - 1}].", valid_options=[f"0..{n - 1}", "first", "last"], offending_id=output)
            idxs.append(idx)
        node = _node_name(fam, tuple(idxs))
        expanded.add(node)
        return node

    lifted = _INDEX_RE.sub(_lift_index, body_src)
    probes: list[SpatialProbe] = []

    def _lift_probe(m: re.Match[str]) -> str:
        fam, raw_c = m.group(1), m.group(2)
        if fam not in fam_map:
            raise ValueError(f"Functional {output!r} probes unknown family {fam!r}.")
        lengths = list(fam_map[fam]["lengths"])
        c_toks = [c.strip() for c in raw_c.split(";")]
        if len(c_toks) != len(lengths):
            raise ValueError(f"Probe on family {fam!r} requires {len(lengths)} coordinate(s), got {len(c_toks)}.")
        norm: list[str] = []
        for c_tok, axis_len in zip(c_toks, lengths):
            val = resolve_rational_token(c_tok, constants)
            hi = axis_len if isinstance(axis_len, Fraction) else Fraction(str(axis_len))
            if not (Fraction(0) <= val <= hi):
                raise ProbeOutOfDomainError(f"Probe {fam}@{c_tok} ({val}) outside [0, {hi}].", valid_options=[f"[0, {hi}]"], offending_id=output)
            norm.append(str(val))
        ph = f"__probe_{len(probes)}"
        probes.append(SpatialProbe(family=fam, coords=norm))
        expanded.add(ph)
        return ph

    lifted = _PROBE_AT_RE.sub(_lift_probe, lifted)
    for name in sorted(set(re.findall(r"\b[A-Za-z]\w*", lifted)) & (set(fam_map) - set(declared_symbols))):
        raise ValueError(f"Functional {output!r}: {name!r} is a field; set target to {name}@<coordinate>, {name}[<index>], {name}[first] or {name}[last].")
    allowed = (set(declared_symbols) | expanded) if declared_symbols else set()
    if op == "first_time" or agg == "PROB":
        try:
            node = ast.parse(lifted.replace("^", "**"), mode="eval").body
        except SyntaxError as exc:
            raise ValueError(f"Predicate syntax error in {output!r}: {exc}") from exc
        if not (isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMP_OPS):
            raise ValueError(f"Functional {output!r} requires a single comparison predicate (e.g. x > c).")
        _check_expr_ast(ast.unparse(node.left), allowed)
        _check_expr_ast(ast.unparse(node.comparators[0]), allowed)
    else:
        _check_expr_ast(lifted, allowed)
    return TrajectoryQuery(output=output, op=op, body=lifted, probes=probes, aggregator=agg, t_start=t_start, t_end=t_end)  # type: ignore[arg-type]
