"""UPG-009 (BUG-022): Formal Model Fidelity Checker & Compiler-Owned Analytics."""
from __future__ import annotations

import json
import re
from fractions import Fraction
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field

from invar_agent import _native
from invar_agent.ir.expr_ast import canonicalize, parse_expr, substitute_expr, Sym
from invar_agent.research import meaningfulness as m
from invar_agent.research.claims import SpanRef


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StatedEquation(_Strict):
    id: str
    kind: Literal["DERIVATIVE", "ALGEBRAIC", "FORCING", "INITIAL", "CONSERVATION"]
    lhs: str
    rhs_text: str
    condition: Optional[str] = None
    span: SpanRef
    symbol_map: Dict[str, str] = Field(default_factory=dict)


class FidelityFinding(_Strict):
    code: Literal[
        "FIDELITY_MISMATCH",
        "FIDELITY_MISSING_FORCING",
        "FIDELITY_UNMAPPED_SYMBOL",
        "FIDELITY_UNDECIDED",
        "FIDELITY_SPAN_UNCLAIMED",
    ]
    equation_id: str
    stated: str
    compiled: str
    witness: Optional[Dict[str, float]] = None


_DELIM_MATH_RE = re.compile(
    r"(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|\$[^$\n]+\$|```math[\s\S]+?```)"
)
_INLINE_EQ_RE = re.compile(
    r"\b(?:d[A-Za-z_][A-Za-z0-9_]*\s*/\s*d[A-Za-z_][A-Za-z0-9_]*|[A-Za-z_][A-Za-z0-9_]*(?:\([A-Za-z_][A-Za-z0-9_]*\))?)\s*=\s*([^\n,;]+?)(?=\s+(?:and|where|with|for|subject)\b|\.(?:\s|$)|[,;\n]|$)"
)


def scan_math_spans(prompt: str) -> List[SpanRef]:
    """UPG-009 step 2: Scan prompt for delimited math or inline `d?ID(/dt)? = EXPR` with >=1 operator."""
    if not prompt:
        return []
    spans: List[SpanRef] = []
    occupied: List[Tuple[int, int]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= os or s >= oe) for os, oe in occupied)

    for match in _DELIM_MATH_RE.finditer(prompt):
        s, e = match.start(), match.end()
        if "=" in match.group(0):
            spans.append(SpanRef(start=s, end=e, quote=match.group(0)[:600]))
            occupied.append((s, e))

    for match in _INLINE_EQ_RE.finditer(prompt):
        s, e = match.start(), match.end()
        if _overlaps(s, e):
            continue
        rhs = match.group(1).strip().rstrip(".")
        if not any(op in rhs for op in ("+", "-", "*", "/", "^", "(")):
            continue
        try:
            parse_expr(rhs, "formal")
        except Exception:
            continue
        spans.append(SpanRef(start=s, end=e, quote=match.group(0)[:600]))
        occupied.append((s, e))

    spans.sort(key=lambda sp: sp.start)
    return spans


def _halton(index: int, base: int) -> float:
    f = 1.0
    r = 0.0
    i = index
    while i > 0:
        f /= base
        r += f * (i % base)
        i //= base
    return r


_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)


def _ast_to_sympy(node: Any, sp: Any, local_syms: Optional[Mapping[str, Any]] = None) -> Any:
    """Convert a validated `invar.expr.v1` AST node to a SymPy expression without `sympify(str)`."""
    from invar_agent.ir.expr_ast import Binary, Call, Cond, Const, Sym, Unary

    if isinstance(node, Const):
        frac = node.as_fraction()
        return sp.Rational(frac.numerator, frac.denominator)
    if isinstance(node, Sym):
        if node.name == "pi":
            return sp.pi
        if node.name == "e":
            return sp.E
        if local_syms and node.name in local_syms:
            return local_syms[node.name]
        return sp.Symbol(node.name)
    if isinstance(node, Unary):
        return -_ast_to_sympy(node.arg, sp, local_syms)
    if isinstance(node, Binary):
        lhs = _ast_to_sympy(node.lhs, sp, local_syms)
        rhs = _ast_to_sympy(node.rhs, sp, local_syms)
        if node.op == "add":
            return lhs + rhs
        if node.op == "sub":
            return lhs - rhs
        if node.op == "mul":
            return lhs * rhs
        if node.op == "div":
            return lhs / rhs
        if node.op == "pow":
            return lhs ** rhs
        raise ValueError(f"Unsupported binary op {node.op!r} in SymPy conversion")
    if isinstance(node, Call):
        args = [_ast_to_sympy(a, sp, local_syms) for a in node.args]
        fn_map = {
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "sinh": sp.sinh,
            "cosh": sp.cosh,
            "tanh": sp.tanh,
            "exp": sp.exp,
            "log": sp.log,
            "ln": sp.log,
            "log10": lambda x: sp.log(x, 10),
            "sqrt": sp.sqrt,
            "abs": sp.Abs,
            "min": sp.Min,
            "max": sp.Max,
        }
        fn = fn_map.get(node.fn)
        if fn is None:
            raise ValueError(f"Unsupported function {node.fn!r} in SymPy conversion")
        return fn(*args)
    if isinstance(node, Cond):
        raise ValueError("Conditional expressions cannot be converted directly to smooth SymPy form")
    raise ValueError(f"Unsupported AST node {type(node).__name__}")


def _parse_validated_sympy(expr_text: str, sp: Any, local_syms: Optional[Mapping[str, Any]] = None) -> Any:
    tree = parse_expr(expr_text, "formal")
    return _ast_to_sympy(tree, sp, local_syms)


def check_expression_equivalence(
    stated_rhs: str,
    compiled_rhs: str,
    claim_box: Mapping[str, Tuple[float, float]],
) -> Tuple[Literal["EQUIVALENT", "MISMATCH", "UNDECIDED"], Optional[Dict[str, float]]]:
    """UPG-009 step 3 equivalence ladder:
    (a) canonical AST equality ->
    (b) exact rational normal form (`sympy.cancel(a - b) == 0`) ->
    (c) `py_check_algebraic_equivalence` ->
    (d) 64 Halton point interval refutation of `a - b`.
    """
    import sympy as sp

    # (a) Canonical AST equality
    try:
        ea = canonicalize(parse_expr(stated_rhs, "formal"))
        eb = canonicalize(parse_expr(compiled_rhs, "formal"))
        if ea == eb:
            return "EQUIVALENT", None
    except Exception:
        pass

    # (b) Exact rational normal form via sympy.cancel / trigsimp (validated AST only)
    try:
        sa = _parse_validated_sympy(stated_rhs, sp)
        sb = _parse_validated_sympy(compiled_rhs, sp)
        diff = sp.cancel(sa - sb)
        if diff == 0 or sp.trigsimp(diff) == 0:
            return "EQUIVALENT", None
    except Exception:
        pass

    # (c) Native CSEL e-graph equivalence
    try:
        ca = json.dumps(m._csel(m._parse(stated_rhs.replace("^", "**"))))
        cb = json.dumps(m._csel(m._parse(compiled_rhs.replace("^", "**"))))
        eq_res = json.loads(_native.py_check_algebraic_equivalence(ca, cb))
        if eq_res.get("equivalent"):
            return "EQUIVALENT", None
    except Exception:
        pass

    # (d) 64 Halton point interval refutation in claim_box
    try:
        diff_ast = m._parse(f"({stated_rhs.replace('^', '**')}) - ({compiled_rhs.replace('^', '**')})")
        free_syms = sorted(m._variables(diff_ast))
        box_syms = [s for s in free_syms if s in claim_box]
        if len(box_syms) == len(free_syms):
            for k in range(1, 65):
                pt: Dict[str, float] = {}
                pt_box: Dict[str, Tuple[float, float]] = {}
                for dim_i, sym in enumerate(box_syms):
                    lo, hi = claim_box[sym]
                    u = _halton(k, _PRIMES[dim_i % len(_PRIMES)])
                    val = lo + u * (hi - lo)
                    pt[sym] = val
                    pt_box[sym] = (val, val)
                try:
                    iv = m._iv(diff_ast, pt_box)
                    if iv.lo > 1e-12 or iv.hi < -1e-12:
                        return "MISMATCH", pt
                except Exception:
                    continue
    except Exception:
        pass
    return "UNDECIDED", None


def check_model_fidelity(
    prompt: str,
    stated_equations: Sequence[StatedEquation],
    compiled_equations: Mapping[str, str],
    claim_box: Mapping[str, Tuple[float, float]],
    *,
    forcing_schedule: Optional[m.ForcingSchedule] = None,
    stated_forcing_segments: Sequence[Tuple[str, str, str, str]] = (),
) -> List[FidelityFinding]:
    """Run UPG-009 fidelity check across all stated equations and forcing intervals."""
    findings: List[FidelityFinding] = []

    # 1. Check unclaimed math spans
    math_spans = scan_math_spans(prompt)
    for idx, ms in enumerate(math_spans):
        claimed = any(
            not (se.span.end <= ms.start or se.span.start >= ms.end)
            for se in stated_equations
        )
        if not claimed:
            findings.append(
                FidelityFinding(
                    code="FIDELITY_SPAN_UNCLAIMED",
                    equation_id=f"span_{idx}",
                    stated=ms.quote,
                    compiled="",
                )
            )

    # 2. Check each stated equation against compiled equations
    for se in stated_equations:
        if se.kind == "FORCING":
            continue
        target = se.symbol_map.get(se.lhs, se.lhs)
        if target not in compiled_equations:
            findings.append(
                FidelityFinding(
                    code="FIDELITY_UNMAPPED_SYMBOL",
                    equation_id=se.id,
                    stated=f"{se.lhs} = {se.rhs_text}",
                    compiled="",
                )
            )
            continue
        # Map stated symbols to compiled symbols via AST substitution
        try:
            ast_rhs = parse_expr(se.rhs_text, "formal")
            if se.symbol_map:
                ast_rhs = substitute_expr(ast_rhs, {k: Sym(name=v) for k, v in se.symbol_map.items()})
            from invar_agent.ir.expr_ast import render_expr
            mapped_rhs = render_expr(ast_rhs, "formal")
        except Exception:
            mapped_rhs = se.rhs_text

        status, witness = check_expression_equivalence(mapped_rhs, compiled_equations[target], claim_box)
        if status == "MISMATCH":
            findings.append(
                FidelityFinding(
                    code="FIDELITY_MISMATCH",
                    equation_id=se.id,
                    stated=mapped_rhs,
                    compiled=compiled_equations[target],
                    witness=witness,
                )
            )
        elif status == "UNDECIDED":
            findings.append(
                FidelityFinding(
                    code="FIDELITY_UNDECIDED",
                    equation_id=se.id,
                    stated=mapped_rhs,
                    compiled=compiled_equations[target],
                )
            )

    # 3. Forcing schedule verification
    if stated_forcing_segments:
        if forcing_schedule is None:
            for idx, (sym, t0, t1, val) in enumerate(stated_forcing_segments):
                findings.append(
                    FidelityFinding(
                        code="FIDELITY_MISSING_FORCING",
                        equation_id=f"forcing_{idx}",
                        stated=f"{sym}={val} on [{t0}, {t1}]",
                        compiled="",
                    )
                )
        else:
            for idx, (sym, t0, t1, val) in enumerate(stated_forcing_segments):
                t0_f, t1_f, val_f = Fraction(t0), Fraction(t1), Fraction(val)
                matched = any(
                    Fraction(seg.t_start) == t0_f
                    and Fraction(seg.t_end) == t1_f
                    and any(Fraction(v) == val_f for v in seg.values.values())
                    for seg in forcing_schedule.segments
                )
                if not matched:
                    findings.append(
                        FidelityFinding(
                            code="FIDELITY_MISSING_FORCING",
                            equation_id=f"forcing_{idx}",
                            stated=f"{sym}={val} on [{t0}, {t1}]",
                            compiled=str([(s.t_start, s.t_end, s.values) for s in forcing_schedule.segments]),
                        )
                    )

    return findings
