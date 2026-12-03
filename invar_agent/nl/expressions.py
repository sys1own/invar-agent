"""Pass 1: Surface grammar, lag rewriting, AST validation, desugaring & rendering (invar_agent/nl/expressions.py).

Parser of record: `invar.expr.v1` through `invar_agent.ir.expr_ast.parse_expr`.
Zero `eval()` and zero `sympify()` on strings.
"""
from __future__ import annotations

from dataclasses import dataclass
from difflib import get_close_matches
from fractions import Fraction
import math
import re
from typing import Any, Mapping

from invar_agent.ir.constants import NL_AUTOBIND_CONSTANTS
from invar_agent.ir.expr_ast import (
    Binary,
    BoolN,
    Call,
    Cmp,
    Cond,
    Const,
    Expr,
    Pred,
    Rand,
    Sym,
    Unary,
    parse_expr,
    render_expr,
)
from invar_agent.ir.function_registry import FUNCTION_REGISTRY
from invar_agent.nl.contracts import DiagnosticItem, RESERVED_NAMES

MAX_SURFACE_EXPR_LEN = 4096
MAX_SURFACE_DEPTH = 64

_ODE_LHS_RE = re.compile(r"^d\(\s*([A-Za-z][A-Za-z0-9_]*)\s*\)\s*/\s*d([A-Za-z][A-Za-z0-9_]*)$")
_REC_LHS_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_]*)\s*\[\s*([A-Za-z][A-Za-z0-9_]*)\s*\]$")
_IDENT_LHS_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_]*)$")
_RHS_DERIV_RE = re.compile(r"\bd\(\s*[A-Za-z][A-Za-z0-9_]*\s*\)\s*/\s*d[A-Za-z][A-Za-z0-9_]*\b")
_LAG_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_]*)\s*\[\s*([A-Za-z][A-Za-z0-9_]*)(?:\s*-\s*(\d+))?\s*\]"
)
_BAD_LAG_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_]*\s*\[[^\]]*\]")
_BARE_LOG_RE = re.compile(r"\blog\s*\(")
_LATEX_RE = re.compile(r"\\[A-Za-z]+|\$")
# A number directly followed by a letter is implicit multiplication ("2x"); a number followed by a
# boolean keyword is an ordinary guard ("t < 10 or t > 40").
_IMPLICIT_MUL_RE = re.compile(
    r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)?\s*(?![eE][+\-]?\d)(?!(?:and|or|not)\b)[A-Za-z_]"
)
_DUNDER_IDENT_RE = re.compile(r"\b[A-Za-z0-9_]*__[A-Za-z0-9_]*\b")
_SPATIAL_OPS = frozenset({"lap", "ddx", "ddy", "ddz"})
_BUILTIN_MATH_CONSTS = frozenset({"pi", "e"})


@dataclass(frozen=True)
class ParsedLHS:
    kind: str  # "ode" | "recurrence" | "symbol" | "zero"
    target: str
    indep_var: str = ""


@dataclass(frozen=True)
class ValidatedExpr:
    ast: Expr
    free_symbols: frozenset[str]
    lag_refs: frozenset[tuple[str, int]]  # (base_symbol, lag_k)
    has_rand: bool
    normalized_text: str


def parse_lhs(
    lhs: str,
    *,
    form: str,
    independent_var: str,
    eq_id: str,
) -> tuple[ParsedLHS | None, list[DiagnosticItem]]:
    s = lhs.strip()
    if form == "ode":
        m = _ODE_LHS_RE.fullmatch(s)
        if not m:
            return None, [
                DiagnosticItem(
                    error_code="E_PARSE_SYNTAX",
                    offending_collection="equations",
                    offending_id=eq_id,
                    math_explanation=f"ODE lhs must be 'd(X)/d{independent_var or 't'}', got {lhs!r}.",
                    valid_options=[f"d(X)/d{independent_var or 't'}"],
                )
            ]
        target, iv = m.group(1), m.group(2)
        if independent_var and iv != independent_var:
            return None, [
                DiagnosticItem(
                    error_code="E_UNDEFINED_SYMBOL",
                    offending_collection="equations",
                    offending_id=eq_id,
                    math_explanation=f"ODE derivative variable {iv!r} does not match independent_var {independent_var!r}.",
                    valid_options=[independent_var],
                )
            ]
        return ParsedLHS(kind="ode", target=target, indep_var=iv), []

    if form == "discrete_recurrence":
        m = _REC_LHS_RE.fullmatch(s)
        if not m:
            return None, [
                DiagnosticItem(
                    error_code="E_PARSE_SYNTAX",
                    offending_collection="equations",
                    offending_id=eq_id,
                    math_explanation=f"Recurrence lhs must be 'X[{independent_var or 'n'}]', got {lhs!r}.",
                    valid_options=[f"X[{independent_var or 'n'}]"],
                )
            ]
        target, iv = m.group(1), m.group(2)
        if independent_var and iv != independent_var:
            return None, [
                DiagnosticItem(
                    error_code="E_UNDEFINED_SYMBOL",
                    offending_collection="equations",
                    offending_id=eq_id,
                    math_explanation=f"Recurrence index {iv!r} does not match independent_var {independent_var!r}.",
                    valid_options=[independent_var],
                )
            ]
        return ParsedLHS(kind="recurrence", target=target, indep_var=iv), []

    if form == "implicit_residual":
        if s == "0" or s == "0.0":
            return ParsedLHS(kind="zero", target=""), []
        return None, [
            DiagnosticItem(
                error_code="E_PARSE_SYNTAX",
                offending_collection="equations",
                offending_id=eq_id,
                math_explanation=f"Implicit residual lhs must be '0', got {lhs!r}.",
                valid_options=["0"],
            )
        ]

    # algebraic_explicit, fixed_point_map, monte_carlo_estimand
    m = _IDENT_LHS_RE.fullmatch(s)
    if not m:
        return None, [
            DiagnosticItem(
                error_code="E_PARSE_SYNTAX",
                offending_collection="equations",
                offending_id=eq_id,
                math_explanation=f"Equation lhs must be a single ASCII symbol name, got {lhs!r}.",
                valid_options=[],
            )
        ]
    return ParsedLHS(kind="symbol", target=m.group(1)), []


def _rewrite_lags(
    expr_text: str,
    *,
    independent_var: str,
    allow_lags: bool,
    collection: str,
    item_id: str,
) -> tuple[str, set[tuple[str, int]], list[DiagnosticItem]]:
    """Rewrite `y[n-2]` -> `y__lag2` and `y[n]` -> `y`. Reject non-constant or negative lags."""
    lags: set[tuple[str, int]] = set()
    if "[" not in expr_text and "]" not in expr_text:
        return expr_text, lags, []
    if not allow_lags:
        return expr_text, lags, [
            DiagnosticItem(
                error_code="E_UNSUPPORTED_SYNTAX",
                offending_collection=collection,  # type: ignore[arg-type]
                offending_id=item_id,
                math_explanation=f"Indexing syntax '[...]' is only allowed in discrete_recurrence equations: {expr_text!r}.",
                valid_options=[],
            )
        ]

    diags: list[DiagnosticItem] = []

    def _repl(m: re.Match[str]) -> str:
        sym_name, idx_var, lag_str = m.group(1), m.group(2), m.group(3)
        if independent_var and idx_var != independent_var:
            diags.append(
                DiagnosticItem(
                    error_code="E_UNSUPPORTED_SYNTAX",
                    offending_collection=collection,  # type: ignore[arg-type]
                    offending_id=item_id,
                    math_explanation=f"Lag index {idx_var!r} does not match independent_var {independent_var!r}.",
                    valid_options=[independent_var],
                )
            )
            return m.group(0)
        if lag_str is None:
            return sym_name
        k = int(lag_str)
        if k == 0:
            return sym_name
        lags.add((sym_name, k))
        return f"{sym_name}__lag{k}"

    rewritten = _LAG_RE.sub(_repl, expr_text)
    if _BAD_LAG_RE.search(rewritten):
        diags.append(
            DiagnosticItem(
                error_code="E_UNSUPPORTED_SYNTAX",
                offending_collection=collection,  # type: ignore[arg-type]
                offending_id=item_id,
                math_explanation=f"Only constant non-negative integer lags X[{independent_var or 'n'}-k] are supported.",
                valid_options=[],
            )
        )
    return rewritten, lags, diags


def _ast_depth(node: Expr) -> int:
    if isinstance(node, (Const, Sym, Rand)):
        return 1
    if isinstance(node, Unary):
        return 1 + _ast_depth(node.arg)
    if isinstance(node, Binary):
        return 1 + max(_ast_depth(node.lhs), _ast_depth(node.rhs))
    if isinstance(node, Call):
        return 1 + max((_ast_depth(a) for a in node.args), default=0)
    if isinstance(node, Cond):
        return 1 + max(_pred_depth(node.pred), _ast_depth(node.then_expr), _ast_depth(node.else_expr))
    return 1


def _pred_depth(pred: Pred) -> int:
    if isinstance(pred, Cmp):
        return 1 + max(_ast_depth(pred.lhs), _ast_depth(pred.rhs))
    if isinstance(pred, BoolN):
        return 1 + max((_pred_depth(a) for a in pred.args), default=0)
    return 1


def _normalize_ast(node: Expr) -> Expr:
    """Normalize `heaviside(x)` -> `step(x)` and integer-valued float exponents `x^2.0` -> `x^2`."""
    if isinstance(node, (Const, Sym, Rand)):
        return node
    if isinstance(node, Unary):
        return Unary(op=node.op, arg=_normalize_ast(node.arg))
    if isinstance(node, Binary):
        lhs = _normalize_ast(node.lhs)
        rhs = _normalize_ast(node.rhs)
        if node.op == "pow" and isinstance(rhs, Const):
            frac = rhs.as_fraction()
            if frac.denominator == 1:
                rhs = Const(num=str(frac.numerator), den="1")
        return Binary(op=node.op, lhs=lhs, rhs=rhs)
    if isinstance(node, Call):
        fn = "step" if node.fn == "heaviside" else node.fn
        return Call(fn=fn, args=tuple(_normalize_ast(a) for a in node.args))
    if isinstance(node, Cond):
        return Cond(
            pred=_normalize_pred(node.pred),
            then_expr=_normalize_ast(node.then_expr),
            else_expr=_normalize_ast(node.else_expr),
        )
    return node


def _normalize_pred(pred: Pred) -> Pred:
    if isinstance(pred, Cmp):
        return Cmp(op=pred.op, lhs=_normalize_ast(pred.lhs), rhs=_normalize_ast(pred.rhs))
    if isinstance(pred, BoolN):
        return BoolN(op=pred.op, args=tuple(_normalize_pred(a) for a in pred.args))
    return pred


def _collect_symbols_and_validate_calls(
    node: Expr,
    *,
    allow_spatial: bool,
    collection: str,
    item_id: str,
    syms_out: set[str],
    has_rand_out: list[bool],
    diags: list[DiagnosticItem],
) -> None:
    if isinstance(node, Sym):
        syms_out.add(node.name)
        return
    if isinstance(node, Rand):
        has_rand_out[0] = True
        return
    if isinstance(node, Unary):
        _collect_symbols_and_validate_calls(
            node.arg, allow_spatial=allow_spatial, collection=collection, item_id=item_id,
            syms_out=syms_out, has_rand_out=has_rand_out, diags=diags,
        )
        return
    if isinstance(node, Binary):
        _collect_symbols_and_validate_calls(
            node.lhs, allow_spatial=allow_spatial, collection=collection, item_id=item_id,
            syms_out=syms_out, has_rand_out=has_rand_out, diags=diags,
        )
        _collect_symbols_and_validate_calls(
            node.rhs, allow_spatial=allow_spatial, collection=collection, item_id=item_id,
            syms_out=syms_out, has_rand_out=has_rand_out, diags=diags,
        )
        return
    if isinstance(node, Cond):
        _collect_pred_symbols(
            node.pred, allow_spatial=allow_spatial, collection=collection, item_id=item_id,
            syms_out=syms_out, has_rand_out=has_rand_out, diags=diags,
        )
        _collect_symbols_and_validate_calls(
            node.then_expr, allow_spatial=allow_spatial, collection=collection, item_id=item_id,
            syms_out=syms_out, has_rand_out=has_rand_out, diags=diags,
        )
        _collect_symbols_and_validate_calls(
            node.else_expr, allow_spatial=allow_spatial, collection=collection, item_id=item_id,
            syms_out=syms_out, has_rand_out=has_rand_out, diags=diags,
        )
        return
    if isinstance(node, Call):
        fn = node.fn
        if fn in _SPATIAL_OPS:
            if not allow_spatial:
                diags.append(
                    DiagnosticItem(
                        error_code="E_UNSUPPORTED_SYNTAX",
                        offending_collection=collection,  # type: ignore[arg-type]
                        offending_id=item_id,
                        math_explanation=f"Spatial operator {fn}() is only allowed inside families.rhs_expr.",
                        valid_options=[],
                    )
                )
            elif len(node.args) != 1:
                diags.append(
                    DiagnosticItem(
                        error_code="E_PARSE_SYNTAX",
                        offending_collection=collection,  # type: ignore[arg-type]
                        offending_id=item_id,
                        math_explanation=f"Spatial operator {fn}() expects 1 argument, got {len(node.args)}.",
                        valid_options=[],
                    )
                )
        else:
            spec = FUNCTION_REGISTRY.get(fn)
            if spec is None or not spec.formal_supported or fn == "implies":
                diags.append(
                    DiagnosticItem(
                        error_code="E_UNSUPPORTED_SYNTAX",
                        offending_collection=collection,  # type: ignore[arg-type]
                        offending_id=item_id,
                        math_explanation=f"Unsupported function call {fn!r}.",
                        valid_options=get_close_matches(fn, sorted(FUNCTION_REGISTRY.keys()), n=3),
                    )
                )
            else:
                if spec.is_stochastic:
                    has_rand_out[0] = True
                nargs = len(node.args)
                if nargs < spec.min_arity or (spec.max_arity is not None and nargs > spec.max_arity):
                    diags.append(
                        DiagnosticItem(
                            error_code="E_PARSE_SYNTAX",
                            offending_collection=collection,  # type: ignore[arg-type]
                            offending_id=item_id,
                            math_explanation=f"Function {fn}() expects arity {spec.min_arity}..{spec.max_arity}, got {nargs}.",
                            valid_options=[],
                        )
                    )
        for a in node.args:
            _collect_symbols_and_validate_calls(
                a, allow_spatial=allow_spatial, collection=collection, item_id=item_id,
                syms_out=syms_out, has_rand_out=has_rand_out, diags=diags,
            )


def _collect_pred_symbols(
    pred: Pred,
    *,
    allow_spatial: bool,
    collection: str,
    item_id: str,
    syms_out: set[str],
    has_rand_out: list[bool],
    diags: list[DiagnosticItem],
) -> None:
    if isinstance(pred, Cmp):
        _collect_symbols_and_validate_calls(
            pred.lhs, allow_spatial=allow_spatial, collection=collection, item_id=item_id,
            syms_out=syms_out, has_rand_out=has_rand_out, diags=diags,
        )
        _collect_symbols_and_validate_calls(
            pred.rhs, allow_spatial=allow_spatial, collection=collection, item_id=item_id,
            syms_out=syms_out, has_rand_out=has_rand_out, diags=diags,
        )
    elif isinstance(pred, BoolN):
        for a in pred.args:
            _collect_pred_symbols(
                a, allow_spatial=allow_spatial, collection=collection, item_id=item_id,
                syms_out=syms_out, has_rand_out=has_rand_out, diags=diags,
            )


def parse_and_validate_expr(
    expr_text: str,
    *,
    declared_symbols: frozenset[str],
    independent_var: str = "",
    allow_lags: bool = False,
    allow_spatial: bool = False,
    collection: str = "equations",
    item_id: str = "expr",
) -> tuple[ValidatedExpr | None, list[DiagnosticItem]]:
    """Run all Pass 1 surface checks and parse through Rust `invar.expr.v1`."""
    diags: list[DiagnosticItem] = []
    text = expr_text.strip()
    if not text:
        return None, [
            DiagnosticItem(
                error_code="E_PARSE_SYNTAX",
                offending_collection=collection,  # type: ignore[arg-type]
                offending_id=item_id,
                math_explanation="Expression is empty.",
                valid_options=[],
            )
        ]
    if len(text) > MAX_SURFACE_EXPR_LEN:
        return None, [
            DiagnosticItem(
                error_code="E_PARSE_SYNTAX",
                offending_collection=collection,  # type: ignore[arg-type]
                offending_id=item_id,
                math_explanation=f"Expression length {len(text)} exceeds limit {MAX_SURFACE_EXPR_LEN}.",
                valid_options=[],
            )
        ]
    if not text.isascii():
        return None, [
            DiagnosticItem(
                error_code="E_UNSUPPORTED_SYNTAX",
                offending_collection=collection,  # type: ignore[arg-type]
                offending_id=item_id,
                math_explanation="Non-ASCII characters are not allowed in canonical expressions; use ASCII identifiers and operators.",
                valid_options=[],
            )
        ]
    if _LATEX_RE.search(text):
        return None, [
            DiagnosticItem(
                error_code="E_UNSUPPORTED_SYNTAX",
                offending_collection=collection,  # type: ignore[arg-type]
                offending_id=item_id,
                math_explanation="LaTeX markup is not allowed in canonical expressions; use ASCII infix syntax.",
                valid_options=[],
            )
        ]
    if _RHS_DERIV_RE.search(text):
        return None, [
            DiagnosticItem(
                error_code="E_UNSUPPORTED_SYNTAX",
                offending_collection=collection,  # type: ignore[arg-type]
                offending_id=item_id,
                math_explanation="Derivative notation d(X)/dt is not allowed inside a right-hand side expression.",
                valid_options=[],
            )
        ]
    if _BARE_LOG_RE.search(text):
        return None, [
            DiagnosticItem(
                error_code="E_AMBIGUOUS_LOG_BASE",
                offending_collection=collection,  # type: ignore[arg-type]
                offending_id=item_id,
                math_explanation="Bare log(x) is ambiguous at the NL surface; specify ln(x) or log10(x).",
                valid_options=["ln(x)", "log10(x)"],
            )
        ]
    if _DUNDER_IDENT_RE.search(text):
        return None, [
            DiagnosticItem(
                error_code="E_RESERVED_IDENTIFIER",
                offending_collection=collection,  # type: ignore[arg-type]
                offending_id=item_id,
                math_explanation="Double-underscore identifiers '__' are compiler-owned and forbidden in input expressions.",
                valid_options=[],
            )
        ]
    if _IMPLICIT_MUL_RE.search(text):
        return None, [
            DiagnosticItem(
                error_code="E_PARSE_SYNTAX",
                offending_collection=collection,  # type: ignore[arg-type]
                offending_id=item_id,
                math_explanation="Implicit multiplication (e.g. '2x') is forbidden; write explicit '*'.",
                valid_options=[],
            )
        ]

    rewritten, lags, lag_diags = _rewrite_lags(
        text,
        independent_var=independent_var,
        allow_lags=allow_lags,
        collection=collection,
        item_id=item_id,
    )
    if lag_diags:
        return None, lag_diags

    try:
        raw_ast = parse_expr(rewritten, "formal")
    except Exception as exc:
        return None, [
            DiagnosticItem(
                error_code="E_PARSE_SYNTAX",
                offending_collection=collection,  # type: ignore[arg-type]
                offending_id=item_id,
                math_explanation=f"Syntax error in expression {expr_text!r}: {exc}",
                valid_options=[],
            )
        ]

    if _ast_depth(raw_ast) > MAX_SURFACE_DEPTH:
        return None, [
            DiagnosticItem(
                error_code="E_PARSE_SYNTAX",
                offending_collection=collection,  # type: ignore[arg-type]
                offending_id=item_id,
                math_explanation=f"Expression nesting depth exceeds maximum ({MAX_SURFACE_DEPTH}).",
                valid_options=[],
            )
        ]

    norm_ast = _normalize_ast(raw_ast)
    syms: set[str] = set()
    has_rand = [False]
    _collect_symbols_and_validate_calls(
        norm_ast,
        allow_spatial=allow_spatial,
        collection=collection,
        item_id=item_id,
        syms_out=syms,
        has_rand_out=has_rand,
        diags=diags,
    )

    lag_names = {f"{base}__lag{k}" for base, k in lags}
    allowed_set = set(declared_symbols) | _BUILTIN_MATH_CONSTS | set(NL_AUTOBIND_CONSTANTS) | lag_names
    for s in sorted(syms):
        if s in lag_names:
            base = s.split("__lag", 1)[0]
            if base not in declared_symbols:
                diags.append(
                    DiagnosticItem(
                        error_code="E_UNDEFINED_SYMBOL",
                        offending_collection=collection,  # type: ignore[arg-type]
                        offending_id=item_id,
                        math_explanation=f"Undefined lagged symbol {base!r}.",
                        valid_options=get_close_matches(base, sorted(declared_symbols), n=3),
                    )
                )
            continue
        if s not in allowed_set:
            if s in RESERVED_NAMES:
                diags.append(
                    DiagnosticItem(
                        error_code="E_RESERVED_IDENTIFIER",
                        offending_collection=collection,  # type: ignore[arg-type]
                        offending_id=item_id,
                        math_explanation=f"Identifier {s!r} is reserved.",
                        valid_options=[],
                    )
                )
            else:
                diags.append(
                    DiagnosticItem(
                        error_code="E_UNDEFINED_SYMBOL",
                        offending_collection=collection,  # type: ignore[arg-type]
                        offending_id=item_id,
                        math_explanation=f"Undefined symbol {s!r} in expression.",
                        valid_options=get_close_matches(s, sorted(declared_symbols), n=3),
                    )
                )

    if diags:
        return None, diags

    base_syms = frozenset(
        (s.split("__lag", 1)[0] if s in lag_names else s)
        for s in syms
        if s not in _BUILTIN_MATH_CONSTS
    )
    return (
        ValidatedExpr(
            ast=norm_ast,
            free_symbols=base_syms,
            lag_refs=frozenset(lags),
            has_rand=has_rand[0],
            normalized_text=render_expr(norm_ast, "formal"),
        ),
        [],
    )


def parse_predicate(
    pred_text: str,
    *,
    declared_symbols: frozenset[str],
    collection: str,
    item_id: str,
) -> tuple[Pred | None, frozenset[str], list[DiagnosticItem]]:
    """Parse a boolean predicate by wrapping it in `if(pred, 1, 0)` through `invar.expr.v1`."""
    wrapped = f"if({pred_text.strip()}, 1, 0)"
    val, diags = parse_and_validate_expr(
        wrapped,
        declared_symbols=declared_symbols,
        collection=collection,
        item_id=item_id,
    )
    if diags or val is None or not isinstance(val.ast, Cond):
        return None, frozenset(), diags or [
            DiagnosticItem(
                error_code="E_PARSE_SYNTAX",
                offending_collection=collection,  # type: ignore[arg-type]
                offending_id=item_id,
                math_explanation=f"Expected a boolean predicate, got {pred_text!r}.",
                valid_options=[],
            )
        ]
    return val.ast.pred, val.free_symbols, []


def render_for_sciir(node: Expr) -> str:
    """Render an `invar.expr.v1` AST for the Rust SciIR `expr_parser.rs` (`ln` -> `log`)."""
    def _rewrite_ln(n: Expr) -> Expr:
        if isinstance(n, (Const, Sym, Rand)):
            return n
        if isinstance(n, Unary):
            return Unary(op=n.op, arg=_rewrite_ln(n.arg))
        if isinstance(n, Binary):
            return Binary(op=n.op, lhs=_rewrite_ln(n.lhs), rhs=_rewrite_ln(n.rhs))
        if isinstance(n, Call):
            fn = "log" if n.fn == "ln" else ("step" if n.fn == "heaviside" else n.fn)
            return Call(fn=fn, args=tuple(_rewrite_ln(a) for a in n.args))
        if isinstance(n, Cond):
            return Cond(
                pred=_rewrite_pred_ln(n.pred),
                then_expr=_rewrite_ln(n.then_expr),
                else_expr=_rewrite_ln(n.else_expr),
            )
        return n

    def _rewrite_pred_ln(p: Pred) -> Pred:
        if isinstance(p, Cmp):
            return Cmp(op=p.op, lhs=_rewrite_ln(p.lhs), rhs=_rewrite_ln(p.rhs))
        if isinstance(p, BoolN):
            return BoolN(op=p.op, args=tuple(_rewrite_pred_ln(a) for a in p.args))
        return p

    return render_expr(_rewrite_ln(node), "sci_text")


def eval_constant_expr(node: Expr) -> Fraction | None:
    """Evaluate a pure numeric constant AST expression to an exact Fraction (zero `eval`)."""
    if isinstance(node, Const):
        return node.as_fraction()
    if isinstance(node, Unary) and node.op == "neg":
        v = eval_constant_expr(node.arg)
        return -v if v is not None else None
    if isinstance(node, Binary):
        a = eval_constant_expr(node.lhs)
        b = eval_constant_expr(node.rhs)
        if a is None or b is None:
            return None
        if node.op == "add":
            return a + b
        if node.op == "sub":
            return a - b
        if node.op == "mul":
            return a * b
        if node.op == "div" and b != 0:
            return a / b
        if node.op == "pow" and b.denominator == 1:
            return a ** b.numerator
    return None


_CONST_FLOAT_FUNCS = {
    "sqrt": math.sqrt, "exp": math.exp, "ln": math.log, "log10": math.log10,
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "abs": abs,
}


def eval_constant_float(node: Expr) -> float | None:
    """Evaluate a pure numeric constant AST that may use `pi`, `e` and elementary functions."""
    try:
        if isinstance(node, Const):
            return float(node.as_fraction())
        if isinstance(node, Sym):
            return {"pi": math.pi, "e": math.e}.get(node.name)
        if isinstance(node, Unary):
            v = eval_constant_float(node.arg)
            return -v if v is not None else None
        if isinstance(node, Binary):
            a, b = eval_constant_float(node.lhs), eval_constant_float(node.rhs)
            if a is None or b is None:
                return None
            if node.op == "add":
                return a + b
            if node.op == "sub":
                return a - b
            if node.op == "mul":
                return a * b
            if node.op == "div":
                return a / b if b != 0 else None
            if node.op == "pow":
                return float(a ** b) if not (a < 0 and b != int(b)) else None
        if isinstance(node, Call) and node.fn in _CONST_FLOAT_FUNCS and len(node.args) == 1:
            v = eval_constant_float(node.args[0])
            return float(_CONST_FLOAT_FUNCS[node.fn](v)) if v is not None else None
    except (ValueError, OverflowError, ZeroDivisionError):
        return None
    return None


def ast_to_sympy(node: Expr, sym_map: Mapping[str, Any] | None = None) -> Any:
    """Convert a validated `invar.expr.v1` AST to SymPy without ever calling `sympify(str)`."""
    import sympy as sp

    if isinstance(node, Const):
        frac = node.as_fraction()
        return sp.Rational(frac.numerator, frac.denominator)
    if isinstance(node, Sym):
        if node.name == "pi":
            return sp.pi
        if node.name == "e":
            return sp.E
        if sym_map and node.name in sym_map:
            return sym_map[node.name]
        return sp.Symbol(node.name)
    if isinstance(node, Unary):
        return -ast_to_sympy(node.arg, sym_map)
    if isinstance(node, Binary):
        l = ast_to_sympy(node.lhs, sym_map)
        r = ast_to_sympy(node.rhs, sym_map)
        if node.op == "add":
            return l + r
        if node.op == "sub":
            return l - r
        if node.op == "mul":
            return l * r
        if node.op == "div":
            return l / r
        if node.op == "pow":
            return l ** r
        raise ValueError(f"Unsupported binary op {node.op!r}")
    if isinstance(node, Call):
        args = [ast_to_sympy(a, sym_map) for a in node.args]
        table = {
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "sinh": sp.sinh,
            "cosh": sp.cosh,
            "tanh": sp.tanh,
            "exp": sp.exp,
            "ln": sp.log,
            "log": sp.log,
            "log10": lambda x: sp.log(x, 10),
            "sqrt": sp.sqrt,
            "abs": sp.Abs,
            "min": sp.Min,
            "max": sp.Max,
            "step": sp.Heaviside,
            "heaviside": sp.Heaviside,
            "pow": lambda a, b: a ** b,
            "clamp": lambda x, lo, hi: sp.Min(hi, sp.Max(lo, x)),
            "logistic_sigmoid": lambda x: 1 / (1 + sp.exp(-x)),
            "hill_eq": lambda x, k, n: (x ** n) / (k ** n + x ** n),
            "michaelis_menten": lambda s, vmax, km: (vmax * s) / (km + s),
            "kl_term": lambda p, q: p * sp.log(p / q),
        }
        fn = table.get(node.fn)
        if fn is None:
            raise ValueError(f"Unsupported function {node.fn!r} in AST->SymPy")
        return fn(*args)
    if isinstance(node, Cond):
        return sp.Piecewise(
            (ast_to_sympy(node.then_expr, sym_map), _pred_to_sympy(node.pred, sym_map)),
            (ast_to_sympy(node.else_expr, sym_map), True),
        )
    raise ValueError(f"Unsupported AST node {type(node).__name__}")


def _pred_to_sympy(pred: Pred, sym_map: Mapping[str, Any] | None = None) -> Any:
    import sympy as sp

    if isinstance(pred, Cmp):
        l = ast_to_sympy(pred.lhs, sym_map)
        r = ast_to_sympy(pred.rhs, sym_map)
        return {
            "lt": sp.Lt,
            "le": sp.Le,
            "gt": sp.Gt,
            "ge": sp.Ge,
            "eq": sp.Eq,
            "ne": sp.Ne,
        }[pred.op](l, r)
    if isinstance(pred, BoolN):
        parts = [_pred_to_sympy(a, sym_map) for a in pred.args]
        if pred.op == "not":
            return sp.Not(parts[0])
        if pred.op == "and":
            return sp.And(*parts)
        return sp.Or(*parts)
    raise ValueError(f"Unsupported Pred node {type(pred).__name__}")
