"""Pass 2: Exact rational dimension & scale algebra over `invar.expr.v1` AST (layer 2: ir).

Canonical dimension order is `[M, L, T, I, Theta, N, J]` (`ir.units.SCI_ORDER`).
Research computes in the user's declared units by inserting exact rational conversion
factors without rewriting user numbers or claim thresholds.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Literal, Mapping, Sequence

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
from invar_agent.ir.units import (
    DIM_ZERO,
    Dim,
    UnitError,
    UnitParse,
    _dim_add,
    _dim_scale,
    _dim_sub,
    parse_unit,
)

_TRANSCENDENTAL_FUNCS = frozenset({
    "ln",
    "log",
    "log10",
    "exp",
    "sin",
    "cos",
    "tan",
    "tanh",
    "sinh",
    "cosh",
    "logistic_sigmoid",
    "step",
    "heaviside",
})


class UnitAlgebraError(ValueError):
    """Raised on dimensional, scale, unknown-unit, or affine-calculus errors."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


@dataclass(frozen=True)
class NodeUnit:
    dim: Dim
    scale: Fraction | float
    offset: Fraction = Fraction(0)
    kind: Literal["linear", "affine"] = "linear"
    wildcard: bool = False


@dataclass(frozen=True)
class ScaleConversion:
    reason: str
    factor: str


@dataclass(frozen=True)
class UnitRewriteResult:
    expr: Expr
    rendered: str
    unit: NodeUnit
    conversions: tuple[ScaleConversion, ...]
    changed: bool


def _to_fraction_or_incoherent(val: Fraction | float, context: str) -> Fraction:
    if isinstance(val, Fraction):
        return val
    if not math.isfinite(val):
        raise UnitAlgebraError("E_UNIT_INCOHERENT", f"Non-finite scale factor in {context}")
    return Fraction(val).limit_denominator(10**12)


def _scale_ratio(src: Fraction | float, dst: Fraction | float) -> Fraction:
    if src == dst:
        return Fraction(1)
    if isinstance(src, Fraction) and isinstance(dst, Fraction):
        if dst == 0:
            raise UnitAlgebraError("E_UNIT_INCOHERENT", "Zero destination unit scale")
        return src / dst
    sf = _to_fraction_or_incoherent(src, "source scale")
    df = _to_fraction_or_incoherent(dst, "target scale")
    if df == 0:
        raise UnitAlgebraError("E_UNIT_INCOHERENT", "Zero destination unit scale")
    return sf / df


def _const_node(frac: Fraction) -> Const:
    return Const(num=str(frac.numerator), den=str(frac.denominator))


def _mul_factor(node: Expr, factor: Fraction) -> Expr:
    if factor == 1:
        return node
    return Binary(op="mul", lhs=_const_node(factor), rhs=node)


def _affine_to_absolute(node: Expr, unit: NodeUnit, conversions: list[ScaleConversion]) -> tuple[Expr, NodeUnit]:
    if unit.kind != "affine":
        return node, unit
    sc = _to_fraction_or_incoherent(unit.scale, "affine scale")
    off = unit.offset
    scaled = _mul_factor(node, sc)
    abs_expr: Expr = Binary(op="add", lhs=scaled, rhs=_const_node(off)) if off != 0 else scaled
    conversions.append(ScaleConversion(reason="affine_to_absolute", factor=f"*{sc}+{off}"))
    return abs_expr, NodeUnit(dim=unit.dim, scale=Fraction(1), offset=Fraction(0), kind="linear", wildcard=False)


def _extract_const_rational(node: Expr) -> Fraction | None:
    if isinstance(node, Const):
        return node.as_fraction()
    if isinstance(node, Unary) and node.op == "neg":
        inner = _extract_const_rational(node.arg)
        return -inner if inner is not None else None
    if isinstance(node, Binary):
        lv = _extract_const_rational(node.lhs)
        rv = _extract_const_rational(node.rhs)
        if lv is None or rv is None:
            return None
        if node.op == "add":
            return lv + rv
        if node.op == "sub":
            return lv - rv
        if node.op == "mul":
            return lv * rv
        if node.op == "div" and rv != 0:
            return lv / rv
        if node.op == "pow" and rv.denominator == 1:
            return lv ** rv.numerator
    return None


def _is_perfect_rational_square(f: Fraction) -> Fraction | None:
    if f < 0:
        return None
    rn = math.isqrt(f.numerator)
    rd = math.isqrt(f.denominator)
    if rn * rn == f.numerator and rd * rd == f.denominator:
        return Fraction(rn, rd)
    return None


def parse_unit_checked(label: str) -> UnitParse:
    """Parse a unit label, raising `UnitAlgebraError('E_UNIT_UNKNOWN', ...)` on failure."""
    try:
        return parse_unit(label)
    except UnitError as exc:
        raise UnitAlgebraError("E_UNIT_UNKNOWN", str(exc)) from exc


def _infer_pred(
    pred: Pred,
    sym_units: Mapping[str, NodeUnit],
    conversions: list[ScaleConversion],
) -> Pred:
    if isinstance(pred, BoolN):
        return BoolN(
            op=pred.op,
            args=tuple(_infer_pred(a, sym_units, conversions) for a in pred.args),
        )
    if isinstance(pred, Cmp):
        le, lu = _infer_expr(pred.lhs, sym_units, conversions)
        re, ru = _infer_expr(pred.rhs, sym_units, conversions)
        if not lu.wildcard and not ru.wildcard:
            if lu.dim != ru.dim:
                raise UnitAlgebraError(
                    "E_DIMENSIONAL_MISMATCH",
                    f"Comparison operands have incompatible dimensions {lu.dim} vs {ru.dim}",
                )
            if lu.kind == "affine" or ru.kind == "affine":
                le, lu = _affine_to_absolute(le, lu, conversions)
                re, ru = _affine_to_absolute(re, ru, conversions)
            ratio = _scale_ratio(ru.scale, lu.scale)
            if ratio != 1:
                re = _mul_factor(re, ratio)
                conversions.append(ScaleConversion(reason="comparison_scale", factor=str(ratio)))
        return Cmp(op=pred.op, lhs=le, rhs=re)
    return pred


def _align_additive(
    op: str,
    le: Expr,
    lu: NodeUnit,
    re: Expr,
    ru: NodeUnit,
    conversions: list[ScaleConversion],
) -> tuple[Expr, Expr, NodeUnit]:
    # Affine temperature rules (Section 5.2 rule 8)
    if lu.kind == "affine" and ru.kind == "affine":
        if op == "add":
            raise UnitAlgebraError(
                "E_AFFINE_UNIT_CALCULUS",
                "Adding two affine temperature quantities (e.g. degC + degC) is invalid; use K or delta_degC",
            )
        # Difference of two affine temperatures is linear temperature difference
        ratio = _scale_ratio(ru.scale, lu.scale)
        if ratio != 1:
            re = _mul_factor(re, ratio)
            conversions.append(ScaleConversion(reason="affine_diff_scale", factor=str(ratio)))
        return le, re, NodeUnit(dim=lu.dim, scale=lu.scale, offset=Fraction(0), kind="linear", wildcard=False)

    if lu.kind == "affine" and ru.wildcard:
        cval = _extract_const_rational(re)
        expected_off = lu.offset / _to_fraction_or_incoherent(lu.scale, "affine scale")
        if op == "add" and cval is not None and cval == expected_off:
            return le, re, NodeUnit(dim=lu.dim, scale=lu.scale, offset=Fraction(0), kind="linear", wildcard=False)
        return le, re, lu

    if ru.kind == "affine" and lu.wildcard:
        cval = _extract_const_rational(le)
        expected_off = ru.offset / _to_fraction_or_incoherent(ru.scale, "affine scale")
        if op == "add" and cval is not None and cval == expected_off:
            return le, re, NodeUnit(dim=ru.dim, scale=ru.scale, offset=Fraction(0), kind="linear", wildcard=False)
        return le, re, ru

    if lu.kind == "affine" or ru.kind == "affine":
        if lu.dim != ru.dim:
            raise UnitAlgebraError(
                "E_DIMENSIONAL_MISMATCH",
                f"Cannot combine affine temperature with dimension {ru.dim if lu.kind == 'affine' else lu.dim}",
            )
        # Combining affine temperature with linear delta_T of same dim
        aff = lu if lu.kind == "affine" else ru
        lin = ru if lu.kind == "affine" else lu
        ratio = _scale_ratio(lin.scale, aff.scale)
        if ratio != 1:
            if lu.kind == "affine":
                re = _mul_factor(re, ratio)
            else:
                le = _mul_factor(le, ratio)
            conversions.append(ScaleConversion(reason="affine_delta_scale", factor=str(ratio)))
        return le, re, aff

    # Standard linear additive alignment
    if lu.wildcard and ru.wildcard:
        return le, re, NodeUnit(DIM_ZERO, Fraction(1), wildcard=True)
    if lu.wildcard:
        return le, re, ru
    if ru.wildcard:
        return le, re, lu
    if lu.dim != ru.dim:
        raise UnitAlgebraError(
            "E_DIMENSIONAL_MISMATCH",
            f"Incompatible dimensions in {op}: {lu.dim} vs {ru.dim}",
        )
    ratio = _scale_ratio(ru.scale, lu.scale)
    if ratio != 1:
        re = _mul_factor(re, ratio)
        conversions.append(ScaleConversion(reason=f"{op}_scale", factor=str(ratio)))
    return le, re, lu


def _infer_expr(
    node: Expr,
    sym_units: Mapping[str, NodeUnit],
    conversions: list[ScaleConversion],
) -> tuple[Expr, NodeUnit]:
    if isinstance(node, Const):
        return node, NodeUnit(DIM_ZERO, Fraction(1), wildcard=True)

    if isinstance(node, Sym):
        if node.name in ("pi", "e", "e_euler"):
            return node, NodeUnit(DIM_ZERO, Fraction(1), wildcard=False)
        if node.name in sym_units:
            return node, sym_units[node.name]
        return node, NodeUnit(DIM_ZERO, Fraction(1), wildcard=False)

    if isinstance(node, Rand):
        return node, NodeUnit(DIM_ZERO, Fraction(1), wildcard=False)

    if isinstance(node, Unary):
        ae, au = _infer_expr(node.arg, sym_units, conversions)
        return Unary(op=node.op, arg=ae), au

    if isinstance(node, Binary):
        le, lu = _infer_expr(node.lhs, sym_units, conversions)
        re, ru = _infer_expr(node.rhs, sym_units, conversions)
        if node.op in ("add", "sub"):
            le, re, out_u = _align_additive(node.op, le, lu, re, ru, conversions)
            return Binary(op=node.op, lhs=le, rhs=re), out_u

        if node.op in ("mul", "div"):
            if lu.kind == "affine":
                le, lu = _affine_to_absolute(le, lu, conversions)
            if ru.kind == "affine":
                re, ru = _affine_to_absolute(re, ru, conversions)
            if node.op == "mul":
                new_dim = _dim_add(lu.dim, ru.dim)
                new_scale = (
                    lu.scale * ru.scale
                    if isinstance(lu.scale, Fraction) and isinstance(ru.scale, Fraction)
                    else float(lu.scale) * float(ru.scale)
                )
            else:
                new_dim = _dim_sub(lu.dim, ru.dim)
                new_scale = (
                    lu.scale / ru.scale
                    if isinstance(lu.scale, Fraction) and isinstance(ru.scale, Fraction)
                    else float(lu.scale) / float(ru.scale)
                )
            return (
                Binary(op=node.op, lhs=le, rhs=re),
                NodeUnit(dim=new_dim, scale=new_scale, wildcard=(lu.wildcard and ru.wildcard)),
            )

        if node.op == "pow":
            if lu.kind == "affine":
                le, lu = _affine_to_absolute(le, lu, conversions)
            if ru.kind == "affine":
                re, ru = _affine_to_absolute(re, ru, conversions)
            if not ru.wildcard and ru.dim != DIM_ZERO:
                raise UnitAlgebraError(
                    "E_DIMENSIONAL_MISMATCH",
                    f"Exponent must be dimensionless, got {ru.dim}",
                )
            if not ru.wildcard and ru.scale != 1:
                r_fac = _scale_ratio(ru.scale, Fraction(1))
                re = _mul_factor(re, r_fac)
                conversions.append(ScaleConversion(reason="pow_exp_scale", factor=str(r_fac)))
            if lu.wildcard or lu.dim == DIM_ZERO:
                if not lu.wildcard and lu.scale != 1:
                    l_fac = _scale_ratio(lu.scale, Fraction(1))
                    le = _mul_factor(le, l_fac)
                    conversions.append(ScaleConversion(reason="pow_base_scale", factor=str(l_fac)))
                return Binary(op="pow", lhs=le, rhs=re), NodeUnit(
                    DIM_ZERO, Fraction(1), wildcard=(lu.wildcard and ru.wildcard)
                )
            q = _extract_const_rational(re)
            if q is None:
                raise UnitAlgebraError(
                    "E_DIMENSIONAL_MISMATCH",
                    "Non-constant exponent on a dimensioned base is invalid",
                )
            if q.denominator != 1 and lu.scale != 1:
                l_fac = _scale_ratio(lu.scale, Fraction(1))
                le = _mul_factor(le, l_fac)
                conversions.append(ScaleConversion(reason="pow_fractional_base_si", factor=str(l_fac)))
                lu = NodeUnit(dim=lu.dim, scale=Fraction(1))
            new_dim = _dim_scale(lu.dim, q)
            if isinstance(lu.scale, Fraction) and q.denominator == 1:
                new_sc: Fraction | float = lu.scale ** q.numerator
            else:
                new_sc = Fraction(1)
            return Binary(op="pow", lhs=le, rhs=re), NodeUnit(dim=new_dim, scale=new_sc)

    if isinstance(node, Call):
        fn = node.fn.lower()
        inferred = [_infer_expr(a, sym_units, conversions) for a in node.args]

        if fn in _TRANSCENDENTAL_FUNCS:
            new_args: list[Expr] = []
            for ae, au in inferred:
                if au.kind == "affine":
                    ae, au = _affine_to_absolute(ae, au, conversions)
                if not au.wildcard and au.dim != DIM_ZERO:
                    raise UnitAlgebraError(
                        "E_DIMENSIONAL_MISMATCH",
                        f"Function {node.fn}() requires dimensionless argument, got {au.dim}",
                    )
                if not au.wildcard and au.scale != 1:
                    fac = _scale_ratio(au.scale, Fraction(1))
                    ae = _mul_factor(ae, fac)
                    conversions.append(ScaleConversion(reason=f"{fn}_arg_scale", factor=str(fac)))
                new_args.append(ae)
            return Call(fn=node.fn, args=tuple(new_args)), NodeUnit(DIM_ZERO, Fraction(1))

        if fn == "sqrt" and len(inferred) == 1:
            ae, au = inferred[0]
            if au.kind == "affine":
                ae, au = _affine_to_absolute(ae, au, conversions)
            new_dim = _dim_scale(au.dim, Fraction(1, 2))
            if au.scale == 1:
                new_sc = Fraction(1)
            elif isinstance(au.scale, Fraction):
                sq = _is_perfect_rational_square(au.scale)
                if sq is not None:
                    new_sc = sq
                else:
                    ae = _mul_factor(ae, au.scale)
                    conversions.append(ScaleConversion(reason="sqrt_base_si", factor=str(au.scale)))
                    new_sc = Fraction(1)
            else:
                fac = _scale_ratio(au.scale, Fraction(1))
                ae = _mul_factor(ae, fac)
                conversions.append(ScaleConversion(reason="sqrt_base_si", factor=str(fac)))
                new_sc = Fraction(1)
            return Call(fn=node.fn, args=(ae,)), NodeUnit(dim=new_dim, scale=new_sc, wildcard=au.wildcard)

        if fn in ("abs", "fabs") and len(inferred) == 1:
            ae, au = inferred[0]
            if au.kind == "affine":
                ae, au = _affine_to_absolute(ae, au, conversions)
            return Call(fn=node.fn, args=(ae,)), au

        if fn in ("min", "max") and len(inferred) >= 2:
            acc_e, acc_u = inferred[0]
            aligned = [acc_e]
            for ae, au in inferred[1:]:
                acc_e, ae, acc_u = _align_additive(fn, acc_e, acc_u, ae, au, conversions)
                aligned[0] = acc_e
                aligned.append(ae)
            return Call(fn=node.fn, args=tuple(aligned)), acc_u

        if fn == "clamp" and len(inferred) == 3:
            xe, xu = inferred[0]
            loe, lou = inferred[1]
            hie, hiu = inferred[2]
            xe, loe, xu = _align_additive("clamp", xe, xu, loe, lou, conversions)
            xe, hie, xu = _align_additive("clamp", xe, xu, hie, hiu, conversions)
            return Call(fn=node.fn, args=(xe, loe, hie)), xu

        if fn == "pow" and len(inferred) == 2:
            b_node, b_u = _infer_expr(Binary(op="pow", lhs=node.args[0], rhs=node.args[1]), sym_units, conversions)
            return b_node, b_u

        if fn == "hill_eq" and len(inferred) == 3:
            xe, xu = inferred[0]
            ke, ku = inferred[1]
            ne, nu = inferred[2]
            xe, ke, _ = _align_additive("hill_eq", xe, xu, ke, ku, conversions)
            if not nu.wildcard and nu.dim != DIM_ZERO:
                raise UnitAlgebraError("E_DIMENSIONAL_MISMATCH", "hill_eq exponent must be dimensionless")
            return Call(fn=node.fn, args=(xe, ke, ne)), NodeUnit(DIM_ZERO, Fraction(1))

        if fn == "michaelis_menten" and len(inferred) == 3:
            se, su = inferred[0]
            ve, vu = inferred[1]
            ke, ku = inferred[2]
            se, ke, _ = _align_additive("michaelis_menten", se, su, ke, ku, conversions)
            return Call(fn=node.fn, args=(se, ve, ke)), vu

        if fn == "kl_term" and len(inferred) == 2:
            args_out: list[Expr] = []
            for ae, au in inferred:
                if not au.wildcard and au.dim != DIM_ZERO:
                    raise UnitAlgebraError("E_DIMENSIONAL_MISMATCH", "kl_term requires dimensionless arguments")
                if not au.wildcard and au.scale != 1:
                    fac = _scale_ratio(au.scale, Fraction(1))
                    ae = _mul_factor(ae, fac)
                    conversions.append(ScaleConversion(reason="kl_term_scale", factor=str(fac)))
                args_out.append(ae)
            return Call(fn=node.fn, args=tuple(args_out)), NodeUnit(DIM_ZERO, Fraction(1))

        if fn.startswith("rand_"):
            return node, NodeUnit(DIM_ZERO, Fraction(1))

        return Call(fn=node.fn, args=tuple(a for a, _ in inferred)), NodeUnit(DIM_ZERO, Fraction(1))

    if isinstance(node, Cond):
        p = _infer_pred(node.pred, sym_units, conversions)
        te, tu = _infer_expr(node.then_expr, sym_units, conversions)
        ee, eu = _infer_expr(node.else_expr, sym_units, conversions)
        te, ee, out_u = _align_additive("if", te, tu, ee, eu, conversions)
        return Cond(pred=p, then_expr=te, else_expr=ee), out_u

    return node, NodeUnit(DIM_ZERO, Fraction(1), wildcard=True)


def build_symbol_unit_map(
    units_by_symbol: Mapping[str, str],
    *,
    si_mode: bool = False,
) -> dict[str, NodeUnit]:
    """Parse a symbol->unit_label mapping into `NodeUnit` entries."""
    out: dict[str, NodeUnit] = {}
    for name, label in units_by_symbol.items():
        up = parse_unit_checked(label)
        if si_mode:
            out[name] = NodeUnit(dim=up.dim, scale=Fraction(1), offset=Fraction(0), kind="linear")
        else:
            out[name] = NodeUnit(dim=up.dim, scale=up.scale, offset=up.offset, kind=up.kind)
    return out


def rewrite_expression_units(
    expr_or_text: Expr | str,
    target_unit: NodeUnit | UnitParse | str | None,
    symbol_units: Mapping[str, NodeUnit],
    *,
    render_dialect: str = "formal",
) -> UnitRewriteResult:
    """Infer dimensions & scales for an expression and insert exact rational conversion factors."""
    ast_node = parse_expr(expr_or_text, "formal") if isinstance(expr_or_text, str) else expr_or_text
    conversions: list[ScaleConversion] = []
    rewritten, inferred = _infer_expr(ast_node, symbol_units, conversions)

    target_nu: NodeUnit | None
    if target_unit is None:
        target_nu = None
    elif isinstance(target_unit, NodeUnit):
        target_nu = target_unit
    elif isinstance(target_unit, UnitParse):
        target_nu = NodeUnit(
            dim=target_unit.dim,
            scale=target_unit.scale,
            offset=target_unit.offset,
            kind=target_unit.kind,
        )
    else:
        up = parse_unit_checked(target_unit)
        target_nu = NodeUnit(dim=up.dim, scale=up.scale, offset=up.offset, kind=up.kind)

    final_unit = inferred
    if target_nu is not None:
        if inferred.wildcard:
            final_unit = target_nu
        else:
            if inferred.dim != target_nu.dim:
                raise UnitAlgebraError(
                    "E_DIMENSIONAL_MISMATCH",
                    f"RHS dimension {inferred.dim} does not match target dimension {target_nu.dim}",
                )
            if inferred.kind == "affine" and target_nu.kind == "linear":
                rewritten, inferred = _affine_to_absolute(rewritten, inferred, conversions)
            if inferred.kind == "linear" and target_nu.kind == "affine":
                # Convert to Kelvin first, then subtract target offset and divide by target scale
                to_k = _scale_ratio(inferred.scale, Fraction(1))
                if to_k != 1:
                    rewritten = _mul_factor(rewritten, to_k)
                    conversions.append(ScaleConversion(reason="target_affine_to_k", factor=str(to_k)))
                if target_nu.offset != 0:
                    rewritten = Binary(op="sub", lhs=rewritten, rhs=_const_node(target_nu.offset))
                    conversions.append(ScaleConversion(reason="target_affine_offset", factor=f"-{target_nu.offset}"))
                inv_sc = _scale_ratio(Fraction(1), target_nu.scale)
                if inv_sc != 1:
                    rewritten = _mul_factor(rewritten, inv_sc)
                    conversions.append(ScaleConversion(reason="target_affine_scale", factor=str(inv_sc)))
                final_unit = target_nu
            else:
                ratio = _scale_ratio(inferred.scale, target_nu.scale)
                if ratio != 1:
                    rewritten = _mul_factor(rewritten, ratio)
                    conversions.append(ScaleConversion(reason="assignment_scale", factor=str(ratio)))
                final_unit = target_nu

    rendered = render_expr(rewritten, render_dialect)
    return UnitRewriteResult(
        expr=rewritten,
        rendered=rendered,
        unit=final_unit,
        conversions=tuple(conversions),
        changed=bool(conversions),
    )


def rewrite_model_body_units(
    symbol_units_map: Mapping[str, str],
    *,
    independent_var: str | None,
    lets: Sequence[tuple[str, str]],
    dynamics: Sequence[tuple[str, str, str]],
    observables: Sequence[tuple[str, str]],
    render_dialect: str = "sci_text",
) -> tuple[dict[str, str], dict[str, str], dict[str, str], list[dict[str, str]]]:
    """Apply unit scale rewriting across a SciIR ModelBodyDraft (used by staged_synthesizer & nl).

    `dynamics` entries are `(target, semantics, expr_text)`.
    Returns `(rewritten_lets, rewritten_dynamics, rewritten_observables, ledger_entries)`.
    """
    sym_units = build_symbol_unit_map(symbol_units_map, si_mode=False)
    t_unit = sym_units.get(independent_var) if independent_var else None

    out_lets: dict[str, str] = {}
    out_dyn: dict[str, str] = {}
    out_obs: dict[str, str] = {}
    ledger: list[dict[str, str]] = []

    for name, expr_text in lets:
        target = sym_units.get(name)
        res = rewrite_expression_units(expr_text, target, sym_units, render_dialect=render_dialect)
        out_lets[name] = res.rendered
        if name not in sym_units:
            sym_units[name] = res.unit
        if res.changed:
            ledger.append({
                "target": name,
                "kind": "let",
                "factors": ", ".join(c.factor for c in res.conversions),
            })

    for target_name, semantics, expr_text in dynamics:
        target_u = sym_units.get(target_name)
        if semantics == "DERIVATIVE" and target_u is not None and t_unit is not None:
            sc = (
                target_u.scale / t_unit.scale
                if isinstance(target_u.scale, Fraction) and isinstance(t_unit.scale, Fraction)
                else float(target_u.scale) / float(t_unit.scale)
            )
            eff_target: NodeUnit | None = NodeUnit(
                dim=_dim_sub(target_u.dim, t_unit.dim),
                scale=sc,
                kind="linear",
            )
        elif semantics == "RESIDUAL":
            eff_target = None
        else:
            eff_target = target_u
        res = rewrite_expression_units(expr_text, eff_target, sym_units, render_dialect=render_dialect)
        out_dyn[target_name] = res.rendered
        if res.changed:
            ledger.append({
                "target": target_name,
                "kind": "dynamic",
                "factors": ", ".join(c.factor for c in res.conversions),
            })

    for target_name, expr_text in observables:
        target_u = sym_units.get(target_name)
        res = rewrite_expression_units(expr_text, target_u, sym_units, render_dialect=render_dialect)
        out_obs[target_name] = res.rendered
        if res.changed:
            ledger.append({
                "target": target_name,
                "kind": "observable",
                "factors": ", ".join(c.factor for c in res.conversions),
            })

    return out_lets, out_dyn, out_obs, ledger
