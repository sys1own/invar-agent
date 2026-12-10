"""Tier-0 Z3 SMT consistency check of verification-contract invariants.

Each invariant is a small Python boolean expression over sandbox observables
(``telemetry['k']``, ``state[i]``, ``initial[i]``, ``trace_max[i]``, ...).
We translate the conjunction of a contract's invariants into Z3 over the
reals, treating every distinct observable term as a free variable. If the
conjunction is UNSAT the contract is self-contradictory and no simulation
can ever satisfy it, so the run is refused *before* any code executes.
"""

from __future__ import annotations

import ast
import re
import unicodedata
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Tuple

try:  # pragma: no cover - import guard
    import z3  # type: ignore
    HAVE_Z3 = True
except Exception:  # noqa: BLE001
    z3 = None  # type: ignore
    HAVE_Z3 = False


_CMP_OPS = {ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b, ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b}


def _apply_cmp_chain(left_val: Any, node: ast.Compare, term_fn: Any) -> Any:
    parts = []
    left = left_val
    for op, comp in zip(node.ops, node.comparators):
        fn = _CMP_OPS.get(type(op))
        if fn is None:
            raise ValueError("unsupported comparison")
        right = term_fn(comp)
        parts.append(fn(left, right))
        left = right
    return z3.And(*parts) if len(parts) > 1 else parts[0]


@dataclass
class SMTReport:
    satisfiable: bool
    checked: int
    untranslatable: List[str] = field(default_factory=list)
    unsat_core: List[str] = field(default_factory=list)
    engine: str = "z3"
    status: Literal["SAT", "UNSAT", "UNKNOWN"] = "SAT"
    inexact: bool = False


class _Translator:
    def __init__(self) -> None:
        self.vars: Dict[str, "z3.ArithRef"] = {}
        self._fresh = 0

    def _var(self, key: str):
        return self.vars.setdefault(key, z3.Real(key))

    def _opaque(self):
        self._fresh += 1
        return z3.Real(f"__opaque_{self._fresh}")

    def term(self, node: ast.AST):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return z3.RealVal(repr(float(node.value)))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -self.term(node.operand)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            return self.term(node.operand)
        if isinstance(node, ast.BinOp):
            l, r = self.term(node.left), self.term(node.right)
            if isinstance(node.op, ast.Add): return l + r
            if isinstance(node.op, ast.Sub): return l - r
            if isinstance(node.op, ast.Mult): return l * r
            if isinstance(node.op, ast.Div): return l / r
            return self._opaque()
        if isinstance(node, (ast.Subscript, ast.Name, ast.Attribute)):
            return self._var(ast.unparse(node))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            if name == "abs" and len(node.args) == 1:
                x = self.term(node.args[0])
                return z3.If(x >= 0, x, -x)
            if name in ("min", "max") and len(node.args) == 2:
                a, b = self.term(node.args[0]), self.term(node.args[1])
                return z3.If(a <= b, a, b) if name == "min" else z3.If(a >= b, a, b)
            return self._var(ast.unparse(node))
        raise ValueError(f"untranslatable term {ast.unparse(node)!r}")

    def formula(self, node: ast.AST):
        if isinstance(node, ast.BoolOp):
            parts = [self.formula(v) for v in node.values]
            return z3.And(*parts) if isinstance(node.op, ast.And) else z3.Or(*parts)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return z3.Not(self.formula(node.operand))
        if isinstance(node, ast.Compare):
            return _apply_cmp_chain(self.term(node.left), node, self.term)
        if isinstance(node, ast.Constant) and isinstance(node.value, bool):
            return z3.BoolVal(node.value)
        raise ValueError(f"untranslatable formula {ast.unparse(node)!r}")


def _q_from_num(val: int | float | Fraction) -> "z3.ArithRef":
    fr = val if isinstance(val, Fraction) else Fraction(str(val))
    return z3.Q(fr.numerator, fr.denominator)


class _NonlinearTranslator(_Translator):
    """Exact polynomial / rational / sqrt translator with opaque fallback marking `inexact`."""

    def __init__(self, var_scale: Optional[Dict[str, Tuple[Fraction, Fraction]]] = None) -> None:
        super().__init__()
        self.inexact: bool = False
        self._local_inexact: bool = False
        self._local_side: List[Any] = []
        self._sqrt_counter: int = 0
        self._var_scale: Dict[str, Tuple[Fraction, Fraction]] = dict(var_scale or {})
        self._pi_var: Any = None

    def _mark_inexact(self) -> None:
        self.inexact = True
        self._local_inexact = True

    def _pi_enclosure(self) -> Any:
        self._mark_inexact()
        if self._pi_var is None:
            self._pi_var = z3.Real("__const_pi")
        self._local_side.extend([self._pi_var >= z3.Q(314159265358979, 10**14), self._pi_var <= z3.Q(314159265358980, 10**14)])
        return self._pi_var

    @staticmethod
    def _static_int_exp(node: ast.AST) -> Optional[int]:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            try:
                f = float(node.value)
                return int(f) if f.is_integer() else None
            except (ValueError, OverflowError):
                return None
        return None

    def _pow_term(self, left: ast.AST, right: ast.AST) -> Any:
        exp_val = self._static_int_exp(right)
        if exp_val is not None and 0 <= exp_val <= 8:
            base = self.term(left)
            if exp_val == 0:
                return z3.RealVal(1)
            res = base
            for _ in range(exp_val - 1):
                res = res * base
            return res
        self.term(left); self.term(right); self._mark_inexact()
        return self._opaque()

    def _call_name(self, func: ast.AST) -> Optional[str]:
        if isinstance(func, ast.Name): return func.id
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "math": return func.attr
        return None

    def term(self, node: ast.AST):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            import math as _math
            if not _math.isfinite(float(node.value)):
                raise ValueError(f"non-finite constant {node.value!r}")
            return _q_from_num(node.value)
        if isinstance(node, ast.Name):
            if node.id == "pi" and node.id not in self._var_scale:
                return self._pi_enclosure()
            v = self._var(node.id)
            if node.id in self._var_scale:
                scale, offset = self._var_scale[node.id]
                if offset != 0: v = v - _q_from_num(offset)
                if scale != 1: v = v / _q_from_num(scale)
            return v
        if isinstance(node, ast.Attribute):
            return self._pi_enclosure() if (isinstance(node.value, ast.Name) and node.value.id == "math" and node.attr == "pi") else self._var(ast.unparse(node))
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow): return self._pow_term(node.left, node.right)
            if isinstance(node.op, ast.Div):
                l, r = self.term(node.left), self.term(node.right)
                den_val = self._static_int_exp(node.right)
                if den_val is None or den_val == 0:
                    self._local_side.append(r != z3.RealVal(0))
                return l / r
            if isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
                return super().term(node)
            self.term(node.left); self.term(node.right); self._mark_inexact()
            return self._opaque()
        if isinstance(node, ast.IfExp):
            return z3.If(self.formula(node.test), self.term(node.body), self.term(node.orelse))
        if isinstance(node, ast.Call):
            cname = self._call_name(node.func)
            if cname in ("abs", "fabs") and len(node.args) == 1:
                x = self.term(node.args[0])
                return z3.If(x >= 0, x, -x)
            if cname == "sqrt" and len(node.args) == 1:
                arg = self.term(node.args[0])
                self._sqrt_counter += 1
                s = z3.Real(f"__sqrt_{self._sqrt_counter}")
                self._local_side.extend([s >= 0, s * s == arg])
                return s
            if cname == "pow" and len(node.args) == 2:
                return self._pow_term(node.args[0], node.args[1])
            if cname in ("min", "max") and len(node.args) >= 2:
                vals = [self.term(a) for a in node.args]
                acc = vals[0]
                for nxt in vals[1:]:
                    acc = z3.If(acc <= nxt, acc, nxt) if cname == "min" else z3.If(acc >= nxt, acc, nxt)
                return acc
            for a in node.args:
                try: self.term(a)
                except Exception: pass
            self._mark_inexact()
            return self._opaque()
        return super().term(node)

    def translate_constraint(self, node: ast.AST) -> Tuple[Any, bool]:
        self._local_side, self._local_inexact = [], False
        f = self.formula(node)
        return (z3.And(f, *self._local_side) if self._local_side else f), self._local_inexact


def _check_invariants_consistent_locked(assertions: List[str], timeout_ms: int = 2000) -> SMTReport:
    from ..runtime.isolation import is_on_z3_thread
    assert is_on_z3_thread()
    tr, solver = _NonlinearTranslator(), z3.Solver()
    solver.set("timeout", timeout_ms)
    untranslatable: List[str] = []
    labels: Dict[str, str] = {}
    checked = 0
    for idx, text in enumerate(assertions):
        try:
            f, _ = tr.translate_constraint(ast.parse(text, mode="eval").body)
        except Exception:  # noqa: BLE001 - leave to concolic post-run check
            untranslatable.append(text); continue
        label = f"inv_{idx}"
        labels[label] = text
        solver.assert_and_track(f, z3.Bool(label))
        checked += 1
    if checked == 0:
        return SMTReport(satisfiable=True, checked=0, untranslatable=untranslatable,
                         status="UNKNOWN" if untranslatable else "SAT", inexact=bool(untranslatable))
    result = solver.check()
    if result == z3.unsat:
        core = [labels.get(str(c), str(c)) for c in solver.unsat_core()]
        return SMTReport(satisfiable=False, checked=checked, untranslatable=untranslatable, unsat_core=core, status="UNSAT")
    if result == z3.unknown or tr.inexact or untranslatable:
        return SMTReport(satisfiable=True, checked=checked, untranslatable=untranslatable, status="UNKNOWN", inexact=True)
    return SMTReport(satisfiable=True, checked=checked, untranslatable=untranslatable, status="SAT")


def check_invariants_consistent(assertions: List[str], timeout_ms: int = 2000) -> SMTReport:
    """Return whether the conjunction of ``assertions`` is satisfiable."""
    if not HAVE_Z3:
        return SMTReport(satisfiable=True, checked=0, untranslatable=list(assertions), engine="unavailable", status="UNKNOWN", inexact=True)
    from ..runtime.isolation import run_on_z3_thread
    return run_on_z3_thread(_check_invariants_consistent_locked, assertions, timeout_ms)


_ASSIGN_EQ_RE = re.compile(r"(?<![<>!=])=(?!=)")


def _normalize_surface_expr(text: str) -> str:
    s = unicodedata.normalize("NFC", text or "").strip()
    s = s.replace("^", "**").replace("&&", " and ").replace("||", " or ")
    s = _ASSIGN_EQ_RE.sub("==", s)
    s = re.sub(r"\btrue\b", "True", s)
    s = re.sub(r"\bfalse\b", "False", s)
    return s


def _normalize_ws(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text or "").split())


def _is_prompt_grounded(quote: str, expr_text: str, prompt_nfc: str) -> bool:
    if not prompt_nfc:
        return True
    q_norm = _normalize_ws(quote)
    p_norm = _normalize_ws(prompt_nfc)
    if q_norm:
        return q_norm in p_norm
    nums = re.findall(r"(?<![A-Za-z0-9_])[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?", expr_text or "")
    return bool(nums) and all(n in p_norm for n in nums)


def _atomize_ast(node: ast.AST) -> List[ast.AST]:
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        out: List[ast.AST] = []
        for v in node.values:
            out.extend(_atomize_ast(v))
        return out
    if isinstance(node, ast.Compare) and len(node.ops) > 1:
        if all(isinstance(c, (ast.Name, ast.Constant, ast.UnaryOp)) for c in [node.left, *node.comparators[:-1]]):
            parts: List[ast.AST] = []
            left = node.left
            for op, comp in zip(node.ops, node.comparators):
                parts.append(ast.Compare(left=left, ops=[op], comparators=[comp]))
                left = comp
            return parts
    return [node]


@dataclass(frozen=True)
class BlueprintSMTResult:
    status: Literal["SAT", "UNSAT", "UNKNOWN", "NOT_APPLICABLE"]
    exact: bool
    inexact: bool
    checked: int
    core_ids: Tuple[str, ...] = ()
    core_items: Tuple[Dict[str, str], ...] = ()
    core_minimal: bool = False
    skipped: Tuple[str, ...] = ()


@dataclass(frozen=True)
class _CandidateConstraint:
    cid: str
    expr_str: str
    source_quote: str
    node: Optional[ast.AST] = None
    claim_unit: Any = None
    direct_bounds: Optional[Tuple[str, str, Fraction]] = None  # (sym, op, si_val)


def _collect_free_names(node: ast.AST, declared: set[str]) -> set[str]:
    names: set[str] = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and n.id in declared:
            names.add(n.id)
    return names


def _build_si_term(
    side_ast: ast.AST,
    tr: _NonlinearTranslator,
    sym_names: set[str],
    raw_sym_nodes: Mapping[str, Any],
    unit_parser: Any,
    override_unit: Any = None,
) -> Tuple[Any, Any]:
    """Translate a side AST expression to SI Z3 ArithRef using declared symbol units."""
    from ..ir.expr_ast import parse_expr, render_expr
    from ..ir.unit_algebra import NodeUnit, _infer_expr, rewrite_expression_units

    free = _collect_free_names(side_ast, sym_names)
    if not free:
        val = tr.term(side_ast)
        nu = override_unit
        if nu is None or getattr(nu, "wildcard", False):
            return val, nu
        scale = Fraction(str(nu.scale)) if not isinstance(nu.scale, Fraction) else nu.scale
        offset = Fraction(str(nu.offset)) if not isinstance(nu.offset, Fraction) else nu.offset
        if getattr(nu, "kind", "linear") == "affine":
            return val * _q_from_num(scale) + _q_from_num(offset), nu
        return val * _q_from_num(scale), nu

    if isinstance(side_ast, ast.Name) and side_ast.id in raw_sym_nodes:
        nu = raw_sym_nodes[side_ast.id]
        if override_unit is not None and not getattr(override_unit, "wildcard", False) and nu.dim != override_unit.dim:
            raise ValueError(f"dimension mismatch for {side_ast.id!r}")
        return tr._var(side_ast.id), nu

    text_raw = ast.unparse(side_ast)
    try:
        expr_ast = parse_expr(text_raw, "formal")
        _node, inferred = _infer_expr(expr_ast, raw_sym_nodes, [])
    except Exception:
        if all(raw_sym_nodes[n].scale == 1 and raw_sym_nodes[n].kind == "linear" for n in free if n in raw_sym_nodes):
            inferred = NodeUnit(dim=tuple(Fraction(0) for _ in range(7)), scale=Fraction(1), wildcard=True)  # type: ignore[arg-type]
            return tr.term(side_ast), inferred
        raise
    if override_unit is not None and not getattr(override_unit, "wildcard", False):
        if not getattr(inferred, "wildcard", False) and inferred.dim != override_unit.dim:
            raise ValueError("dimension mismatch in comparison")
        target_dim = override_unit.dim
    else:
        target_dim = inferred.dim

    if not getattr(inferred, "wildcard", False):
        si_target = NodeUnit(dim=target_dim, scale=Fraction(1), offset=Fraction(0), kind="linear")
        rew = rewrite_expression_units(expr_ast, si_target, raw_sym_nodes, render_dialect="formal")
        si_ast = ast.parse(render_expr(rew.expr, "formal").replace("^", "**"), mode="eval").body
        return tr.term(si_ast), inferred

    if override_unit is not None and not getattr(override_unit, "wildcard", False):
        return tr.term(side_ast) * _q_from_num(override_unit.scale), inferred
    return tr.term(side_ast), inferred


def _translate_bp_formula(
    node: ast.AST, tr: _NonlinearTranslator, sym_names: set[str],
    raw_sym_nodes: Mapping[str, Any], claim_unit_node: Any,
) -> Any:
    from ..ir.units import parse_unit

    if isinstance(node, ast.BoolOp):
        parts = [_translate_bp_formula(v, tr, sym_names, raw_sym_nodes, claim_unit_node) for v in node.values]
        return z3.And(*parts) if isinstance(node.op, ast.And) else z3.Or(*parts)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return z3.Not(_translate_bp_formula(node.operand, tr, sym_names, raw_sym_nodes, claim_unit_node))
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return z3.BoolVal(node.value)
    if isinstance(node, ast.Compare):
        parts: List[Any] = []
        left = node.left
        for op, right in zip(node.ops, node.comparators):
            fn = _CMP_OPS.get(type(op))
            if fn is None:
                raise ValueError("unsupported comparison")
            l_free, r_free = bool(_collect_free_names(left, sym_names)), bool(_collect_free_names(right, sym_names))
            if l_free and not r_free:
                l_z3, l_nu = _build_si_term(left, tr, sym_names, raw_sym_nodes, parse_unit, claim_unit_node)
                r_z3, _ = _build_si_term(right, tr, sym_names, raw_sym_nodes, parse_unit, claim_unit_node if claim_unit_node is not None else l_nu)
            elif r_free and not l_free:
                r_z3, r_nu = _build_si_term(right, tr, sym_names, raw_sym_nodes, parse_unit, claim_unit_node)
                l_z3, _ = _build_si_term(left, tr, sym_names, raw_sym_nodes, parse_unit, claim_unit_node if claim_unit_node is not None else r_nu)
            else:
                l_z3, l_nu = _build_si_term(left, tr, sym_names, raw_sym_nodes, parse_unit, claim_unit_node)
                r_z3, r_nu = _build_si_term(right, tr, sym_names, raw_sym_nodes, parse_unit, claim_unit_node)
                if l_free and r_free and not getattr(l_nu, "wildcard", False) and not getattr(r_nu, "wildcard", False) and l_nu.dim != r_nu.dim:
                    raise ValueError("incompatible dimensions in comparison")
            parts.append(fn(l_z3, r_z3))
            left = right
        return z3.And(*parts) if len(parts) > 1 else parts[0]
    raise ValueError(f"untranslatable formula {ast.unparse(node)!r}")


def _extract_blueprint_candidates(blueprint: Any, prompt_nfc: str) -> Tuple[List[_CandidateConstraint], List[str], Dict[str, Any]]:
    from ..ir.unit_algebra import NodeUnit
    from ..ir.units import DIM_ZERO, UnitError, parse_unit
    from .claim_ledger import is_design_request

    sym_units: Dict[str, Any] = {}
    raw_sym_nodes: Dict[str, Any] = {}
    skipped: List[str] = []
    for s in getattr(blueprint, "symbols", ()) or ():
        u_lbl = (getattr(s, "unit", "") or "").strip() or "1"
        try:
            up = parse_unit(u_lbl)
            sym_units[s.name] = up
            sc = up.scale if isinstance(up.scale, Fraction) else Fraction(str(up.scale))
            off = up.offset if isinstance(up.offset, Fraction) else Fraction(str(up.offset))
            raw_sym_nodes[s.name] = NodeUnit(dim=up.dim, scale=sc, offset=off, kind=up.kind)
        except UnitError:
            sym_units[s.name] = None
            raw_sym_nodes[s.name] = NodeUnit(dim=DIM_ZERO, scale=Fraction(1), wildcard=True)
            skipped.append(f"sym_unit:{s.name}")

    time_varying = {s.name: getattr(s, "role", "") in {"input_signal", "state"} for s in getattr(blueprint, "symbols", ()) or ()}
    has_dynamical = any(getattr(eq, "form", "") in {"ode", "discrete_recurrence", "fixed_point_map"} for eq in (getattr(blueprint, "equations", ()) or ())) or bool(getattr(blueprint, "families", ()) or ())
    qkind = str(getattr(blueprint, "question_kind", "") or "")
    refusing = str(getattr(blueprint, "feasibility_verdict", "") or "") == "REFUSED_IMPOSSIBLE"
    ordered = (qkind == "EXISTENTIAL" or refusing) and not has_dynamical and is_design_request(prompt_nfc)
    admitted_roles = {"OPERATING_DOMAIN", "BUILDER_SOFTWARE_REQUIREMENT", "DEFINITIONAL_IDENTITY"} | ({"HYPOTHESIS_CLAIM"} if qkind == "DESIGN" else set())
    cands: List[_CandidateConstraint] = []
    grounded_item_syms: set[str] = set()

    for item in getattr(blueprint, "intent_items", ()) or ():
        design = ordered and (refusing or getattr(item, "quantifier", "") == "exists_domain")  # a false asserted hypothesis stays a falsification
        if getattr(item, "role", "") not in admitted_roles and not (design and item.role == "HYPOTHESIS_CLAIM"): continue
        expr_str, quote = getattr(item, "predicate_expr", "") or "", getattr(item, "source_quote", "") or ""
        if not _is_prompt_grounded(quote, expr_str, prompt_nfc): continue
        u_str, claim_nu = (getattr(item, "unit", "") or "").strip(), None
        if u_str:
            try:
                cu = parse_unit(u_str)
                sc = cu.scale if isinstance(cu.scale, Fraction) else Fraction(str(cu.scale))
                off = cu.offset if isinstance(cu.offset, Fraction) else Fraction(str(cu.offset))
                claim_nu = NodeUnit(dim=cu.dim, scale=sc, offset=off, kind=cu.kind)
            except UnitError:
                skipped.append(f"item_unit:{item.id}"); continue
        try:
            body = ast.parse(_normalize_surface_expr(expr_str), mode="eval").body
        except SyntaxError:
            skipped.append(f"item_parse:{item.id}"); continue
        # In a model that runs in time, a signal or state takes different values at different times ("2 for the first
        # 30 minutes, 0 after"): equalities on it are not simultaneous constraints and cannot contradict each other.
        # Likewise a statement made about part of the time axis only ("window", "eventually", "at_end").
        if getattr(blueprint, "independent_var", "") and (
                getattr(item, "time_scope", "none") in {"window", "eventually", "at_end"}
                or any(isinstance(n, ast.Name) and time_varying.get(n.id) for n in ast.walk(body))):
            skipped.append(f"time_varying_item:{item.id}"); continue
        grounded_item_syms.update(n.id for n in ast.walk(body) if isinstance(n, ast.Name))
        atoms = _atomize_ast(body)
        for idx, atom in enumerate(atoms):
            cid = item.id if len(atoms) == 1 else f"{item.id}__{idx + 1}"
            expr_disp = expr_str if len(atoms) == 1 else ast.unparse(atom)
            cands.append(_CandidateConstraint(cid=cid, expr_str=expr_disp, source_quote=quote or expr_disp, node=atom, claim_unit=claim_nu))

    for eq in getattr(blueprint, "equations", ()) or ():
        form = getattr(eq, "form", "")
        if form not in {"algebraic_explicit", "implicit_residual"} or (getattr(eq, "regime_condition", "") or "").strip(): continue
        lhs, rhs = (getattr(eq, "lhs", "") or "").strip(), (getattr(eq, "rhs", "") or "").strip()
        if not lhs or not rhs or lhs.startswith("d(") or "[" in lhs: continue
        eq_text = f"0 == ({rhs})" if form == "implicit_residual" and lhs == "0" else f"({lhs}) == ({rhs})"
        try:
            body = ast.parse(_normalize_surface_expr(eq_text), mode="eval").body
        except SyntaxError:
            skipped.append(f"eq_parse:{eq.id}"); continue
        cands.append(_CandidateConstraint(cid=eq.id, expr_str=f"{lhs} = {rhs}", source_quote=f"{lhs} = {rhs}", node=body, claim_unit=None))

    p_norm = _normalize_ws(prompt_nfc)
    for s in getattr(blueprint, "symbols", ()) or ():
        if getattr(s, "provenance", "") != "user_explicit": continue
        up = sym_units.get(s.name)
        if up is None: continue
        sym_in_prompt = (not prompt_nfc) or (re.search(rf"\b{re.escape(s.name)}\b", p_norm) is not None) or (s.name in grounded_item_syms)

        def _try_bound(field_name: str, val_str: str, op_str: str) -> None:
            vs = (val_str or "").strip()
            if not vs or (prompt_nfc and vs not in prompt_nfc and _normalize_ws(vs) not in p_norm): return
            try:
                num_ast = ast.parse(_normalize_surface_expr(vs), mode="eval").body
                if isinstance(num_ast, ast.UnaryOp) and isinstance(num_ast.op, ast.USub) and isinstance(num_ast.operand, ast.Constant):
                    val = -Fraction(str(num_ast.operand.value))
                elif isinstance(num_ast, ast.Constant) and isinstance(num_ast.value, (int, float)) and not isinstance(num_ast.value, bool):
                    val = Fraction(str(num_ast.value))
                else:
                    return
                si_val = up.to_si_rational(val)
            except Exception:
                skipped.append(f"sym_bound:{s.name}:{field_name}"); return
            quote_lbl = f"{s.name} {op_str} {vs}" + (f" {s.unit}" if s.unit and s.unit != "1" else "")
            cands.append(_CandidateConstraint(cid=f"sym_{s.name}_{field_name}", expr_str=f"{s.name} {op_str} {vs}", source_quote=quote_lbl, direct_bounds=(s.name, op_str, si_val)))

        _try_bound("domain_low", getattr(s, "domain_low", ""), ">=")
        _try_bound("domain_high", getattr(s, "domain_high", ""), "<=")
        if getattr(s, "role", "") in {"parameter", "constant"} or (not has_dynamical and getattr(s, "role", "") == "state"):
            _try_bound("value_expr", getattr(s, "value_expr", ""), "==")
        pos = getattr(s, "positivity", "unspecified")
        if pos in {"positive", "nonnegative"} and sym_in_prompt and up.kind == "linear":
            op_p = ">" if pos == "positive" else ">="
            cands.append(_CandidateConstraint(cid=f"sym_{s.name}_{pos}", expr_str=f"{s.name} {op_p} 0", source_quote=f"{s.name} {op_p} 0", direct_bounds=(s.name, op_p, Fraction(0))))
    return cands, skipped, raw_sym_nodes


def _quickxplain(is_unsat: Callable[[Tuple[int, ...]], bool], bg: Tuple[int, ...], cands: Tuple[int, ...]) -> List[int]:
    # Module level on purpose: a nested recursive function is a reference cycle, which keeps the Z3
    # formulas behind ``is_unsat`` alive past the actor task and lets another thread finalize them.
    if not cands or is_unsat(bg):
        return []
    if len(cands) == 1:
        return list(cands)
    mid = len(cands) // 2
    first = _quickxplain(is_unsat, bg + cands[mid:], cands[:mid])
    return first + _quickxplain(is_unsat, bg + tuple(first), cands[mid:])


def _check_blueprint_smt_locked(blueprint: Any, prompt: str = "", timeout_ms: int = 2000) -> BlueprintSMTResult:
    from ..runtime.isolation import is_on_z3_thread
    assert is_on_z3_thread()
    cands, skipped, raw_sym_nodes = _extract_blueprint_candidates(blueprint, unicodedata.normalize("NFC", prompt or ""))
    if not cands:
        status: Literal["SAT", "UNSAT", "UNKNOWN", "NOT_APPLICABLE"] = "UNKNOWN" if skipped else "NOT_APPLICABLE"
        return BlueprintSMTResult(status=status, exact=False, inexact=bool(skipped), checked=0, skipped=tuple(skipped))

    var_scale = {
        sym_name: (nu.scale if isinstance(nu.scale, Fraction) else Fraction(str(nu.scale)),
                   (nu.offset if isinstance(nu.offset, Fraction) else Fraction(str(nu.offset))) if nu.kind == "affine" else Fraction(0))
        for sym_name, nu in raw_sym_nodes.items()
    }
    tr, sym_names = _NonlinearTranslator(var_scale=var_scale), set(raw_sym_nodes.keys())
    translated: List[Tuple[_CandidateConstraint, Any, bool]] = []
    for c in cands:
        try:
            if c.direct_bounds is not None:
                sname, op_str, si_val = c.direct_bounds
                v, q = tr._var(sname), _q_from_num(si_val)
                f = (v >= q) if op_str == ">=" else (v <= q) if op_str == "<=" else (v == q) if op_str == "==" else (v > q)
                translated.append((c, f, False))
            else:
                assert c.node is not None
                tr._local_side, tr._local_inexact = [], False
                f = _translate_bp_formula(c.node, tr, sym_names, raw_sym_nodes, c.claim_unit)
                if tr._local_side: f = z3.And(f, *tr._local_side)
                translated.append((c, f, tr._local_inexact))
        except Exception:
            skipped.append(f"translate:{c.cid}")

    checked = len(translated)
    if checked == 0:
        return BlueprintSMTResult(status="UNKNOWN" if skipped else "NOT_APPLICABLE", exact=False, inexact=True, checked=0, skipped=tuple(skipped))

    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    for i, (cand, f, _inex) in enumerate(translated):
        solver.assert_and_track(f, z3.Bool(f"c_{i}_{cand.cid}"))
    res = solver.check()
    any_inexact = tr.inexact or any(item[2] for item in translated)

    if res == z3.unsat:
        raw_labels = {f"c_{i}_{cand.cid}": i for i, (cand, _f, _inex) in enumerate(translated)}
        core_idxs = sorted({raw_labels[str(lbl)] for lbl in solver.unsat_core() if str(lbl) in raw_labels}) or list(range(len(translated)))
        cache: Dict[Tuple[int, ...], Any] = {}

        def _check(idxs: Tuple[int, ...]) -> Any:
            key = tuple(sorted(idxs))
            if key not in cache:
                sub = z3.Solver(); sub.set("timeout", timeout_ms)
                for idx in key: sub.add(translated[idx][1])
                cache[key] = sub.check()
            return cache[key]

        if len(core_idxs) > 1:
            core_idxs = sorted(_quickxplain(lambda idxs: _check(idxs) == z3.unsat, (), tuple(core_idxs)))

        core_t = tuple(core_idxs)
        minimal = bool(core_t) and _check(core_t) == z3.unsat and all(_check(core_t[:j] + core_t[j + 1:]) == z3.sat for j in range(len(core_t)))
        core_ids = tuple(translated[i][0].cid for i in core_idxs)
        core_items = tuple({"constraint_id": translated[i][0].cid, "expr": translated[i][0].expr_str, "source_quote": translated[i][0].source_quote} for i in core_idxs)
        return BlueprintSMTResult(status="UNSAT", exact=True, inexact=any_inexact, checked=checked, core_ids=core_ids, core_items=core_items, core_minimal=minimal, skipped=tuple(skipped))

    if res == z3.sat:
        return BlueprintSMTResult(status="SAT", exact=(not any_inexact) and (len(skipped) == 0), inexact=any_inexact, checked=checked, skipped=tuple(skipped))
    return BlueprintSMTResult(status="UNKNOWN", exact=False, inexact=True, checked=checked, skipped=tuple(skipped))


def check_blueprint_feasibility_smt(blueprint: Any, prompt: str = "", *, timeout_ms: int = 2000) -> BlueprintSMTResult:
    """Check feasibility of extracted blueprint constraints strictly on the Z3 thread."""
    if not HAVE_Z3:
        return BlueprintSMTResult(status="UNKNOWN", exact=False, inexact=True, checked=0, skipped=("z3_unavailable",))
    from ..runtime.isolation import run_on_z3_thread
    return run_on_z3_thread(_check_blueprint_smt_locked, blueprint, prompt, timeout_ms)
