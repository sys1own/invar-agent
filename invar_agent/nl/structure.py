"""Passes 3, 4, 5: Dependency DAG, bipartite matching, regimes, archetype, conservation pools."""
from __future__ import annotations

import ast
from dataclasses import dataclass
from fractions import Fraction
import math
import re
from typing import Any, Literal, Mapping

from invar_agent.ir.expr_ast import BoolN, Cmp, Expr, Pred
from invar_agent.ir.query import ProbeOutOfDomainError, parse_functional_target
from invar_agent.ir.state_family import MAX_VERIFIER_VARIABLES
from invar_agent.ir.units import UnitError, parse_unit
from invar_agent.nl.contracts import DiagnosticItem, IntentBlueprint, IntentEquation
from invar_agent.nl.expressions import (
    ParsedLHS,
    ValidatedExpr,
    ast_to_sympy,
    eval_constant_expr,
    eval_constant_float,
    parse_and_validate_expr,
    parse_lhs,
    parse_predicate,
)


@dataclass(frozen=True)
class EquationGroup:
    target: str
    form: str
    equations: tuple[IntentEquation, ...]
    parsed_rhs: tuple[ValidatedExpr, ...]
    parsed_guards: tuple[Pred | None, ...]
    free_symbols: frozenset[str]


@dataclass(frozen=True)
class StructuralAnalysis:
    ok: bool
    diagnostics: tuple[DiagnosticItem, ...]
    groups: dict[str, EquationGroup]  # keyed by target symbol
    let_order: tuple[str, ...]
    dynamic_deps: frozenset[str]
    research_archetype: str | None
    builder_program_kind: str | None
    parsed_equations: dict[str, ValidatedExpr]
    parsed_lhs: dict[str, ParsedLHS]
    parsed_guards: dict[str, Pred | None]


def _tarjan_cycles(nodes: list[str], edges: Mapping[str, set[str]]) -> list[list[str]]:
    index_counter = [0]
    stack: list[str] = []
    on_stack: set[str] = set()
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    cycles: list[list[str]] = []

    def strongconnect(v: str) -> None:
        indices[v] = index_counter[0]
        lowlink[v] = index_counter[0]
        index_counter[0] += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(edges.get(v, ())):
            if w not in edges:
                continue
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            scc: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                scc.append(w)
                if w == v:
                    break
            if len(scc) > 1 or (len(scc) == 1 and scc[0] in edges.get(scc[0], ())):
                cycles.append(sorted(scc))

    for n in sorted(nodes):
        if n not in indices:
            strongconnect(n)
    return cycles


def _topological_order(nodes: list[str], deps: Mapping[str, set[str]]) -> list[str]:
    """Kahn's topological sort where `deps[u]` are symbols `u` depends on."""
    node_set = set(nodes)
    indeg = {u: len(deps.get(u, set()) & node_set) for u in nodes}
    rev: dict[str, list[str]] = {u: [] for u in nodes}
    for u in nodes:
        for d in deps.get(u, set()) & node_set:
            rev[d].append(u)
    ready = sorted(u for u in nodes if indeg[u] == 0)
    order: list[str] = []
    while ready:
        u = ready.pop(0)
        order.append(u)
        for v in sorted(rev[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
                ready.sort()
    return order


def _max_bipartite_matching(
    left_nodes: list[str],
    adj: Mapping[str, list[str]],
) -> tuple[dict[str, str], dict[str, str]]:
    """Return `(match_left_to_right, match_right_to_left)`."""
    match_r: dict[str, str] = {}

    def dfs(u: str, visited: set[str]) -> bool:
        for v in adj.get(u, ()):
            if v in visited:
                continue
            visited.add(v)
            if v not in match_r or dfs(match_r[v], visited):
                match_r[v] = u
                return True
        return False

    for u in sorted(left_nodes):
        dfs(u, set())
    match_l = {u: v for v, u in match_r.items()}
    return match_l, match_r


@dataclass(frozen=True)
class _Interval:
    lo: Fraction | None  # None = -inf
    lo_closed: bool
    hi: Fraction | None  # None = +inf
    hi_closed: bool


def _extract_var_interval(pred: Pred, var_name: str) -> _Interval | None:
    """Extract a single interval over `var_name` from a conjunction of comparisons."""
    cmps: list[Cmp] = []

    def _flatten(p: Pred) -> bool:
        if isinstance(p, Cmp):
            cmps.append(p)
            return True
        if isinstance(p, BoolN) and p.op == "and":
            return all(_flatten(a) for a in p.args)
        return False

    if not _flatten(pred):
        return None

    lo: Fraction | None = None
    lo_closed = False
    hi: Fraction | None = None
    hi_closed = False
    flip = {"lt": "gt", "le": "ge", "gt": "lt", "ge": "le", "eq": "eq", "ne": "ne"}

    for c in cmps:
        from invar_agent.ir.expr_ast import Sym

        if isinstance(c.lhs, Sym) and c.lhs.name == var_name:
            val = eval_constant_expr(c.rhs)
            op = c.op
        elif isinstance(c.rhs, Sym) and c.rhs.name == var_name:
            val = eval_constant_expr(c.lhs)
            op = flip[c.op]
        else:
            return None
        if val is None or op == "ne":
            return None
        if op in ("gt", "ge"):
            cl = op == "ge"
            if lo is None or val > lo or (val == lo and not cl):
                lo, lo_closed = val, cl
        elif op in ("lt", "le"):
            cl = op == "le"
            if hi is None or val < hi or (val == hi and not cl):
                hi, hi_closed = val, cl
        elif op == "eq":
            lo, lo_closed = val, True
            hi, hi_closed = val, True

    return _Interval(lo=lo, lo_closed=lo_closed, hi=hi, hi_closed=hi_closed)


def _check_regime_tiling(
    target: str,
    eqs: list[IntentEquation],
    guards: list[Pred | None],
    *,
    indep_var: str,
    horizon_lo: Fraction | None,
    horizon_hi: Fraction | None,
    state_names: set[str],
    dep_on_ode: bool,
) -> list[DiagnosticItem]:
    diags: list[DiagnosticItem] = []
    # Check state-dependent guards in ODE dynamics
    for eq, g in zip(eqs, guards):
        if g is None:
            continue
        # Collect symbols in guard
        g_syms = _pred_symbols(g)
        if (g_syms & state_names) and dep_on_ode:
            diags.append(
                DiagnosticItem(
                    error_code="E_UNSUPPORTED_SYNTAX",
                    offending_collection="equations",
                    offending_id=eq.id,
                    math_explanation=f"State-dependent regime guard on {target!r} feeds an ODE derivative; only time-dependent forcing schedules are supported.",
                    valid_options=[],
                )
            )
            return diags

    # If all guards are pure intervals over indep_var, check exact tiling over [horizon_lo, horizon_hi]
    if not indep_var or horizon_lo is None or horizon_hi is None:
        return diags

    intervals: list[tuple[str, _Interval]] = []
    for eq, g in zip(eqs, guards):
        if g is None:
            # Unconditional branch alongside guarded branches is overlap
            diags.append(
                DiagnosticItem(
                    error_code="E_REGIME_OVERLAP",
                    offending_collection="equations",
                    offending_id=eq.id,
                    math_explanation=f"Unconditional equation {eq.id!r} overlaps guarded regime branches for {target!r}.",
                    valid_options=[],
                )
            )
            return diags
        iv = _extract_var_interval(g, indep_var)
        if iv is None:
            return diags  # Non-interval guard (e.g., parameter-dependent) — skip interval tiling
        # Clip to [horizon_lo, horizon_hi]
        clo = horizon_lo if (iv.lo is None or iv.lo < horizon_lo) else iv.lo
        clo_c = True if (iv.lo is None or iv.lo < horizon_lo) else iv.lo_closed
        chi = horizon_hi if (iv.hi is None or iv.hi > horizon_hi) else iv.hi
        chi_c = True if (iv.hi is None or iv.hi > horizon_hi) else iv.hi_closed
        if clo > chi or (clo == chi and not (clo_c and chi_c)):
            continue
        intervals.append((eq.id, _Interval(clo, clo_c, chi, chi_c)))

    if not intervals:
        diags.append(
            DiagnosticItem(
                error_code="E_REGIME_GAP",
                offending_collection="equations",
                offending_id=eqs[0].id,
                math_explanation=f"Regime guards for {target!r} do not cover horizon [{horizon_lo}, {horizon_hi}].",
                valid_options=[],
            )
        )
        return diags

    intervals.sort(key=lambda pair: (pair[1].lo, 0 if pair[1].lo_closed else 1))

    # Check start coverage
    first_id, first = intervals[0]
    if first.lo != horizon_lo or not first.lo_closed:
        diags.append(
            DiagnosticItem(
                error_code="E_REGIME_GAP",
                offending_collection="equations",
                offending_id=first_id,
                math_explanation=f"Regime gap at start of horizon {horizon_lo} for {target!r}.",
                valid_options=[],
            )
        )

    cur_hi = first.hi
    cur_hi_closed = first.hi_closed
    for eq_id, iv in intervals[1:]:
        assert cur_hi is not None and iv.lo is not None
        if iv.lo < cur_hi or (iv.lo == cur_hi and iv.lo_closed and cur_hi_closed):
            diags.append(
                DiagnosticItem(
                    error_code="E_REGIME_OVERLAP",
                    offending_collection="equations",
                    offending_id=eq_id,
                    math_explanation=f"Regime overlap at {indep_var} = {iv.lo} for {target!r}.",
                    valid_options=[],
                )
            )
        elif iv.lo > cur_hi or (iv.lo == cur_hi and not iv.lo_closed and not cur_hi_closed):
            diags.append(
                DiagnosticItem(
                    error_code="E_REGIME_GAP",
                    offending_collection="equations",
                    offending_id=eq_id,
                    math_explanation=f"Regime gap between {cur_hi} and {iv.lo} for {target!r}.",
                    valid_options=[],
                )
            )
        assert iv.hi is not None
        if iv.hi > cur_hi or (iv.hi == cur_hi and iv.hi_closed):
            cur_hi = iv.hi
            cur_hi_closed = iv.hi_closed

    if cur_hi != horizon_hi or not cur_hi_closed:
        diags.append(
            DiagnosticItem(
                error_code="E_REGIME_GAP",
                offending_collection="equations",
                offending_id=intervals[-1][0],
                math_explanation=f"Regime gap at end of horizon {horizon_hi} for {target!r}.",
                valid_options=[],
            )
        )
    return diags


def _pred_symbols(pred: Pred) -> set[str]:
    from invar_agent.ir.expr_ast import Binary, Call, Cond, Sym, Unary

    out: set[str] = set()

    def _walk_e(e: Expr) -> None:
        if isinstance(e, Sym):
            out.add(e.name)
        elif isinstance(e, Unary):
            _walk_e(e.arg)
        elif isinstance(e, Binary):
            _walk_e(e.lhs)
            _walk_e(e.rhs)
        elif isinstance(e, Call):
            for a in e.args:
                _walk_e(a)
        elif isinstance(e, Cond):
            _walk_p(e.pred)
            _walk_e(e.then_expr)
            _walk_e(e.else_expr)

    def _walk_p(p: Pred) -> None:
        if isinstance(p, Cmp):
            _walk_e(p.lhs)
            _walk_e(p.rhs)
        elif isinstance(p, BoolN):
            for a in p.args:
                _walk_p(a)

    _walk_p(pred)
    return out


def _constant_value(text: str) -> Fraction | float | None:
    """Numeric value of a closed constant expression, or None."""
    parsed, diags = parse_and_validate_expr(text.strip(), declared_symbols=frozenset(), collection="symbols", item_id="constant")
    if diags or parsed is None:
        return None
    exact = eval_constant_expr(parsed.ast)
    return exact if exact is not None else eval_constant_float(parsed.ast)


def _double_unit_conversions(blueprint: IntentBlueprint) -> list[DiagnosticItem]:
    """A symbol declared in a scaled dimensionless unit (deg, %, ppm) is converted by the compiler: an equation that
    also multiplies it by that unit's own factor (`theta * pi / 180`) converts twice and is wrong by that factor."""
    out: list[DiagnosticItem] = []
    scaled: dict[str, Fraction] = {}
    for s in blueprint.symbols:
        try:
            up = parse_unit(s.unit)
        except UnitError:
            continue
        scale = Fraction(str(up.scale))
        if s.unit.strip() and all(e == 0 for e in up.dim) and scale not in (0, 1):
            scaled[s.name] = scale
    for e in blueprint.equations:
        names = {n for n in scaled if n in e.rhs}
        if not names:
            continue
        try:
            tree = ast.parse(e.rhs.replace("^", "**"), mode="eval")
        except SyntaxError:
            continue
        def flatten(node: ast.AST, power: int, acc: dict[str, Any]) -> None:
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
                flatten(node.left, power, acc)
                flatten(node.right, power if isinstance(node.op, ast.Mult) else -power, acc)
            elif isinstance(node, ast.Name) and node.id in scaled:
                acc["names"].append(node.id)
            elif not any(isinstance(n, ast.Name) and n.id != "pi" for n in ast.walk(node)):
                value = _constant_value(ast.unparse(node))
                if value is not None and float(value) != 0:
                    acc["factor"] *= float(value) ** power

        for node in ast.walk(tree):  # every product or quotient chain, whatever encloses it
            if not (isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div))):
                continue
            acc: dict[str, Any] = {"names": [], "factor": 1.0}
            flatten(node, 1, acc)
            for name in acc["names"]:
                unit_factor = float(scaled[name])
                if acc["factor"] != 1.0 and any(math.isclose(acc["factor"], f, rel_tol=1e-9) for f in (unit_factor, 1 / unit_factor)):
                    out.append(DiagnosticItem(
                        error_code="E_DIMENSIONAL_MISMATCH", offending_collection="equations", offending_id=e.id,
                        math_explanation=f"{name!r} is declared in {next(s.unit for s in blueprint.symbols if s.name == name)!r} and is "
                        f"converted automatically; also multiplying it by that unit's factor ({acc['factor']:.6g}) converts twice. "
                        "Use the symbol as it is, or declare it in the unit the formula needs.",
                        valid_options=["remove the manual conversion factor", "declare the symbol in the unit the formula needs"],
                    ))
                    return out
    return out


def _pole_ranges(blueprint: IntentBlueprint) -> list[DiagnosticItem]:
    """A range the user did not state must not put a divisor parameter on its pole; nothing is shrunk here."""
    divisors: dict[str, str] = {}
    for eq in blueprint.equations:
        try:
            tree = ast.parse(eq.rhs.replace("^", "**"), mode="eval")
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and isinstance(node.right, ast.Name):
                divisors.setdefault(node.right.id, eq.id)
    out = []
    for s in blueprint.symbols:
        if s.role != "parameter" or s.provenance == "user_explicit" or s.name not in divisors:
            continue
        lo, hi = _constant_value(s.domain_low), _constant_value(s.domain_high)
        if lo is not None and hi is not None and lo < hi and lo <= 0 <= hi:
            out.append(DiagnosticItem(
                error_code="E_DOMAIN_UNBOUND", offending_collection="symbols", offending_id=s.name,
                math_explanation=f"{s.name!r} divides in equation {divisors[s.name]!r} and its range "
                                 f"[{s.domain_low}, {s.domain_high}] contains 0; give a range that excludes 0.",
                valid_options=[],
            ))
    return out


def _differ_in_dimension(first: str, second: str) -> bool:
    try:
        return parse_unit(first.strip() or "1").dim != parse_unit(second.strip() or "1").dim
    except UnitError:
        return False


def analyze_structure(
    blueprint: IntentBlueprint,
    *,
    mode: Literal["research", "builder"],
    locked_symbols: frozenset[str] = frozenset(),
) -> StructuralAnalysis:
    """Run Passes 1, 3, 4, and 5 over a normalized `IntentBlueprint`."""
    diags: list[DiagnosticItem] = []

    # Case-only duplicate symbol collision check (E_ALIAS_COLLISION).
    # Allow an independent variable (e.g. time 't') to coexist with a different-case
    # non-independent physical quantity (e.g. temperature 'T') since all backends are case-sensitive;
    # so may two names whose declared units differ in dimension, which cannot be one quantity twice.
    lower_seen: dict[str, tuple[str, str, str]] = {}
    for s in blueprint.symbols:
        lk = s.name.lower()
        if lk in lower_seen and lower_seen[lk][0] != s.name:
            prev_name, prev_role, prev_unit = lower_seen[lk]
            if (prev_role == "independent") != (s.role == "independent") or _differ_in_dimension(prev_unit, s.unit):
                continue
            diags.append(
                DiagnosticItem(
                    error_code="E_ALIAS_COLLISION",
                    offending_collection="symbols",
                    offending_id=s.name,
                    math_explanation=f"Case-only duplicate symbol names {prev_name!r} and {s.name!r} are forbidden.",
                    valid_options=[prev_name],
                )
            )
        else:
            lower_seen[lk] = (s.name, s.role, s.unit)

    sym_by_name = {s.name: s for s in blueprint.symbols}
    declared_names = frozenset(sym_by_name.keys())
    func_ids = frozenset(f.id for f in blueprint.functionals)
    eq_ids = frozenset(e.id for e in blueprint.equations)
    all_ref_targets = (
        declared_names
        | eq_ids
        | func_ids
        | frozenset(i.id for i in blueprint.intent_items)
        | frozenset(a.id for a in blueprint.analyses)
        | frozenset(f.id for f in blueprint.families)
        | frozenset(p.id for p in blueprint.conservation_pools)
        | frozenset(lf.id for lf in blueprint.builder_overlay.leaf_extensions)
        | frozenset(lo.name for lo in blueprint.builder_overlay.leaf_outputs)
        | frozenset({"root"})
    )

    # Validate domain bounds: both or neither (E_DOMAIN_UNBOUND)
    for s in blueprint.symbols:
        if bool(s.domain_low.strip()) != bool(s.domain_high.strip()):
            diags.append(
                DiagnosticItem(
                    error_code="E_DOMAIN_UNBOUND",
                    offending_collection="symbols",
                    offending_id=s.name,
                    math_explanation=f"Symbol {s.name!r} must specify both domain_low and domain_high, or neither.",
                    valid_options=[],
                )
            )

    # Dangling references (E_DANGLING_REFERENCE)
    for a in blueprint.assumptions_ledger:
        if a.symbol_or_eq_ref not in all_ref_targets:
            diags.append(
                DiagnosticItem(
                    error_code="E_DANGLING_REFERENCE",
                    offending_collection="assumptions_ledger",
                    offending_id=a.id,
                    math_explanation=f"Assumption {a.id!r} references unknown symbol or equation {a.symbol_or_eq_ref!r}.",
                    valid_options=[],
                )
            )
    for p in blueprint.conservation_pools:
        if len(p.members) != len(p.coefficients) or not p.members:
            diags.append(
                DiagnosticItem(
                    error_code="E_CONSERVATION_MISMATCH",
                    offending_collection="conservation_pools",
                    offending_id=p.id,
                    math_explanation=f"Pool {p.id!r} must have matching non-empty members and coefficients.",
                    valid_options=[],
                )
            )
        for m in p.members:
            if m not in declared_names:
                diags.append(
                    DiagnosticItem(
                        error_code="E_DANGLING_REFERENCE",
                        offending_collection="conservation_pools",
                        offending_id=p.id,
                        math_explanation=f"Pool {p.id!r} references undeclared symbol {m!r}.",
                        valid_options=[],
                    )
                )
    const_vals = {s.name: s.value_expr.strip() for s in blueprint.symbols if s.value_expr.strip()}
    fam_meta: dict[str, dict[str, Any]] = {}
    expanded_fam_syms: set[str] = set()
    for fam in blueprint.families:
        lengths: list[Fraction] = []
        shape = [ax.grid_points for ax in fam.axes]
        for ax in fam.axes:
            l_tok = const_vals.get(ax.length_symbol, ax.length_symbol)
            val = _constant_value(l_tok)
            lengths.append(Fraction(str(val)) if val is not None else Fraction(1))
        fam_meta[fam.state_name] = {"shape": shape, "lengths": lengths}
        if len(shape) == 1:
            expanded_fam_syms.update(f"{fam.state_name}__{i}" for i in range(shape[0]))
    has_mc_syntax = any("rand_" in (e.rhs or "") for e in blueprint.equations) or any(e.form == "monte_carlo_estimand" for e in blueprint.equations)
    allowed_fn_syms = sorted((declared_names - {f.state_name for f in blueprint.families}) | expanded_fam_syms | func_ids)
    for fn in blueprint.functionals:
        used_functionals = sorted({n for n in re.findall(r"[A-Za-z_]\w*", fn.target)} & (func_ids - {fn.id}))
        if fn.op == "first_time" and used_functionals:
            diags.append(DiagnosticItem(
                error_code="E_CONTRACT_VIOLATION", offending_collection="functionals", offending_id=fn.id,
                math_explanation=f"first_time {fn.id!r} is evaluated along the run, where {used_functionals} (a reduction over the whole "
                "run) has no value yet, so the event would fire at time 0. State the event with states and constants only; the time "
                "of a state's maximum or minimum is the first time its derivative (the right-hand side of its ODE) is <= 0 or >= 0.",
                valid_options=[],
            ))
            continue
        try:
            parse_functional_target(
                fn.target, output=fn.id, op=fn.op, window_low=fn.window_low, window_high=fn.window_high,
                horizon_low=blueprint.horizon_low, horizon_high=blueprint.horizon_high,
                declared_symbols=allowed_fn_syms, families=fam_meta, constants=const_vals, is_monte_carlo=has_mc_syntax,
            )
        except ProbeOutOfDomainError as exc:
            diags.append(DiagnosticItem(error_code="E_PROBE_OUT_OF_DOMAIN", offending_collection="functionals", offending_id=fn.id, math_explanation=str(exc), valid_options=exc.valid_options))
        except ValueError as exc:
            code = "E_DANGLING_REFERENCE" if "unknown family" in str(exc) or "Undeclared identifier" in str(exc) else "E_CONTRACT_VIOLATION"
            diags.append(DiagnosticItem(error_code=code, offending_collection="functionals", offending_id=fn.id, math_explanation=str(exc), valid_options=[]))
    for an in blueprint.analyses:
        for st in an.states:
            if st not in declared_names:
                diags.append(DiagnosticItem(error_code="E_DANGLING_REFERENCE", offending_collection="analyses", offending_id=an.id, math_explanation=f"Analysis {an.id!r} references undeclared state {st!r}.", valid_options=[]))
        if an.parameter and an.parameter not in declared_names:
            diags.append(DiagnosticItem(error_code="E_DANGLING_REFERENCE", offending_collection="analyses", offending_id=an.id, math_explanation=f"Analysis {an.id!r} references undeclared parameter {an.parameter!r}.", valid_options=[]))
        if an.kind in ("min_satisfying", "max_satisfying"):
            psym = sym_by_name.get(an.parameter)
            p_ok = psym is not None and bool(psym.domain_low.strip()) and bool(psym.domain_high.strip())
            if p_ok and psym is not None:
                lo_v, hi_v = _constant_value(psym.domain_low), _constant_value(psym.domain_high)
                p_ok = lo_v is not None and hi_v is not None and lo_v < hi_v
            if not p_ok:
                diags.append(DiagnosticItem(error_code="E_UNDERDETERMINED_SYSTEM", offending_collection="analyses", offending_id=an.id, math_explanation=f"Analysis {an.id!r} ({an.kind}) requires parameter {an.parameter!r} with domain_low < domain_high.", valid_options=[]))
            if an.output not in (func_ids | declared_names):
                diags.append(DiagnosticItem(error_code="E_UNDERDETERMINED_SYSTEM", offending_collection="analyses", offending_id=an.id, math_explanation=f"Analysis {an.id!r} output {an.output!r} must reference a declared functional or symbol.", valid_options=[]))
            matches = 0
            for item in blueprint.intent_items:
                if item.role in ("HYPOTHESIS_CLAIM", "REQUESTED_QUANTITY") and item.quantifier == "boundary_threshold":
                    p_ast, p_syms, _ = parse_predicate(item.predicate_expr, declared_symbols=frozenset(allowed_fn_syms), collection="intent_items", item_id=item.id)
                    if isinstance(p_ast, Cmp) and p_ast.op in ("lt", "le", "gt", "ge") and an.output in p_syms:
                        matches += 1
            if matches != 1:
                diags.append(DiagnosticItem(error_code="E_UNDERDETERMINED_SYSTEM", offending_collection="analyses", offending_id=an.id, math_explanation=f"Analysis {an.id!r} ({an.kind}) requires exactly one boundary_threshold comparison on {an.output!r}, found {matches}.", valid_options=[]))

    # Builder overlay dangling references & contract checks
    ov = blueprint.builder_overlay
    if mode == "builder" and ov.enabled:
        if blueprint.feasibility_verdict in ("OPTIMAL_DIRECT", "REFORMULATED_SURROGATE"):
            if not ov.output_ports:
                diags.append(
                    DiagnosticItem(
                        error_code="E_CONTRACT_VIOLATION",
                        offending_collection="builder_overlay",
                        offending_id="output_ports",
                        math_explanation="Builder mode requires at least one declared output_port.",
                        valid_options=[],
                    )
                )
        for field_name, plist in (
            ("input_ports", ov.input_ports),
            ("output_ports", ov.output_ports),
            ("sweep_parameters", ov.sweep_parameters),
            ("calibration_targets", ov.calibration_targets),
        ):
            for pname in plist:
                if pname not in declared_names:
                    diags.append(
                        DiagnosticItem(
                            error_code="E_DANGLING_REFERENCE",
                            offending_collection="builder_overlay",
                            offending_id=field_name,
                            math_explanation=f"Builder overlay {field_name} references undeclared symbol {pname!r}.",
                            valid_options=sorted(declared_names),
                        )
                    )
        for db in ov.dataset_bindings:
            if "/" in db.file or "\\" in db.file or ":" in db.file:
                diags.append(
                    DiagnosticItem(
                        error_code="E_CONTRACT_VIOLATION",
                        offending_collection="dataset_bindings",
                        offending_id=db.file,
                        math_explanation="Dataset binding file must be a bare filename, never a host path.",
                        valid_options=[],
                    )
                )
            indep_var = blueprint.independent_var.strip()
            valid_binding_syms = declared_names | ({indep_var} if indep_var else set())
            if db.symbol not in valid_binding_syms:
                diags.append(
                    DiagnosticItem(
                        error_code="E_DANGLING_REFERENCE",
                        offending_collection="dataset_bindings",
                        offending_id=db.symbol,
                        math_explanation=f"Dataset binding references undeclared symbol {db.symbol!r}.",
                        valid_options=[],
                    )
                )
        leaf_ids = {lf.id for lf in ov.leaf_extensions}
        for lf in ov.leaf_extensions:
            for isym in lf.input_symbols:
                if isym not in declared_names:
                    diags.append(
                        DiagnosticItem(
                            error_code="E_DANGLING_REFERENCE",
                            offending_collection="leaf_extensions",
                            offending_id=lf.id,
                            math_explanation=f"Leaf {lf.id!r} references undeclared input symbol {isym!r}.",
                            valid_options=[],
                        )
                    )
        for lo in ov.leaf_outputs:
            if lo.leaf_id not in leaf_ids:
                diags.append(
                    DiagnosticItem(
                        error_code="E_DANGLING_REFERENCE",
                        offending_collection="leaf_outputs",
                        offending_id=f"{lo.leaf_id}.{lo.name}",
                        math_explanation=f"Leaf output references unknown leaf_id {lo.leaf_id!r}.",
                        valid_options=sorted(leaf_ids),
                    )
                )

    # Ledger completeness check (Section 7.5): literature_standard or assumed_default needs a ledger entry
    ledger_refs = {a.symbol_or_eq_ref for a in blueprint.assumptions_ledger}
    for s in blueprint.symbols:
        if s.provenance in ("literature_standard", "assumed_default") and s.name not in ledger_refs:
            diags.append(
                DiagnosticItem(
                    error_code="E_CONTRACT_VIOLATION",
                    offending_collection="assumptions_ledger",
                    offending_id=s.name,
                    math_explanation=f"Symbol {s.name!r} has provenance {s.provenance!r} and requires an assumptions_ledger entry.",
                    valid_options=[],
                )
            )
    for eq in blueprint.equations:
        if eq.provenance in ("literature_standard", "assumed_default") and eq.id not in ledger_refs:
            diags.append(
                DiagnosticItem(
                    error_code="E_CONTRACT_VIOLATION",
                    offending_collection="assumptions_ledger",
                    offending_id=eq.id,
                    math_explanation=f"Equation {eq.id!r} has provenance {eq.provenance!r} and requires an assumptions_ledger entry.",
                    valid_options=[],
                )
            )

    # Families budget check (E_STATE_FAMILY_BUDGET)
    family_state_names: set[str] = set()
    total_family_nodes = 0
    for fam in blueprint.families:
        if fam.state_name not in declared_names:
            diags.append(
                DiagnosticItem(
                    error_code="E_DANGLING_REFERENCE",
                    offending_collection="families",
                    offending_id=fam.id,
                    math_explanation=f"Family {fam.id!r} references undeclared state {fam.state_name!r}.",
                    valid_options=[],
                )
            )
        family_state_names.add(fam.state_name)
        if not (1 <= len(fam.axes) <= 3):
            diags.append(
                DiagnosticItem(
                    error_code="E_CONTRACT_VIOLATION",
                    offending_collection="families",
                    offending_id=fam.id,
                    math_explanation=f"Family {fam.id!r} must have 1 to 3 spatial axes.",
                    valid_options=[],
                )
            )
        else:
            nodes = math.prod(max(1, ax.grid_points) for ax in fam.axes)
            total_family_nodes += nodes
        _, fam_diags = parse_and_validate_expr(
            fam.rhs_expr,
            declared_symbols=declared_names,
            independent_var=blueprint.independent_var,
            allow_spatial=True,
            collection="families",
            item_id=fam.id,
        )
        diags.extend(fam_diags)
    if blueprint.families and (len(blueprint.symbols) + total_family_nodes > MAX_VERIFIER_VARIABLES):
        diags.append(
            DiagnosticItem(
                error_code="E_STATE_FAMILY_BUDGET",
                offending_collection="families",
                offending_id=blueprint.families[0].id,
                math_explanation=f"Expanded state family ({len(blueprint.symbols) + total_family_nodes}) exceeds verifier budget ({MAX_VERIFIER_VARIABLES}).",
                valid_options=[],
            )
        )

    # Pass 1: Parse LHS, RHS, and guards of every equation
    parsed_eqs: dict[str, ValidatedExpr] = {}
    parsed_lhs_map: dict[str, ParsedLHS] = {}
    parsed_guards_map: dict[str, Pred | None] = {}
    grouped_raw: dict[str, list[tuple[IntentEquation, ValidatedExpr, Pred | None]]] = {}
    any_rand = False
    forms_present: set[str] = set()

    for eq in blueprint.equations:
        forms_present.add(eq.form)
        plhs, ldiags = parse_lhs(
            eq.lhs,
            form=eq.form,
            independent_var=blueprint.independent_var,
            eq_id=eq.id,
        )
        diags.extend(ldiags)
        if plhs is None:
            continue
        parsed_lhs_map[eq.id] = plhs

        target_sym = eq.solve_for.strip() if eq.form == "implicit_residual" else plhs.target
        if not target_sym or target_sym not in declared_names:
            diags.append(
                DiagnosticItem(
                    error_code="E_UNDEFINED_SYMBOL",
                    offending_collection="equations",
                    offending_id=eq.id,
                    math_explanation=f"Equation {eq.id!r} target symbol {target_sym!r} is not declared.",
                    valid_options=[],
                )
            )
            continue

        if eq.form == "implicit_residual" and (
            sym_by_name[target_sym].role == "independent"
            or (sym_by_name[target_sym].role in ("parameter", "constant", "input_signal") and sym_by_name[target_sym].value_expr.strip())
        ):
            diags.append(
                DiagnosticItem(
                    error_code="E_CONTRACT_VIOLATION",
                    offending_collection="equations",
                    offending_id=eq.id,
                    math_explanation=f"Equation {eq.id!r} solves for {target_sym!r}, which is declared as {sym_by_name[target_sym].role} "
                    "with a given value or as the axis of the run: it would stay at that value and the equation would not be solved. "
                    "Declare the unknown with role auxiliary (and no value) so that it is solved for.",
                    valid_options=["role auxiliary for the unknown"],
                )
            )
        if target_sym in locked_symbols:
            diags.append(
                DiagnosticItem(
                    error_code="E_CONTRACT_VIOLATION",
                    offending_collection="equations",
                    offending_id=eq.id,
                    math_explanation=f"Equation {eq.id!r} attempts to redefine vault/upload read-only symbol {target_sym!r}.",
                    valid_options=[],
                )
            )
            continue

        val, rdiags = parse_and_validate_expr(
            eq.rhs,
            declared_symbols=declared_names | func_ids,
            independent_var=blueprint.independent_var,
            allow_lags=(eq.form == "discrete_recurrence"),
            allow_spatial=False,
            collection="equations",
            item_id=eq.id,
        )
        diags.extend(rdiags)
        if val is None:
            continue
        parsed_eqs[eq.id] = val
        if val.has_rand:
            any_rand = True

        guard_pred: Pred | None = None
        if eq.regime_condition.strip():
            gp, _, gdiags = parse_predicate(
                eq.regime_condition,
                declared_symbols=declared_names,
                collection="equations",
                item_id=eq.id,
            )
            diags.extend(gdiags)
            guard_pred = gp
        parsed_guards_map[eq.id] = guard_pred
        grouped_raw.setdefault(target_sym, []).append((eq, val, guard_pred))

    if diags:
        return StructuralAnalysis(
            ok=False,
            diagnostics=tuple(diags),
            groups={},
            let_order=(),
            dynamic_deps=frozenset(),
            research_archetype=None,
            builder_program_kind=None,
            parsed_equations=parsed_eqs,
            parsed_lhs=parsed_lhs_map,
            parsed_guards=parsed_guards_map,
        )

    # Algebraic relations among input constants are constraints on already-bound
    # deterministic values, not extra unknown/equation degrees of freedom.  Stage 2
    # faithfully emits relations such as `T_K = T_C + 273.15` even when it also
    # binds the resulting constant value; counting that relation in bipartite
    # matching would spuriously over-determine the constant.  Prune it only when
    # exact constant substitution proves numerical consistency.
    try:
        import sympy as sp

        def _numeric_value_text(text: str):
            try:
                return sp.Rational(str(Fraction(text.strip())))
            except Exception:
                return None

        const_env: dict[str, Any] = {}
        sym_by_name = {x.name: x for x in blueprint.symbols}
        for x in blueprint.symbols:
            if x.role in ("constant", "parameter") and x.value_expr.strip():
                xv = _numeric_value_text(x.value_expr)
                if xv is not None:
                    const_env[x.name] = xv
        constant_def_targets: list[str] = []
        for target, entries in list(grouped_raw.items()):
            xs = sym_by_name.get(target)
            if xs is None or xs.role not in ("constant", "parameter") or not xs.value_expr.strip():
                continue
            if len(entries) != 1:
                continue
            eq, val, guard = entries[0]
            if eq.form != "algebraic_explicit" or guard is not None:
                continue
            target_value = const_env.get(target)
            if target_value is None:
                continue
            rhs = ast_to_sympy(val.ast, {name: sp.Symbol(name) for name in val.free_symbols})
            for _ in range(8):
                changed = False
                for name, value in const_env.items():
                    if rhs.has(sp.Symbol(name)):
                        rhs = sp.expand(rhs.subs(sp.Symbol(name), value))
                        changed = True
                if not changed:
                    break
            if not rhs.free_symbols and sp.expand(rhs - target_value) == 0:
                constant_def_targets.append(target)
        for target in constant_def_targets:
            grouped_raw.pop(target, None)
    except Exception:
        pass

    # Prune algebraically redundant rearrangements before cycle/overdetermination
    # analysis.  Two explicit equations `x = a` and `y = b` can be the same rational
    # relation rearranged (e.g. Poiseuille flow solved alternately for Q or dpdx);
    # counting both as independent creates a spurious algebraic loop.
    try:
        import sympy as sp

        single_alg: list[tuple[str, IntentEquation, Any]] = []
        for target, entries in grouped_raw.items():
            if len(entries) != 1:
                continue
            eq, val, guard = entries[0]
            if eq.form == "algebraic_explicit" and guard is None:
                expr = sp.Symbol(target) - ast_to_sympy(val.ast)
                numerator = sp.fraction(sp.together(expr))[0]
                single_alg.append((target, eq, sp.expand(numerator)))
        redundant_targets: set[str] = set()
        for i in range(len(single_alg)):
            tgt_i, _eq_i, num_i = single_alg[i]
            if tgt_i in redundant_targets:
                continue
            for j in range(i + 1, len(single_alg)):
                tgt_j, _eq_j, num_j = single_alg[j]
                if tgt_j in redundant_targets:
                    continue
                try:
                    equivalent = sp.expand(num_i - num_j) == 0 or sp.expand(num_i + num_j) == 0
                except Exception:
                    equivalent = False
                if equivalent:
                    # Keep the first deterministic equation and drop the later duplicate.
                    redundant_targets.add(tgt_j)
        for tgt in redundant_targets:
            grouped_raw.pop(tgt, None)
    except Exception:
        pass

    # Build equation groups (regime group = one definition; multiple unguarded equations for same target = overdetermined)
    groups: dict[str, EquationGroup] = {}
    eq_group_list: list[tuple[str, str, list[str]]] = []  # (group_id, target, [eq_ids])
    for target, entries in grouped_raw.items():
        if len(entries) > 1 and any(not e.regime_condition.strip() for e, _, _ in entries):
            # Separate unguarded duplicates so bipartite matching catches E_OVERDETERMINED_SYSTEM
            for e, v, g in entries:
                eq_group_list.append((e.id, target, [e.id]))
        else:
            eq_group_list.append((entries[0][0].id, target, [e.id for e, _, _ in entries]))
        all_free = frozenset().union(*(v.free_symbols for _, v, _ in entries))
        groups[target] = EquationGroup(
            target=target,
            form=entries[0][0].form,
            equations=tuple(e for e, _, _ in entries),
            parsed_rhs=tuple(v for _, v, _ in entries),
            parsed_guards=tuple(g for _, _, g in entries),
            free_symbols=all_free,
        )

    # Pass 3: Algebraic def-use DAG & Tarjan SCC
    alg_targets = [
        t for t, grp in groups.items()
        if grp.form == "algebraic_explicit"
    ]
    alg_deps = {t: set(groups[t].free_symbols) for t in alg_targets}
    cycles = _tarjan_cycles(alg_targets, alg_deps)
    for cyc in cycles:
        diags.append(
            DiagnosticItem(
                error_code="E_ALGEBRAIC_LOOP",
                offending_collection="equations",
                offending_id=groups[cyc[0]].equations[0].id,
                math_explanation=f"Algebraic dependency cycle detected among symbols: {', '.join(cyc)}.",
                valid_options=[],
            )
        )
    let_order = tuple(_topological_order(alg_targets, alg_deps)) if not cycles else ()

    # Transitive dependencies of dynamics (ODE / fixed_point / implicit_residual)
    dyn_roots: set[str] = set()
    for t, grp in groups.items():
        if grp.form in ("ode", "implicit_residual", "fixed_point_map", "discrete_recurrence"):
            dyn_roots.update(grp.free_symbols)
    dynamic_deps: set[str] = set()
    frontier = list(dyn_roots)
    while frontier:
        cur = frontier.pop()
        if cur in dynamic_deps:
            continue
        dynamic_deps.add(cur)
        if cur in groups and groups[cur].form == "algebraic_explicit":
            frontier.extend(groups[cur].free_symbols)

    # Pass 4: Bipartite matching (unknowns vs equation groups)
    builder_inputs = set(ov.input_ports) if (mode == "builder" and ov.enabled) else set()
    unknowns: list[str] = []
    for s in blueprint.symbols:
        if s.name in locked_symbols or s.name in family_state_names:
            continue
        if s.role in ("parameter", "constant", "independent"):
            continue
        if s.role == "input_signal" and s.name in builder_inputs and s.name not in groups:
            continue
        unknowns.append(s.name)
    # Include any solve_for that wasn't already listed
    for eq in blueprint.equations:
        if eq.form == "implicit_residual" and eq.solve_for and eq.solve_for not in unknowns and eq.solve_for not in locked_symbols:
            unknowns.append(eq.solve_for)

    adj: dict[str, list[str]] = {u: [] for u in unknowns}
    for gid, tgt, _ in eq_group_list:
        if tgt in adj:
            adj[tgt].append(gid)
    match_l, match_r = _max_bipartite_matching(unknowns, adj)

    for u in unknowns:
        if u not in match_l:
            diags.append(
                DiagnosticItem(
                    error_code="E_UNDERDETERMINED_SYSTEM",
                    offending_collection="symbols",
                    offending_id=u,
                    math_explanation=f"Unknown symbol {u!r} has no defining equation.",
                    valid_options=[],
                )
            )
    # A quantity that is asked for must be computed. A free input asked for by name ("at what angle...") is run
    # forward at its default instead, which reads as an answer; the question is an inverse problem and needs an unknown.
    diags.extend(_double_unit_conversions(blueprint))
    if mode == "research":
        computed = set(groups) | {f.id for f in blueprint.functionals} | {a.output for a in blueprint.analyses}
        computed |= {a.parameter for a in blueprint.analyses} | {e.solve_for for e in blueprint.equations if e.solve_for}
        for item in blueprint.intent_items:
            ask = item.predicate_expr.strip()
            asked = next((s for s in blueprint.symbols if s.name == ask), None)
            if item.role == "REQUESTED_QUANTITY" and asked is not None and asked.role == "parameter" and not asked.value_expr.strip() \
                    and ask not in computed:
                diags.append(
                    DiagnosticItem(
                        error_code="E_UNDERDETERMINED_SYSTEM",
                        offending_collection="intent_items",
                        offending_id=item.id,
                        math_explanation=f"Requested quantity {ask!r} is a free input that nothing computes. Make it the unknown of the "
                        f"condition it must satisfy: an implicit_residual equation with solve_for {ask!r} (role unknown, with its "
                        "bracket as domain), or a min_satisfying / max_satisfying analysis.",
                        valid_options=["implicit_residual equation with solve_for", "min_satisfying or max_satisfying analysis"],
                    )
                )
    for gid, tgt, _ in eq_group_list:
        if gid not in match_r:
            diags.append(
                DiagnosticItem(
                    error_code="E_OVERDETERMINED_SYSTEM",
                    offending_collection="equations",
                    offending_id=gid,
                    math_explanation=f"Equation {gid!r} over-determines symbol {tgt!r}.",
                    valid_options=[],
                )
            )

    # Pass 4b: Piecewise regime tiling
    h_lo: Fraction | None = None
    h_hi: Fraction | None = None
    if blueprint.horizon_low.strip() and blueprint.horizon_high.strip():
        try:
            h_lo = Fraction(blueprint.horizon_low.strip())
            h_hi = Fraction(blueprint.horizon_high.strip())
        except ValueError:
            pass
    state_names = {s.name for s in blueprint.symbols if s.role == "state"}
    for tgt, grp in groups.items():
        if len(grp.equations) > 1 or any(e.regime_condition.strip() for e in grp.equations):
            diags.extend(
                _check_regime_tiling(
                    tgt,
                    list(grp.equations),
                    list(grp.parsed_guards),
                    indep_var=blueprint.independent_var,
                    horizon_lo=h_lo,
                    horizon_hi=h_hi,
                    state_names=state_names,
                    dep_on_ode=(tgt in dynamic_deps and any(g.form == "ode" for g in groups.values())),
                )
            )

    # Pass 4c: Archetype / ProgramKind table (Section 5.4)
    has_ode_or_fam = ("ode" in forms_present) or bool(blueprint.families)
    has_rec = "discrete_recurrence" in forms_present
    has_res_or_map = ("implicit_residual" in forms_present) or ("fixed_point_map" in forms_present)
    has_mc = any_rand or ("monte_carlo_estimand" in forms_present)

    if (has_ode_or_fam or has_rec) and not blueprint.independent_var.strip():
        diags.append(
            DiagnosticItem(
                error_code="E_UNDERDETERMINED_SYSTEM",
                offending_collection="root",
                offending_id="independent_var",
                math_explanation="ODE, PDE, and discrete recurrence models require a declared independent_var.",
                valid_options=[],
            )
        )

    research_archetype: str | None = None
    builder_program_kind: str | None = None
    if mode == "research":
        if has_mc:
            research_archetype = "MONTE_CARLO"
        elif has_ode_or_fam:
            research_archetype = "ODE_PDE"
            diags.extend(
                DiagnosticItem(
                    error_code="E_UNSUPPORTED_ARCHETYPE",
                    offending_collection="equations",
                    offending_id=e.id,
                    math_explanation="A model with a trajectory cannot also solve residual or fixed-point equations: "
                    'remove it and its unknown symbol. A time is asked as the functional {"id":"t_x","op":"first_time",'
                    '"target":"X <= level","window_low":"","window_high":""}; an equilibrium as an analyses entry.',
                    valid_options=["remove the equation", "functionals op first_time", "analyses kind equilibrium"],
                )
                for e in blueprint.equations if e.form in ("implicit_residual", "fixed_point_map")
            )
        elif has_rec:
            diags.append(
                DiagnosticItem(
                    error_code="E_UNSUPPORTED_ARCHETYPE",
                    offending_collection="equations",
                    offending_id=next(e.id for e in blueprint.equations if e.form == "discrete_recurrence"),
                    math_explanation="Discrete-time recurrences are supported in Builder Studio only, not Research Mode.",
                    valid_options=[],
                )
            )
        elif has_res_or_map:
            research_archetype = "FIXED_POINT"
        else:
            has_param_range = any(
                s.role == "parameter"
                and s.domain_low.strip()
                and s.domain_high.strip()
                and s.domain_low.strip() != s.domain_high.strip()
                for s in blueprint.symbols
            )
            research_archetype = "PARAM_SWEEP" if has_param_range else "ALGEBRAIC_CLOSURE"
    else:
        if has_mc:
            diags.append(
                DiagnosticItem(
                    error_code="E_UNSUPPORTED_ARCHETYPE",
                    offending_collection="equations",
                    offending_id=blueprint.equations[0].id if blueprint.equations else "root",
                    math_explanation="StochasticSimulation has no Builder emitter yet.",
                    valid_options=[],
                )
            )
        elif has_ode_or_fam:
            builder_program_kind = "ODE"
        elif has_rec:
            builder_program_kind = "DiscreteTimeSystem"
        elif has_res_or_map:
            builder_program_kind = "RootFind"
        else:
            builder_program_kind = "AlgebraicMap"

    # Pass 5: Conservation pools (exact rational initial sum & symbolic derivative sum == 0)
    if not diags and blueprint.conservation_pools:
        import sympy as sp

        # Build algebraic substitutions in topological order
        alg_subs: dict[Any, Any] = {}
        for t in let_order:
            grp = groups[t]
            if len(grp.parsed_rhs) == 1:
                alg_subs[sp.Symbol(t)] = ast_to_sympy(grp.parsed_rhs[0].ast).subs(alg_subs)

        def _resolve_pool_frac(expr_s: str) -> Fraction:
            s_tok = expr_s.strip()
            if s_tok in sym_by_name and sym_by_name[s_tok].value_expr.strip():
                s_tok = sym_by_name[s_tok].value_expr.strip()
            return Fraction(s_tok)

        for pool in blueprint.conservation_pools:
            try:
                expected_total = _resolve_pool_frac(pool.total_expr)
                coeffs = [_resolve_pool_frac(c) for c in pool.coefficients]
                init_vals = [_resolve_pool_frac(sym_by_name[m].value_expr) for m in pool.members]
            except (ValueError, KeyError) as exc:
                diags.append(
                    DiagnosticItem(
                        error_code="E_CONSERVATION_MISMATCH",
                        offending_collection="conservation_pools",
                        offending_id=pool.id,
                        math_explanation=f"Pool {pool.id!r} has non-rational initial values or coefficients: {exc}",
                        valid_options=[],
                    )
                )
                continue
            init_sum = sum((c * v for c, v in zip(coeffs, init_vals)), Fraction(0))
            if init_sum != expected_total:
                diags.append(
                    DiagnosticItem(
                        error_code="E_CONSERVATION_MISMATCH",
                        offending_collection="conservation_pools",
                        offending_id=pool.id,
                        math_explanation=f"Pool {pool.id!r} initial weighted sum {init_sum} != expected total {expected_total}.",
                        valid_options=[],
                    )
                )
                continue
            # Symbolic derivative conservation check: sum(c_i * f_i) == 0
            if all(m in groups and groups[m].form == "ode" and len(groups[m].parsed_rhs) == 1 for m in pool.members):
                deriv_sum = sp.Integer(0)
                for c, m in zip(coeffs, pool.members):
                    f_sym = ast_to_sympy(groups[m].parsed_rhs[0].ast).subs(alg_subs)
                    deriv_sum += sp.Rational(c.numerator, c.denominator) * f_sym
                if sp.simplify(deriv_sum) != 0:
                    diags.append(
                        DiagnosticItem(
                            error_code="E_CONSERVATION_MISMATCH",
                            offending_collection="conservation_pools",
                            offending_id=pool.id,
                            math_explanation=f"Pool {pool.id!r} derivative sum is not identically zero: {sp.simplify(deriv_sum)}.",
                            valid_options=[],
                        )
                    )

    diags.extend(_pole_ranges(blueprint))  # last, so it never hides a structural defect

    return StructuralAnalysis(
        ok=(len(diags) == 0),
        diagnostics=tuple(diags),
        groups=groups,
        let_order=let_order,
        dynamic_deps=frozenset(dynamic_deps),
        research_archetype=research_archetype,
        builder_program_kind=builder_program_kind,
        parsed_equations=parsed_eqs,
        parsed_lhs=parsed_lhs_map,
        parsed_guards=parsed_guards_map,
    )
