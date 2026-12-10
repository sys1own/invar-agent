"""Pass 6–7 (Research): Lower `IntentBlueprint` to `FrozenSymbolTable` + `ModelBodyDraft` and seal via Rust."""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from fractions import Fraction
import json
import math
import re
from typing import Any

from invar_agent.ir.expr_ast import Binary, BoolN, Cmp, Cond, Const, Expr, parse_expr
from invar_agent.ir.query import LevelSetSpec, ProbeOutOfDomainError, TrajectoryQuery, parse_functional_target
from invar_agent.ir.units import DIM_ZERO, _dim_add, _dim_scale, _dim_sub
from invar_agent.ir.ihcg_bridge import (
    SealedSciIR,
    domain_commit_raw,
    jcs_canonicalize,
    seal_sciir_ihcg,
)
from invar_agent.ir.provenance import _NUMBER
from invar_agent.ir.schema import (
    AlgebraicClosureConfig,
    Archetype,
    AssumptionEntry,
    ConservationPoolSpec,
    FixedPointConfig,
    FrozenSymbolTable,
    IntervalBound,
    ModelBodyDraft,
    MonteCarloConfig,
    OdePdeConfig,
    ParamSweepConfig,
    RawEquationDraft,
    RawLetDraft,
    RawObligationDraft,
    ScientificDomain,
    SiDimension,
    SlotRole,
    SymbolDecl,
    derive_archetype,
)
from invar_agent.ir.state_family import BoundarySpec, StateFamily, expand_state_family
from invar_agent.ir.typechecker import scope_check_and_lower
from invar_agent.ir.unit_algebra import (
    NodeUnit,
    UnitAlgebraError,
    _infer_expr,
    parse_unit_checked,
    rewrite_expression_units,
)
from invar_agent.nl.contracts import DiagnosticItem, IntentBlueprint, IntentSymbol
from invar_agent.nl.expressions import (
    ast_to_sympy,
    eval_constant_expr,
    eval_constant_float,
    parse_and_validate_expr,
    parse_predicate,
    render_for_sciir,
)
from invar_agent.nl.structure import EquationGroup, StructuralAnalysis

DOMAIN_BLUEPRINT = 0x06

_QUANT_MAP = {
    "forall_domain": "FORALL",
    "point_eval": "FORALL",
    "at_final_time": "FORALL",
    "at_steady_state": "FORALL",
    "exists_domain": "EXISTS",
    "boundary_threshold": "BOUNDARY",
    "none": "FORALL",
}
_CMP_OP_STR = {"lt": "<", "le": "<=", "gt": ">", "ge": ">=", "eq": "==", "ne": "!="}
_REDUCTION_MAP = {
    "max": "TRAJECTORY_MAX",
    "min": "TRAJECTORY_MIN",
    "final": "TRAJECTORY_FINAL",
}


@dataclass(frozen=True)
class ResearchLoweringResult:
    ok: bool
    diagnostics: tuple[DiagnosticItem, ...]
    sealed: SealedSciIR | None = None
    blueprint_jcs: str = ""
    blueprint_digest: str = ""
    horizon_override: tuple[float, float] | None = None
    min_steps: int | None = None
    analyses: tuple[dict[str, Any], ...] = ()
    unit_conversions: tuple[dict[str, str], ...] = ()
    state_families: dict[str, dict[str, Any]] = field(default_factory=dict)


def _sanitize_for_jcs(obj: Any) -> Any:
    """Normalize `-0.0` to `0.0` and reject non-finite numbers or unsafe integers."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, int):
        if abs(obj) > 9_007_199_254_740_991:
            raise ValueError(f"Integer {obj} outside exact IEEE-754 safe range")
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} forbidden in canonical blueprint")
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, list):
        return [_sanitize_for_jcs(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _sanitize_for_jcs(v) for k, v in obj.items()}
    return obj


def canonicalize_blueprint(blueprint: IntentBlueprint) -> tuple[str, str]:
    """Return `(jcs_text, domain_0x06_blake3_hex)`."""
    clean = _sanitize_for_jcs(blueprint.model_dump(mode="json"))
    jcs_text = jcs_canonicalize(json.dumps(clean, ensure_ascii=False))
    digest = domain_commit_raw(DOMAIN_BLUEPRINT, jcs_text.encode("utf-8"))
    return jcs_text, digest


def _eval_numeric_field(text: str, declared: frozenset[str], sym_id: str) -> tuple[float | None, DiagnosticItem | None]:
    s = text.strip()
    if not s:
        return None, None
    val, diags = parse_and_validate_expr(s, declared_symbols=declared, collection="symbols", item_id=sym_id)
    if diags or val is None:
        return None, diags[0] if diags else DiagnosticItem(
            error_code="E_PARSE_SYNTAX",
            offending_collection="symbols",
            offending_id=sym_id,
            math_explanation=f"Invalid numeric expression {text!r}.",
            valid_options=[],
        )
    frac = eval_constant_expr(val.ast)
    if frac is None:
        fval_c = eval_constant_float(val.ast)
        if fval_c is not None and math.isfinite(fval_c):
            return (0.0 if fval_c == 0.0 else fval_c), None
        return None, DiagnosticItem(
            error_code="E_PARSE_SYNTAX",
            offending_collection="symbols",
            offending_id=sym_id,
            math_explanation=f"Expected a numeric constant expression for {sym_id!r}, got {text!r}.",
            valid_options=[],
        )
    fval = float(frac)
    if not math.isfinite(fval):
        return None, DiagnosticItem(
            error_code="E_PARSE_SYNTAX",
            offending_collection="symbols",
            offending_id=sym_id,
            math_explanation=f"Non-finite constant value for {sym_id!r}.",
            valid_options=[],
        )
    return (0.0 if fval == 0.0 else fval), None


def _combine_regime_group(group: EquationGroup) -> Expr:
    """Fold a piecewise regime group into nested `Cond(guard, rhs, ...)`."""
    if len(group.parsed_rhs) == 1 and group.parsed_guards[0] is None:
        return group.parsed_rhs[0].ast
    acc: Expr = group.parsed_rhs[-1].ast
    for rhs_v, guard in reversed(list(zip(group.parsed_rhs[:-1], group.parsed_guards[:-1]))):
        if guard is None:
            acc = rhs_v.ast
        else:
            acc = Cond(pred=guard, then_expr=rhs_v.ast, else_expr=acc)
    return acc


def _extract_config_settings(blueprint: IntentBlueprint) -> tuple[dict[str, float], list[DiagnosticItem]]:
    cfg: dict[str, float] = {}
    diags: list[DiagnosticItem] = []
    for item in blueprint.intent_items:
        if item.role != "SIMULATION_CONFIG" or item.config_key == "none":
            continue
        nums = _NUMBER.findall(item.predicate_expr)
        if not nums:
            continue
        try:
            cfg[item.config_key] = float(nums[-1].replace("−", "-"))
        except ValueError:
            pass
    return cfg, diags


def _rescale_query(tq: TrajectoryQuery, q_units: dict[str, NodeUnit], predicate: bool) -> TrajectoryQuery:
    """Insert the exact scale factors a query body needs; incompatible dimensions raise `UnitAlgebraError`."""
    def rewrite(text: str, target: NodeUnit | None = None):
        return rewrite_expression_units(text.replace("**", "^"), target, q_units, render_dialect="formal")

    if not predicate:
        found = rewrite(tq.body)
        return tq.model_copy(update={"body": found.rendered}) if found.changed else tq
    node = ast.parse(tq.body.replace("^", "**"), mode="eval").body
    sides = [ast.unparse(node.left), ast.unparse(node.comparators[0])]
    both = [rewrite(side) for side in sides]
    ref = 1 if both[0].unit.wildcard else 0
    if not both[ref].unit.wildcard:
        both[1 - ref] = rewrite(sides[1 - ref], both[ref].unit)
    if not any(r.changed for r in both):
        return tq
    node.left, node.comparators[0] = (ast.parse(r.rendered.replace("^", "**"), mode="eval").body for r in both)
    return tq.model_copy(update={"body": ast.unparse(node).replace("**", "^")})


def _unit_label(body: str, unit: NodeUnit, labels: dict[str, str]) -> str:
    """A unit label for a query body, accepted only when it parses back to the inferred unit."""
    def walk(n: ast.AST) -> str:
        if isinstance(n, ast.Name):
            return labels.get(n.id, "1")
        if isinstance(n, ast.UnaryOp):
            return walk(n.operand)
        if isinstance(n, ast.Call) and n.args:
            inner = walk(n.args[0])
            return f"sqrt({inner})" if getattr(n.func, "id", "") == "sqrt" else inner
        if not isinstance(n, ast.BinOp):
            return "1"
        a, b = walk(n.left), walk(n.right)
        if isinstance(n.op, ast.Pow):
            return f"({a})^{ast.unparse(n.right)}"
        if isinstance(n.op, ast.Div):
            return a if b == "1" else f"({a})/({b})"
        if isinstance(n.op, ast.Mult):
            return b if a == "1" else a if b == "1" else f"({a})*({b})"
        return b if a == "1" else a

    for label in (walk(ast.parse(body.replace("^", "**"), mode="eval").body), *labels.values(), "1"):
        try:
            parsed = parse_unit_checked(label)
        except ValueError:
            continue
        if parsed.dim == unit.dim and Fraction(str(parsed.scale)) == unit.scale:
            return label
    raise UnitAlgebraError("E_DIMENSIONAL_MISMATCH", f"No declared unit expresses {body!r}; query an observable that has one")


def lower_to_sciir(
    blueprint: IntentBlueprint,
    analysis: StructuralAnalysis,
    *,
    user_prompt: str,
    temporal_bindings: dict[str, tuple[str, str]] | None = None,
    ledger_notes: tuple[str, ...] = (),
) -> ResearchLoweringResult:
    """Lower a validated Research `IntentBlueprint` through Pass 2 + Rust `scope_check_and_lower` + `seal_sciir_ihcg`."""
    diags: list[DiagnosticItem] = []
    t_bindings = temporal_bindings or {}

    try:
        bp_jcs, bp_digest = canonicalize_blueprint(blueprint)
    except ValueError as exc:
        return ResearchLoweringResult(
            ok=False,
            diagnostics=(
                DiagnosticItem(
                    error_code="E_SCHEMA",
                    offending_collection="root",
                    offending_id="root",
                    math_explanation=str(exc),
                    valid_options=[],
                ),
            ),
        )

    ir_id = f"nl_{bp_digest[:16]}"
    declared_names = frozenset(s.name for s in blueprint.symbols)

    # 1. Parse symbol units (Pass 2)
    sym_units: dict[str, NodeUnit] = {}
    parsed_unit_objs: dict[str, Any] = {}
    for s in blueprint.symbols:
        try:
            up = parse_unit_checked(s.unit or "1")
            parsed_unit_objs[s.name] = up
            sym_units[s.name] = NodeUnit(dim=up.dim, scale=up.scale, offset=up.offset, kind=up.kind)
        except UnitAlgebraError as exc:
            diags.append(
                DiagnosticItem(
                    error_code=exc.code,  # type: ignore[arg-type]
                    offending_collection="symbols",
                    offending_id=s.name,
                    math_explanation=exc.message,
                    valid_options=[],
                )
            )
    if diags:
        return ResearchLoweringResult(ok=False, diagnostics=tuple(diags), blueprint_jcs=bp_jcs, blueprint_digest=bp_digest)

    # 2. Extract config settings and check forcing step cap (<= 4096)
    cfg_vals, cfg_diags = _extract_config_settings(blueprint)
    diags.extend(cfg_diags)
    has_piecewise = any(len(g.equations) > 1 for g in analysis.groups.values())
    min_steps = int(cfg_vals["min_steps"]) if "min_steps" in cfg_vals else None
    if min_steps is not None and has_piecewise and min_steps > 4096:
        diags.append(
            DiagnosticItem(
                error_code="E_CONTRACT_VIOLATION",
                offending_collection="intent_items",
                offending_id="min_steps",
                math_explanation=f"Requested min_steps={min_steps} exceeds piecewise forcing alignment cap of 4096.",
                valid_options=["4096"],
            )
        )

    # Compiler-owned Euler-Maruyama step size.  It is internal (`dt_step`) so the
    # user cannot forge it, but it must have a concrete value before symbol validation.
    dt_sym = next((s for s in blueprint.symbols if s.name == "dt_step"), None)
    if dt_sym is not None and not dt_sym.value_expr.strip():
        try:
            h_lo_f = float(Fraction(blueprint.horizon_low.strip())) if blueprint.horizon_low.strip() else 0.0
            h_hi_f = float(Fraction(blueprint.horizon_high.strip())) if blueprint.horizon_high.strip() else 1.0
        except ValueError:
            h_lo_f, h_hi_f = 0.0, 1.0
        n_steps = max(64, min(4096, int(min_steps or 256)))
        dt_val = (h_hi_f - h_lo_f) / n_steps if h_hi_f > h_lo_f else 1.0 / n_steps
        # A recurrence that never uses the step is counted in whole steps: one per unit of its index.
        span = h_hi_f - h_lo_f
        if not any("dt_step" in re.findall(r"[A-Za-z_]\w*", e.rhs) for e in blueprint.equations) and span == int(span) and 1 <= span <= 4096:
            dt_val = 1.0
        blueprint = blueprint.model_copy(
            update={
                "symbols": [
                    s.model_copy(update={"value_expr": format(dt_val, ".17g")}) if s.name == "dt_step" else s
                    for s in blueprint.symbols
                ]
            }
        )

    # 3. Validate 3-axis functional queries (Pillar 1)
    # Parsed cleanly after symbol/family expansion below so all expanded nodes & units exist.

    if diags:
        return ResearchLoweringResult(ok=False, diagnostics=tuple(diags), blueprint_jcs=bp_jcs, blueprint_digest=bp_digest)

    # 4. Build FrozenSymbolTable (symbols, roles, bounds, initial values)
    # Determine which auxiliary / input_signal symbols become LetBindings vs DERIVED_OBSERVABLE
    # Rule (Section 4.4): auxiliary / input_signal -> LetBinding if any dynamics depends on it, else DERIVED_OBSERVABLE
    let_targets: list[str] = []
    obs_targets: list[str] = []
    # The unknown of a residual or fixed-point map is solved for, whatever role it was declared with.
    solved_unknowns = {t for t, g in analysis.groups.items() if g.form in ("implicit_residual", "fixed_point_map")}
    for t in analysis.let_order:
        s = next((x for x in blueprint.symbols if x.name == t), None)
        if s is None or t in solved_unknowns:
            continue
        if s.role in ("auxiliary", "input_signal", "output_metric") and t in analysis.dynamic_deps:
            let_targets.append(t)
        elif s.role in ("auxiliary", "input_signal", "output_metric"):
            obs_targets.append(t)

    # Also ensure any let dependency of a let is a let (Chk-ODE-RHS: observables never feed lets/dynamics)
    let_set = set(let_targets)
    changed = True
    while changed:
        changed = False
        for t in list(let_set):
            for dep in analysis.groups[t].free_symbols:
                if dep in obs_targets and dep not in let_set:
                    obs_targets.remove(dep)
                    let_set.add(dep)
                    changed = True
    let_targets = [t for t in analysis.let_order if t in let_set]

    # Monte Carlo execution needs explicit immutable stream controls so paired
    # replicate audits can bind seed/counter/channel/uniform slots deterministically.
    if analysis.research_archetype == "MONTE_CARLO":
        existing_mc = {x.name for x in blueprint.symbols}
        mc_symbols = list(blueprint.symbols)
        seed_val = str(int(cfg_vals.get("seed", 42)))

        def _mc_sym(name: str, value: str, lo: str = "", hi: str = "") -> IntentSymbol:
            return IntentSymbol(
                name=name, role="constant", unit="1", value_expr=value,
                domain_low=lo, domain_high=hi, positivity="nonnegative",
                discrete_values=[], provenance="derived",
                description="Compiler-owned Monte Carlo stream control",
            )

        recurrent_sde = any(g.form == "discrete_recurrence" for g in analysis.groups.values())
        stream_controls = [
            ("mc_seed", seed_val, seed_val, seed_val),
            ("mc_counter", "0", "0", "0"),
            ("mc_channel", "0", "0", "0"),
        ]
        if not recurrent_sde:
            stream_controls.insert(0, ("mc_uniform", "0.5", "0.0", "1.0"))
        for name, value, lo, hi in stream_controls:
            if name not in existing_mc:
                mc_sym = _mc_sym(name, value, lo, hi)
                mc_symbols.append(mc_sym)
                up = parse_unit_checked("1")
                parsed_unit_objs[name] = up
                sym_units[name] = NodeUnit(dim=up.dim, scale=up.scale, offset=up.offset, kind=up.kind)
        blueprint = blueprint.model_copy(update={"symbols": mc_symbols})

    symbol_decls: list[SymbolDecl] = []
    family_state_names = {f.state_name for f in blueprint.families}
    sym_numeric_values: dict[str, float] = {}

    for s in blueprint.symbols:
        if s.name in let_set or s.name in family_state_names:
            # Let bindings are declared in ModelBodyDraft.let_bindings, not FrozenSymbolTable
            if s.value_expr.strip():
                v, _ = _eval_numeric_field(s.value_expr, frozenset(), s.name)
                if v is not None:
                    sym_numeric_values[s.name] = v
            continue
        val, vdiag = _eval_numeric_field(s.value_expr, frozenset(), s.name)
        if vdiag:
            diags.append(vdiag)
            continue
        lo, ldiag = _eval_numeric_field(s.domain_low, frozenset(), s.name)
        hi, hdiag = _eval_numeric_field(s.domain_high, frozenset(), s.name)
        if ldiag:
            diags.append(ldiag)
        if hdiag:
            diags.append(hdiag)
        if val is not None:
            sym_numeric_values[s.name] = val

        if s.role in ("state", "constant") and val is None:
            diags.append(
                DiagnosticItem(
                    error_code="E_UNDERDETERMINED_SYSTEM",
                    offending_collection="symbols",
                    offending_id=s.name,
                    math_explanation=f"{s.role} symbol {s.name!r} requires a numeric value_expr.",
                    valid_options=[],
                )
            )
            continue

        if s.role == "state" or s.name in solved_unknowns:
            slot_role = SlotRole.STATE
        elif s.role == "parameter" or (s.role == "input_signal" and s.name not in analysis.groups):
            slot_role = SlotRole.CONTROL_PARAM
        elif s.role == "constant":
            slot_role = SlotRole.CONSTANT
        elif s.role == "independent":
            slot_role = SlotRole.INDEPENDENT_VAR
        else:
            slot_role = SlotRole.DERIVED_OBSERVABLE

        bounds = IntervalBound(lo=lo, hi=hi) if (lo is not None and hi is not None) else None
        if slot_role in (SlotRole.CONTROL_PARAM, SlotRole.CONSTANT) and bounds is None and val is not None:
            bounds = IntervalBound(lo=val, hi=val)

        dvals: list[float] | None = None
        if s.discrete_values:
            dvals = []
            for dv in s.discrete_values:
                fv, fdiag = _eval_numeric_field(dv, frozenset(), s.name)
                if fdiag:
                    diags.append(fdiag)
                elif fv is not None:
                    dvals.append(fv)

        up = parsed_unit_objs[s.name]
        dim_obj = SiDimension(
            exponents=[(f.numerator, f.denominator) for f in up.dim],
            unit_label=s.unit or "1",
        )
        default_val = (
            val
            if val is not None
            else (0.5 * (lo + hi) if (lo is not None and hi is not None) else 0.0)
        )
        symbol_decls.append(
            SymbolDecl(
                name=s.name,
                role=slot_role,
                dimension=dim_obj,
                initial_or_default=default_val,
                domain=bounds,
                strictly_positive=(s.positivity == "positive"),
                discrete_values=dvals,
                description=s.description,
            )
        )

    # Expand PDE families via hardened `expand_state_family`
    family_dynamics: list[RawEquationDraft] = []
    fam_meta: dict[str, dict[str, Any]] = {}
    state_families: dict[str, dict[str, Any]] = {}
    const_vals = {s.name: s.value_expr.strip() for s in blueprint.symbols if s.value_expr.strip()}
    for fam in blueprint.families:
        base_sym = next(s for s in blueprint.symbols if s.name == fam.state_name)
        base_up = parsed_unit_objs[fam.state_name]
        bcs = [
            BoundarySpec(axis=ai, side=side, kind=kind.upper(), value_text=val or "0.0")  # type: ignore[arg-type]
            for ai, ax in enumerate(fam.axes)
            for side, kind, val in (("LOW", ax.bc_low_kind, ax.bc_low_value), ("HIGH", ax.bc_high_kind, ax.bc_high_value))
        ]
        sf = StateFamily(
            name=fam.state_name, shape=[ax.grid_points for ax in fam.axes],
            length_symbols=[ax.length_symbol for ax in fam.axes], coordinate_symbols=[ax.coordinate_symbol for ax in fam.axes],
            initial_text=base_sym.value_expr or "0.0", rhs_text=fam.rhs_expr, boundaries=bcs,
        )
        length_vals = {ax.length_symbol: sym_numeric_values.get(ax.length_symbol, 1.0) for ax in fam.axes}
        fam_meta[fam.state_name] = {"shape": sf.shape, "lengths": [Fraction(str(length_vals[ax.length_symbol])) for ax in fam.axes]}
        try:
            exp_res = expand_state_family(sf, length_values=length_vals, existing_symbol_count=len(symbol_decls), initial_env=sym_numeric_values)
        except ValueError as exc:
            code = "E_STATE_FAMILY_BUDGET" if "BUDGET" in str(exc) else "E_CONTRACT_VIOLATION"
            diags.append(DiagnosticItem(error_code=code, offending_collection="families", offending_id=fam.id, math_explanation=str(exc), valid_options=[]))  # type: ignore[arg-type]
            continue
        per_flags = [any(b.axis == ai and b.kind == "PERIODIC" for b in bcs) for ai in range(len(sf.shape))]
        state_families[fam.state_name] = {
            "shape": list(sf.shape), "lengths": [float(length_vals[ax.length_symbol]) for ax in fam.axes],
            "periodic": per_flags, "nodes": [sl["name"] for sl in exp_res["slots"]],
            "sf_spec": {"family": sf.model_dump(mode="json"), "length_values": dict(length_vals), "initial_env": dict(sym_numeric_values)},
        }
        for sl in exp_res["slots"]:
            symbol_decls.append(SymbolDecl(
                name=sl["name"], role=SlotRole.STATE if sl["role"] == "STATE" else SlotRole.CONSTANT,
                dimension=SiDimension(exponents=[(f.numerator, f.denominator) for f in base_up.dim], unit_label=base_sym.unit or "1"),
                initial_or_default=sl["initial_or_default"],
            ))
            sym_units[sl["name"]] = sym_units[fam.state_name]
        family_dynamics.extend(RawEquationDraft(target=d["target"], semantics="DERIVATIVE", expr_text=d["expr_text"]) for d in exp_res["equations"])

    # Parse functionals into legacy bare-state reductions vs 3-axis TrajectoryQuery specs
    indep_unit = sym_units.get(blueprint.independent_var) if blueprint.independent_var else None
    decl_names_for_q = [sd.name for sd in symbol_decls] + [f.id for f in blueprint.functionals]
    state_decl_names = {sd.name for sd in symbol_decls if sd.role == SlotRole.STATE}
    is_mc = analysis.research_archetype == "MONTE_CARLO"
    queries: list[TrajectoryQuery] = []
    legacy_functionals: list[tuple[Any, str]] = []

    symbol_labels = {sd.name: sd.dimension.unit_label or "1" for sd in symbol_decls}
    indep_label = symbol_labels.get(blueprint.independent_var or "", "1")

    def _query_units(tq: TrajectoryQuery) -> tuple[TrajectoryQuery, NodeUnit, str]:
        """Rescale the query body to consistent units and return its result unit with a label."""
        labels = symbol_labels | {f"__probe_{i}": symbol_labels.get(pr.family, "1") for i, pr in enumerate(tq.probes)}
        q_units = dict(sym_units) | {f"__probe_{i}": sym_units[pr.family] for i, pr in enumerate(tq.probes) if pr.family in sym_units}
        predicate = tq.op == "first_time" or tq.aggregator == "PROB"
        tq = _rescale_query(tq, q_units, predicate)
        if tq.op in ("first_time", "period") and tq.aggregator != "PROB":
            return tq, indep_unit or NodeUnit(dim=DIM_ZERO, scale=Fraction(1)), indep_label
        if predicate:
            return tq, NodeUnit(dim=DIM_ZERO, scale=Fraction(1)), "1"
        try: _, b_nu = _infer_expr(parse_expr(tq.body, "formal"), q_units, [])
        except Exception: return tq, NodeUnit(dim=DIM_ZERO, scale=Fraction(1), wildcard=True), "1"
        b_nu = NodeUnit(dim=b_nu.dim, scale=Fraction(str(b_nu.scale)), offset=b_nu.offset, kind=b_nu.kind)
        label = _unit_label(tq.body, b_nu, labels)
        if tq.op == "integral" and indep_unit is not None:
            return tq, NodeUnit(dim=_dim_add(b_nu.dim, indep_unit.dim), scale=b_nu.scale * Fraction(str(indep_unit.scale))), f"({label})*({indep_label})"
        if tq.aggregator == "VARIANCE":
            return tq, NodeUnit(dim=_dim_scale(b_nu.dim, Fraction(2)), scale=b_nu.scale * b_nu.scale), f"({label})^2"
        return tq, b_nu, label

    for fn in blueprint.functionals:
        try:
            tq = parse_functional_target(
                fn.target, output=fn.id, op=fn.op, window_low=fn.window_low, window_high=fn.window_high,
                horizon_low=blueprint.horizon_low, horizon_high=blueprint.horizon_high,
                declared_symbols=decl_names_for_q, families=fam_meta, constants=const_vals, is_monte_carlo=is_mc,
            )
        except ProbeOutOfDomainError as exc:
            diags.append(DiagnosticItem(error_code="E_PROBE_OUT_OF_DOMAIN", offending_collection="functionals", offending_id=fn.id, math_explanation=str(exc), valid_options=exc.valid_options))
            continue
        except ValueError as exc:
            diags.append(DiagnosticItem(error_code="E_CONTRACT_VIOLATION", offending_collection="functionals", offending_id=fn.id, math_explanation=str(exc), valid_options=[]))
            continue
        try:
            tq, q_nu, unit_lbl = _query_units(tq)
        except ValueError as exc:
            code, why = getattr(exc, "code", "E_CONTRACT_VIOLATION"), getattr(exc, "message", str(exc))
            diags.append(DiagnosticItem(error_code=code, offending_collection="functionals", offending_id=fn.id, math_explanation=why, valid_options=[]))
            continue
        sym_units[fn.id] = q_nu
        symbol_decls.append(SymbolDecl(name=fn.id, role=SlotRole.DERIVED_OBSERVABLE, dimension=SiDimension(exponents=[(f.numerator, f.denominator) for f in q_nu.dim], unit_label=unit_lbl), description=f"Trajectory {fn.op} of {fn.target}"))
        if fn.op in ("max", "min", "final") and not tq.t_start and not tq.t_end and tq.aggregator == "NONE" and not tq.probes and tq.body in state_decl_names:
            legacy_functionals.append((fn, tq.body))
        else:
            queries.append(tq)

    if diags:
        return ResearchLoweringResult(ok=False, diagnostics=tuple(diags), blueprint_jcs=bp_jcs, blueprint_digest=bp_digest)

    # 5. Pass 2 unit-scale rewriting for lets, dynamics, and observables
    unit_conversions: list[dict[str, str]] = []
    let_drafts: list[RawLetDraft] = []
    dyn_drafts: list[RawEquationDraft] = list(family_dynamics)
    obs_drafts: list[RawEquationDraft] = []

    for t in let_targets:
        grp = analysis.groups[t]
        combined = _combine_regime_group(grp)
        try:
            rew = rewrite_expression_units(combined, sym_units.get(t), sym_units, render_dialect="sci_text")
        except UnitAlgebraError as exc:
            diags.append(
                DiagnosticItem(
                    error_code=exc.code,  # type: ignore[arg-type]
                    offending_collection="equations",
                    offending_id=grp.equations[0].id,
                    math_explanation=exc.message,
                    valid_options=[],
                )
            )
            continue
        up_t = parsed_unit_objs.get(t)
        let_dim = (
            SiDimension(
                exponents=[(f.numerator, f.denominator) for f in up_t.dim],
                unit_label=next((s.unit for s in blueprint.symbols if s.name == t), "1") or "1",
            )
            if up_t is not None
            else None
        )
        let_drafts.append(RawLetDraft(name=t, expr_text=render_for_sciir(rew.expr), dimension=let_dim))
        if rew.changed:
            unit_conversions.append({"target": t, "factors": ", ".join(c.factor for c in rew.conversions)})

    for tgt, grp in analysis.groups.items():
        if grp.form not in ("ode", "implicit_residual", "fixed_point_map", "discrete_recurrence", "monte_carlo_estimand"):
            continue
        combined = _combine_regime_group(grp)
        if grp.form == "ode":
            sem = "DERIVATIVE"
            tu = sym_units.get(tgt)
            if tu is not None and indep_unit is not None:
                sc = (
                    tu.scale / indep_unit.scale
                    if isinstance(tu.scale, Fraction) and isinstance(indep_unit.scale, Fraction)
                    else float(tu.scale) / float(indep_unit.scale)
                )
                eff_target: NodeUnit | None = NodeUnit(dim=_dim_sub(tu.dim, indep_unit.dim), scale=sc)
            else:
                eff_target = tu
        elif grp.form == "implicit_residual":
            sem = "RESIDUAL"
            eff_target = None
        elif grp.form in ("fixed_point_map", "discrete_recurrence"):
            sem = "MAP"
            eff_target = sym_units.get(tgt)
        else:
            sem = "ASSIGN"
            eff_target = sym_units.get(tgt)
        try:
            rew = rewrite_expression_units(combined, eff_target, sym_units, render_dialect="sci_text")
        except UnitAlgebraError as exc:
            diags.append(
                DiagnosticItem(
                    error_code=exc.code,  # type: ignore[arg-type]
                    offending_collection="equations",
                    offending_id=grp.equations[0].id,
                    math_explanation=exc.message,
                    valid_options=[],
                )
            )
            continue
        dyn_drafts.append(RawEquationDraft(target=tgt, semantics=sem, expr_text=render_for_sciir(rew.expr)))
        if rew.changed:
            unit_conversions.append({"target": tgt, "factors": ", ".join(c.factor for c in rew.conversions)})

    # Helper: lift bare numeric literals added/subtracted to a dimensioned target
    # (e.g. T_K = T_C + 273.15) into explicit dimensioned CONSTANT symbols so
    # downstream Buckingham-Pi dimensional homogeneity checks stay strictly exact.
    _offset_idx = 0

    def _lift_dim_offset(expr_node: Expr, target_unit: NodeUnit | None, target_label: str) -> Expr:
        nonlocal _offset_idx
        if target_unit is None or all(e == 0 for e in target_unit.dim):
            return expr_node
        from invar_agent.ir.expr_ast import Binary as _Binary, Const as _Const, Sym as _Sym, Unary as _Unary

        if not isinstance(expr_node, _Binary) or expr_node.op not in ("add", "sub"):
            return expr_node

        def _const_val(n: Expr) -> float | None:
            if isinstance(n, _Const):
                return n.as_float()
            if isinstance(n, _Unary) and n.op == "neg" and isinstance(n.arg, _Const):
                return -n.arg.as_float()
            return None

        lv = _const_val(expr_node.lhs)
        rv = _const_val(expr_node.rhs)
        if (lv is None) == (rv is None):
            return expr_node
        val = rv if rv is not None else lv
        assert val is not None
        cname = f"_dim_offset_{_offset_idx}"
        while cname in declared_names or any(sd.name == cname for sd in symbol_decls):
            _offset_idx += 1
            cname = f"_dim_offset_{_offset_idx}"
        _offset_idx += 1
        symbol_decls.append(
            SymbolDecl(
                name=cname,
                role=SlotRole.CONSTANT,
                dimension=SiDimension(
                    exponents=[(f.numerator, f.denominator) for f in target_unit.dim],
                    unit_label=target_label or "1",
                ),
                initial_or_default=val,
                domain=IntervalBound(lo=val, hi=val),
            )
        )
        if rv is not None:
            return _Binary(op=expr_node.op, lhs=expr_node.lhs, rhs=_Sym(name=cname))
        return _Binary(op=expr_node.op, lhs=_Sym(name=cname), rhs=expr_node.rhs)

    for t in obs_targets:
        grp = analysis.groups[t]
        combined = _combine_regime_group(grp)
        try:
            rew = rewrite_expression_units(combined, sym_units.get(t), sym_units, render_dialect="sci_text")
        except UnitAlgebraError as exc:
            diags.append(
                DiagnosticItem(
                    error_code=exc.code,  # type: ignore[arg-type]
                    offending_collection="equations",
                    offending_id=grp.equations[0].id,
                    math_explanation=exc.message,
                    valid_options=[],
                )
            )
            continue
        lifted_expr = _lift_dim_offset(rew.expr, sym_units.get(t), next((s.unit for s in blueprint.symbols if s.name == t), "1"))
        obs_drafts.append(RawEquationDraft(target=t, semantics="ASSIGN", expr_text=render_for_sciir(lifted_expr)))
        if rew.changed:
            unit_conversions.append({"target": t, "factors": ", ".join(c.factor for c in rew.conversions)})

    # Add plain bare-state legacy functional observables (TrajectoryQuery items live in ir.queries)
    for fn, resolved_state in legacy_functionals:
        obs_drafts.append(
            RawEquationDraft(
                target=fn.id,
                semantics="ASSIGN",
                expr_text=resolved_state,
                reduction=_REDUCTION_MAP[fn.op],
            )
        )

    # 6. Lower HYPOTHESIS_CLAIM items to RawObligationDraft (never mutating claim numbers!)
    obligations: list[RawObligationDraft] = []
    all_decl_and_func = declared_names | frozenset(f.id for f in blueprint.functionals)
    parameter_names = {s.name for s in blueprint.symbols if s.role in ("parameter", "constant")}
    for item in blueprint.intent_items:
        if item.role != "HYPOTHESIS_CLAIM":
            continue
        pred_text = item.predicate_expr
        if item.id in t_bindings:
            orig_state, fn_id = t_bindings[item.id]
            pred_text = re.sub(rf"\b{re.escape(orig_state)}\b", fn_id, pred_text)
        pred_ast, pred_syms, pdiags = parse_predicate(
            pred_text,
            declared_symbols=all_decl_and_func,
            collection="intent_items",
            item_id=item.id,
        )
        if pdiags or pred_ast is None:
            diags.extend(pdiags)
            continue

        # Flatten conjunctions; reject `!=`
        cmps: list[Cmp] = []

        def _collect_cmps(p: Any) -> bool:
            if isinstance(p, Cmp):
                cmps.append(p)
                return True
            if isinstance(p, BoolN) and p.op == "and":
                return all(_collect_cmps(a) for a in p.args)
            return False

        if not _collect_cmps(pred_ast):
            diags.append(
                DiagnosticItem(
                    error_code="E_UNSUPPORTED_SYNTAX",
                    offending_collection="intent_items",
                    offending_id=item.id,
                    math_explanation=f"Hypothesis claim {item.id!r} must be a comparison or conjunction of comparisons.",
                    valid_options=[],
                )
            )
            continue

        # Claim unit check (Section 5.2 rule 7): never rewrite claim numbers; synthesize `<sym>_claim_unit` if needed
        claim_unit_parse = None
        if item.unit.strip():
            try:
                claim_unit_parse = parse_unit_checked(item.unit.strip())
            except UnitAlgebraError as exc:
                diags.append(
                    DiagnosticItem(
                        error_code="E_CLAIM_UNIT_MISMATCH",
                        offending_collection="intent_items",
                        offending_id=item.id,
                        math_explanation=exc.message,
                        valid_options=[],
                    )
                )
                continue

        thresholds = _NUMBER.findall(item.predicate_expr)
        for idx_c, cmp_node in enumerate(cmps):
            if cmp_node.op == "ne":
                diags.append(
                    DiagnosticItem(
                        error_code="E_UNSUPPORTED_SYNTAX",
                        offending_collection="intent_items",
                        offending_id=item.id,
                        math_explanation=f"Inequality '!=' is not supported in obligation {item.id!r}.",
                        valid_options=["<", "<=", ">", ">=", "=="],
                    )
                )
                continue

            def _render_obligation_side(node: Any) -> str:
                from invar_agent.ir.expr_ast import Const as _Const
                if isinstance(node, _Const):
                    fr = node.as_fraction()
                    n, d = fr.numerator, fr.denominator
                    if d == 1:
                        return str(n)
                    # Exact terminating decimal iff denominator has only factors 2 and 5
                    rem = d
                    p2 = p5 = 0
                    while rem % 2 == 0:
                        rem //= 2
                        p2 += 1
                    while rem % 5 == 0:
                        rem //= 5
                        p5 += 1
                    if rem == 1:
                        k = max(p2, p5)
                        scaled = abs(n) * (10**k // d)
                        sign = "-" if n < 0 else ""
                        s_val = str(scaled).rjust(k + 1, "0")
                        dec = f"{s_val[:-k]}.{s_val[-k:]}".rstrip("0").rstrip(".")
                        return f"{sign}{dec}"
                return render_for_sciir(node)

            lhs_text = _render_obligation_side(cmp_node.lhs)
            rhs_text = _render_obligation_side(cmp_node.rhs)

            if claim_unit_parse is not None:
                from invar_agent.ir.expr_ast import Sym as _Sym

                if isinstance(cmp_node.lhs, _Sym) and cmp_node.lhs.name in sym_units:
                    su = sym_units[cmp_node.lhs.name]
                    if su.dim != claim_unit_parse.dim:
                        diags.append(
                            DiagnosticItem(
                                error_code="E_CLAIM_UNIT_MISMATCH",
                                offending_collection="intent_items",
                                offending_id=item.id,
                                math_explanation=f"Claim {item.id!r} unit {item.unit!r} has incompatible dimension with {cmp_node.lhs.name!r}.",
                                valid_options=[],
                            )
                        )
                        continue
                    if su.scale != claim_unit_parse.scale:
                        # Add derived observable `<name>_claim_unit = factor * <name>`
                        from invar_agent.ir.unit_algebra import _scale_ratio

                        fac = _scale_ratio(su.scale, claim_unit_parse.scale)
                        cu_name = f"{cmp_node.lhs.name}_claim_unit"
                        if not any(sd.name == cu_name for sd in symbol_decls):
                            symbol_decls.append(
                                SymbolDecl(
                                    name=cu_name,
                                    role=SlotRole.DERIVED_OBSERVABLE,
                                    dimension=SiDimension(
                                        exponents=[(f.numerator, f.denominator) for f in claim_unit_parse.dim],
                                        unit_label=item.unit.strip(),
                                    ),
                                    description=f"Claim-unit projection of {cmp_node.lhs.name}",
                                )
                            )
                            obs_drafts.append(
                                RawEquationDraft(
                                    target=cu_name,
                                    semantics="ASSIGN",
                                    expr_text=f"({fac.numerator}/{fac.denominator}) * {cmp_node.lhs.name}",
                                )
                            )
                        lhs_text = cu_name

            ob_id = item.id if len(cmps) == 1 else f"{item.id}_{idx_c + 1}"
            # A claim about an expression of parameters alone is a claim about a derived quantity; the
            # bare bound on one parameter stays as written (it only restates the input).
            for side, other in ((cmp_node.lhs, cmp_node.rhs), (cmp_node.rhs, cmp_node.lhs)):
                if not (isinstance(side, Binary) and isinstance(other, Const)):
                    continue
                names = {str(v) for v in ast_to_sympy(side).free_symbols}
                if names and names <= parameter_names:
                    try:
                        rewritten = rewrite_expression_units(side, None, sym_units, render_dialect="sci_text").expr
                        _, node_unit = _infer_expr(side, sym_units, [])
                    except UnitAlgebraError:
                        continue
                    derived = f"{ob_id}_value"
                    symbol_decls.append(SymbolDecl(
                        name=derived, role=SlotRole.DERIVED_OBSERVABLE,
                        dimension=SiDimension(exponents=[(f.numerator, f.denominator) for f in node_unit.dim], unit_label="1"),
                        description=f"Quantity bounded by claim {item.id}",
                    ))
                    obs_drafts.append(RawEquationDraft(target=derived, semantics="ASSIGN", expr_text=render_for_sciir(rewritten)))
                    if side is cmp_node.lhs:
                        lhs_text = derived
                    else:
                        rhs_text = derived
            obligations.append(
                RawObligationDraft(
                    id=ob_id,
                    quantifier=_QUANT_MAP.get(item.quantifier, "FORALL"),
                    lhs_text=lhs_text,
                    comparator=_CMP_OP_STR[cmp_node.op],
                    rhs_text=rhs_text,
                    tolerance=1e-9,
                    epistemic_origin="USER_PROMPT",
                    source_text=item.predicate_expr,
                    provenance={
                        "origin": "USER_PROMPT",
                        "quote": item.source_quote,
                        "thresholds": list(thresholds),
                    },
                )
            )

    # Pillar 2: a min_satisfying / max_satisfying analysis becomes a LevelSetSpec; its level is the
    # condition of the search, never a hypothesis about the model.
    level_set_spec: LevelSetSpec | None = None
    ls_analyses = [a for a in blueprint.analyses if a.kind in ("min_satisfying", "max_satisfying")]
    if len(ls_analyses) == 1:
        an = ls_analyses[0]
        want = "min" if an.kind == "min_satisfying" else "max"
        flip_cmp = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}
        all_sym_names = frozenset(decl_names_for_q)
        for item in blueprint.intent_items:
            if item.role not in ("HYPOTHESIS_CLAIM", "REQUESTED_QUANTITY") or item.quantifier != "boundary_threshold":
                continue
            p_ast, p_syms, _ = parse_predicate(item.predicate_expr, declared_symbols=all_sym_names, collection="intent_items", item_id=item.id)
            if isinstance(p_ast, Cmp) and p_ast.op in ("lt", "le", "gt", "ge") and an.output in p_syms:
                l_txt, r_txt, cmp_str = render_for_sciir(p_ast.lhs), render_for_sciir(p_ast.rhs), _CMP_OP_STR[p_ast.op]
                tau_txt, op_final = (r_txt, cmp_str) if l_txt == an.output else (l_txt, flip_cmp[cmp_str])
                # A level written through a named constant (`h_final >= h_target`) is that constant's value.
                named = {s.name: s.value_expr.strip() for s in blueprint.symbols if s.role == "constant" and s.value_expr.strip()}
                tau_txt = re.sub(r"[A-Za-z_]\w*", lambda m_: f"({named[m_.group(0)]})" if m_.group(0) in named else m_.group(0), tau_txt)
                tau_f, _ = _eval_numeric_field(tau_txt, frozenset(), item.id)
                if tau_f is not None:
                    level_set_spec = LevelSetSpec(parameter=an.parameter, query_output=an.output, comparator=op_final, threshold=float(tau_f), want=want)  # type: ignore[arg-type]
                    break
    if ls_analyses and level_set_spec is None:
        diags.append(DiagnosticItem(error_code="E_UNDERDETERMINED_SYSTEM", offending_collection="analyses", offending_id=ls_analyses[0].id,
                                    math_explanation="Exactly one boundary search with one numeric boundary_threshold comparison is supported per request.", valid_options=[]))

    if diags:
        return ResearchLoweringResult(ok=False, diagnostics=tuple(diags), blueprint_jcs=bp_jcs, blueprint_digest=bp_digest)

    # 7. Conservation pools & archetype config
    sym_val_lookup = {s.name: s.value_expr.strip() for s in blueprint.symbols if s.value_expr.strip()}

    def _pool_num(tok: str) -> float:
        s_tok = tok.strip()
        if s_tok in sym_val_lookup:
            s_tok = sym_val_lookup[s_tok]
        return float(Fraction(s_tok))

    pool_specs: list[ConservationPoolSpec] = []
    for p in blueprint.conservation_pools:
        pool_specs.append(
            ConservationPoolSpec(
                pool_id=p.id,
                member_states=list(p.members),
                stoichiometry=[_pool_num(c) for c in p.coefficients],
                expected_total=_pool_num(p.total_expr),
            )
        )

    arch_str = analysis.research_archetype or "ALGEBRAIC_CLOSURE"
    arch_enum = Archetype(arch_str)
    horizon_override: tuple[float, float] | None = None
    if arch_enum == Archetype.ODE_PDE:
        h_lo = float(Fraction(blueprint.horizon_low.strip())) if blueprint.horizon_low.strip() else 0.0
        h_hi = float(Fraction(blueprint.horizon_high.strip())) if blueprint.horizon_high.strip() else 10.0
        horizon_override = (h_lo, h_hi)
        config: Any = OdePdeConfig(
            t_span=(h_lo, h_hi),
            rtol=cfg_vals.get("rel_tol", 1e-6),
            atol=cfg_vals.get("abs_tol", 1e-9),
            sample_points=min(4096, max(200, min_steps or 200)),
        )
    elif arch_enum == Archetype.MONTE_CARLO:
        config = MonteCarloConfig(
            replicates=int(cfg_vals.get("mc_samples", 1000)),
            base_seed=int(cfg_vals.get("seed", 42)),
            confidence_alpha=float(cfg_vals.get("confidence_alpha", 0.05)),
        )
    elif arch_enum == Archetype.FIXED_POINT:
        config = FixedPointConfig(
            max_newton_iters=int(cfg_vals.get("max_iterations", 64)),
            residual_tol=cfg_vals.get("abs_tol", 1e-10),
        )
    elif arch_enum == Archetype.PARAM_SWEEP:
        config = ParamSweepConfig(points_per_axis=int(cfg_vals.get("grid_points", 25)))
    else:
        config = AlgebraicClosureConfig()

    # 8. Assumptions ledger
    assumptions: list[AssumptionEntry] = [
        AssumptionEntry(
            id=a.id,
            statement=f"{a.symbol_or_eq_ref}: {a.assumption_text}",
            source=a.justification or "NL_LEDGER",
            falsifiable_impact="",
        )
        for a in blueprint.assumptions_ledger
    ]
    for idx_n, note in enumerate(ledger_notes):
        assumptions.append(
            AssumptionEntry(
                id=f"compiler_nl_{idx_n + 1}",
                statement=note,
                source="COMPILER_NL",
                falsifiable_impact="",
            )
        )
    for idx_u, conv in enumerate(unit_conversions):
        assumptions.append(
            AssumptionEntry(
                id=f"compiler_unit_{idx_u + 1}",
                statement=f"Unit scale conversion on {conv['target']}: {conv['factors']}",
                source="COMPILER_NL",
                falsifiable_impact="Exact rational unit conversion factor",
            )
        )

    table = FrozenSymbolTable(
        ir_id=ir_id,
        domain=ScientificDomain(blueprint.scientific_domain),
        archetype=arch_enum,
        symbols=symbol_decls,
        conservation_pools=pool_specs,
        assumptions_ledger=assumptions,
    ).assign_canonical_slot_indices()
    body = ModelBodyDraft(
        config=config,
        let_bindings=let_drafts,
        dynamics_or_residuals=dyn_drafts,
        observables=obs_drafts,
        obligations=obligations,
    )

    # Cross-check with existing `derive_archetype` (Section 5.4)
    derived_arch, _ = derive_archetype(table, draft=body)
    if derived_arch != arch_enum:
        table = table.model_copy(update={"archetype": derived_arch})

    outcome = scope_check_and_lower(table, body, user_prompt=user_prompt, check_dimensions=True)
    if not outcome.ok or outcome.sci_ir is None:
        rust_diags = []
        for d in outcome.diagnostics:
            # SciIR component paths (`dynamics_or_residuals.x`) are mapped back to patchable blueprint ids.
            field_path = str(d.get("field", "root"))
            part, _, name = field_path.partition(".")
            name = name.split(".")[0].split("[")[0]
            group = analysis.groups.get(name)
            if part != "symbols" and group is not None:
                where = ("equations", group.equations[0].id)
            elif any(s.name == name for s in blueprint.symbols):
                where = ("symbols", name)
            else:
                where = ("equations", field_path)
            rust_diags.append(DiagnosticItem(
                error_code="E_DIMENSIONAL_MISMATCH"
                if "DIMENSION" in str(d.get("code", "")).upper()
                else "E_CONTRACT_VIOLATION",
                offending_collection=where[0],  # type: ignore[arg-type]
                offending_id=where[1],
                math_explanation=f"{d.get('code', 'SCOPE_CHECK')} at {field_path}: {d.get('message', '')}",
                valid_options=[],
            ))
        return ResearchLoweringResult(
            ok=False,
            diagnostics=tuple(rust_diags),
            blueprint_jcs=bp_jcs,
            blueprint_digest=bp_digest,
        )

    ir_to_seal = outcome.sci_ir
    if queries or level_set_spec is not None:
        ir_to_seal = ir_to_seal.model_copy(update={"queries": queries, "level_set": level_set_spec})
    sealed = seal_sciir_ihcg(ir_to_seal)
    analyses_out = tuple(a.model_dump(mode="json") for a in blueprint.analyses)
    return ResearchLoweringResult(
        ok=True, diagnostics=(), sealed=sealed, blueprint_jcs=bp_jcs, blueprint_digest=bp_digest,
        horizon_override=horizon_override, min_steps=min_steps, analyses=analyses_out,
        unit_conversions=tuple(unit_conversions), state_families=state_families,
    )
