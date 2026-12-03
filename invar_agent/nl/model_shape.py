"""Deterministic shape repairs on a schema-valid blueprint (never touches claims or user numbers).

- a left-hand side that is an expression becomes a conservation pool, a verified constant relation or
  an implicit residual `0 = lhs - rhs`;
- a bare kinematic partner state (`d(a)/dt = b`) without a user-given unit gets `unit(a)/unit(t)`;
- an independent variable that was named but never declared is declared;
- in Builder mode an undeclared target of a resolvable equation becomes a derived output, and an
  unreferenced equation written in an unsupported construct is dropped;
- a steady-state question that restates the rate laws as residuals under renamed unknowns is
  posed once, as the residuals of the rate laws in the states themselves.
"""
from __future__ import annotations

from fractions import Fraction
import itertools
import re

from invar_agent.ir.unit_algebra import UnitAlgebraError, _infer_expr, build_symbol_unit_map
from invar_agent.ir.units import UnitParse
from invar_agent.nl.contracts import (
    IntentAnalysis,
    IntentAssumption,
    IntentBlueprint,
    IntentEquation,
    IntentPool,
    IntentSymbol,
)
from invar_agent.nl.expressions import ast_to_sympy, parse_and_validate_expr

_IDENT = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_PLAIN_LHS = re.compile(r"\s*(?:0(?:\.0)?|[A-Za-z][A-Za-z0-9_]*(?:\s*\[[^\]]*\])?)\s*")
_ODE = re.compile(r"\s*d\(\s*([A-Za-z][A-Za-z0-9_]*)\s*\)\s*/\s*d[A-Za-z][A-Za-z0-9_]*\s*")


def _sympy(text: str, bp: IntentBlueprint):
    names = frozenset(s.name for s in bp.symbols)
    value, diags = parse_and_validate_expr(text, declared_symbols=names, independent_var=bp.independent_var)
    return None if value is None or diags else ast_to_sympy(value.ast)


def _conservation_pool(bp: IntentBlueprint, eq: IntentEquation, states: set[str]) -> IntentPool | None:
    """`a + 2*b = total` over ODE states with rational coefficients and a constant total."""
    constants = {s.name for s in bp.symbols if s.role in ("constant", "parameter") and s.value_expr.strip()}
    total = eq.rhs.strip()
    try:
        Fraction(total)
    except (ValueError, ZeroDivisionError):
        if total not in constants:
            return None
    lhs = _sympy(eq.lhs, bp)
    if lhs is None:
        return None
    terms = lhs.as_coefficients_dict()
    if len(terms) < 2 or any(str(t) not in states or not c.is_rational for t, c in terms.items()):
        return None
    ordered = sorted(terms.items(), key=lambda item: str(item[0]))
    return IntentPool(id=eq.id, members=[str(t) for t, _ in ordered],
                      coefficients=[str(c) for _, c in ordered], total_expr=total)


def _constant_relation_holds(bp: IntentBlueprint, residual) -> bool | None:
    """True/False when every symbol of the relation has a rational value, else None."""
    import sympy as sp

    values: dict[str, Fraction] = {}
    for symbol in bp.symbols:
        if symbol.role in ("constant", "parameter") and symbol.value_expr.strip():
            try:
                values[symbol.name] = Fraction(symbol.value_expr.strip())
            except (ValueError, ZeroDivisionError):
                continue
    free = residual.free_symbols
    if not all(str(s) in values for s in free):
        return None
    exact = residual.subs({s: sp.Rational(values[str(s)].numerator, values[str(s)].denominator) for s in free})
    return bool(sp.simplify(exact) == 0)


def rewrite_expression_lhs(bp: IntentBlueprint) -> tuple[IntentBlueprint, list[str]]:
    odd = [e for e in bp.equations
           if e.form in ("algebraic_explicit", "implicit_residual") and not _PLAIN_LHS.fullmatch(e.lhs)]
    if not odd:
        return bp, []
    states = {m.group(1) for e in bp.equations if e.form == "ode" and (m := _ODE.fullmatch(e.lhs))}
    defined = states | {e.lhs.strip() for e in bp.equations if e not in odd} | {e.solve_for for e in bp.equations}
    unknown_roles = ("state", "auxiliary", "output_metric")
    equations: list[IntentEquation] = []
    pools = list(bp.conservation_pools)
    notes: list[str] = []
    for eq in bp.equations:
        if eq not in odd:
            equations.append(eq)
            continue
        pool = None if eq.regime_condition.strip() else _conservation_pool(bp, eq, states)
        if pool is not None:
            pools.append(pool)
            notes.append(f"equation {eq.id}: left-hand side expression recorded as a conservation pool")
            continue
        text = f"({eq.lhs.strip()}) - ({eq.rhs.strip()})"
        residual = _sympy(text, bp)
        if residual is None:
            equations.append(eq)  # leave it for the parser to diagnose
            continue
        names = {str(s) for s in residual.free_symbols}
        solve_for = eq.solve_for.strip()
        if not solve_for:
            open_names = [s.name for s in bp.symbols
                          if s.name in names and s.role in unknown_roles and s.name not in defined]
            open_names.sort(key=lambda n: (bool(next(s for s in bp.symbols if s.name == n).value_expr.strip()), n))
            solve_for = open_names[0] if open_names else ""
        if not solve_for:
            holds = _constant_relation_holds(bp, residual)
            if holds:
                notes.append(f"equation {eq.id}: constant relation verified exactly")
                continue
            equations.append(eq)  # nothing to solve for and not provably true: keep it visible
            continue
        defined.add(solve_for)
        equations.append(eq.model_copy(update={"form": "implicit_residual", "lhs": "0", "rhs": text,
                                               "solve_for": solve_for}))
        notes.append(f"equation {eq.id}: solved as the residual 0 = {text} for {solve_for}")
    return bp.model_copy(update={"equations": equations, "conservation_pools": pools}), notes


def infer_kinematic_units(bp: IntentBlueprint) -> tuple[IntentBlueprint, list[str]]:
    symbols = {s.name: s for s in bp.symbols}
    time = symbols.get(bp.independent_var.strip())
    if time is None or (time.unit or "1") == "1":
        return bp, []
    notes: list[str] = []
    changed = True
    while changed:
        changed = False
        for eq in bp.equations:
            match = _ODE.fullmatch(eq.lhs) if eq.form == "ode" else None
            partner = symbols.get(eq.rhs.strip()) if match and _IDENT.fullmatch(eq.rhs.strip()) else None
            target = symbols.get(match.group(1)) if match else None
            if (target is None or partner is None or partner.role != "state"
                    or partner.provenance == "user_explicit" or (partner.unit or "1") != "1"):
                continue
            unit = f"({target.unit or '1'})/({time.unit})"
            symbols[partner.name] = partner.model_copy(update={"unit": unit})
            notes.append(f"unit of {partner.name} inferred as {unit} from d({target.name})/d{time.name}")
            changed = True
    if not notes:
        return bp, []
    return bp.model_copy(update={"symbols": [symbols[s.name] for s in bp.symbols]}), notes


def undeclared_independent_variable(bp: IntentBlueprint) -> str:
    name = bp.independent_var.strip()
    return name if _IDENT.fullmatch(name) and all(s.name != name for s in bp.symbols) else ""


def declare_independent_variable(bp: IntentBlueprint, unit: str) -> IntentBlueprint:
    name = bp.independent_var.strip()
    symbol = IntentSymbol(
        name=name, role="independent", unit=unit, value_expr="", domain_low="", domain_high="",
        positivity="unspecified", discrete_values=[], provenance="assumed_default",
        description="independent variable",
    )
    note = IntentAssumption(
        id=f"asm_independent_{name}", symbol_or_eq_ref=name,
        assumption_text=f"independent variable {name} measured in unit {unit!r}",
        justification="named as independent variable but never declared",
    )
    return bp.model_copy(update={"symbols": [symbol, *bp.symbols],
                                 "assumptions_ledger": [*bp.assumptions_ledger, note]})


_TARGET = re.compile(r"\s*(?:d\(\s*([A-Za-z][A-Za-z0-9_]*)\s*\)\s*/.*|([A-Za-z][A-Za-z0-9_]*)(?:\s*\[.*)?)\s*")
_PREFIX = re.compile(r"\s*(exists|forall)\b([^:<>=]*):\s*", re.IGNORECASE)


def promote_swept_quantities(bp: IntentBlueprint) -> tuple[IntentBlueprint, list[str]]:
    """A bounded quantity that nothing defines is swept over its box; a restated quantifier prefix is dropped."""
    defined = {e.solve_for.strip() for e in bp.equations} | {f.state_name for f in bp.families}
    for e in bp.equations:
        if m := _TARGET.fullmatch(e.lhs):
            defined.add(m.group(1) or m.group(2))
    notes: list[str] = []
    symbols = []
    for s in bp.symbols:
        if (s.role in ("state", "auxiliary") and s.name not in defined and not s.value_expr.strip()
                and s.domain_low.strip() and s.domain_high.strip()):
            s = s.model_copy(update={"role": "parameter"})
            notes.append(f"{s.name} has a range and no defining equation: swept as a parameter")
        symbols.append(s)
    swept = {s.name for s in symbols if s.role == "parameter"}
    items = []
    for item in bp.intent_items:
        m = _PREFIX.match(item.predicate_expr)
        if m and item.quantifier == f"{m.group(1).lower()}_domain" and set(_IDENT.findall(m.group(2))) - {"in", "and"} <= swept:
            item = item.model_copy(update={"predicate_expr": item.predicate_expr[m.end():]})
            notes.append(f"claim {item.id}: quantifier prefix restates {item.quantifier}")
        items.append(item)
    return bp.model_copy(update={"symbols": symbols, "intent_items": items}), notes


_AGGREGATE_OVER = re.compile(r"\bover\s+[A-Za-z]")


def _unsupported(eq: IntentEquation) -> bool:
    return (eq.form == "monte_carlo_estimand" and not eq.rhs.strip()) or bool(_AGGREGATE_OVER.search(eq.rhs))


def _references(bp: IntentBlueprint, skip: IntentEquation) -> set[str]:
    """Every identifier that some other part of the blueprint relies on."""
    ov = bp.builder_overlay
    texts = [*ov.input_ports, *ov.output_ports, *ov.sweep_parameters, *ov.calibration_targets]
    texts += [db.symbol for db in ov.dataset_bindings]
    for leaf in ov.leaf_extensions:
        texts += [*leaf.input_symbols, *leaf.output_names, *leaf.postconditions]
    for e in bp.equations:
        if e.id != skip.id:
            texts += [e.lhs, e.rhs, e.regime_condition, e.solve_for]
    texts += [i.predicate_expr for i in bp.intent_items]
    texts += [f.target for f in bp.functionals]
    for a in bp.analyses:
        texts += [*a.states, a.parameter, a.output]
    return set(_IDENT.findall(" ".join(texts)))


def _drop_unsupported_checks(bp: IntentBlueprint) -> tuple[IntentBlueprint, list[str]]:
    notes: list[str] = []
    for eq in [e for e in bp.equations if _unsupported(e)]:
        target = eq.lhs.strip()
        used = _references(bp, eq)
        if target in used or eq.id in used:
            continue  # something depends on it: the compiler must report it
        gone = {eq.id}
        symbols = []
        for s in bp.symbols:
            if s.name == target and s.role in ("auxiliary", "output_metric") and not s.value_expr.strip():
                gone.add(s.name)
            else:
                symbols.append(s)
        notes.append(f"equation {eq.id}: unreferenced check {target} = {eq.rhs!r} uses an unsupported construct "
                     "and was not built")
        bp = bp.model_copy(update={
            "symbols": symbols, "equations": [e for e in bp.equations if e.id != eq.id],
            "assumptions_ledger": [a for a in bp.assumptions_ledger if a.symbol_or_eq_ref not in gone],
        })
    return bp, notes


def complete_builder_targets(bp: IntentBlueprint) -> tuple[IntentBlueprint, list[str]]:
    if not bp.builder_overlay.enabled:
        return bp, []
    bp, notes = _drop_unsupported_checks(bp)
    changed = True
    while changed:
        changed = False
        declared = {s.name: s for s in bp.symbols}
        for eq in bp.equations:
            target = eq.lhs.strip()
            if eq.form != "algebraic_explicit" or target in declared or not _IDENT.fullmatch(target):
                continue
            value, diags = parse_and_validate_expr(
                eq.rhs, declared_symbols=frozenset(declared), independent_var=bp.independent_var)
            if value is None or diags:
                continue
            try:
                units = build_symbol_unit_map({n: s.unit or "1" for n, s in declared.items()}, si_mode=True)
                _, inferred = _infer_expr(value.ast, units, [])
            except UnitAlgebraError:
                continue  # the unit diagnostics name the real problem
            unit = UnitParse(dim=inferred.dim, scale=Fraction(1)).canonical_si_unit()
            symbol = IntentSymbol(
                name=target, role="output_metric", unit=unit, value_expr="", domain_low="", domain_high="",
                positivity="unspecified", discrete_values=[], provenance="derived",
                description=f"defined by equation {eq.id}",
            )
            bp = bp.model_copy(update={"symbols": [*bp.symbols, symbol]})
            notes.append(f"equation {eq.id}: undeclared target {target} declared as a derived output in {unit}")
            changed = True
            break
    return bp, notes


_EQUILIBRIUM_KINDS = ("equilibrium", "jacobian", "eigenvalues", "stability", "sensitivity")


def _renaming(bp: IntentBlueprint, rates: dict[str, IntentEquation], residuals: list[IntentEquation]) -> dict[str, str]:
    """unknown -> state under which every residual is exactly (plus or minus) that state's rate law."""
    unknowns = [e.solve_for.strip() for e in residuals]
    if len(rates) != len(residuals) or not 0 < len(rates) <= 6 or len(set(unknowns)) != len(unknowns):
        return {}
    laws = {state: _sympy(e.rhs, bp) for state, e in rates.items()}
    restated = [_sympy(e.rhs, bp) for e in residuals]
    if any(v is None for v in [*laws.values(), *restated]) or set(unknowns) & set(rates):
        return {}
    if any({str(x) for x in r.free_symbols} & set(rates) for r in restated):
        return {}
    import sympy as sp

    for order in itertools.permutations(rates):
        names = {sp.Symbol(u): sp.Symbol(state) for u, state in zip(unknowns, order)}
        pairs = [(r.subs(names, simultaneous=True), laws[state]) for r, state in zip(restated, order)]
        if all(sp.expand(r - law) == 0 or sp.expand(r + law) == 0 for r, law in pairs):
            return dict(zip(unknowns, order))
    return {}


def fold_steady_state(bp: IntentBlueprint) -> tuple[IntentBlueprint, list[str]]:
    """Only without a horizon, trajectory functional or hypothesis claim: nothing then depends on time."""
    if bp.horizon_high.strip() or bp.functionals or any(i.role == "HYPOTHESIS_CLAIM" for i in bp.intent_items):
        return bp, []
    rates = {m.group(1): e for e in bp.equations if e.form == "ode" and (m := _ODE.fullmatch(e.lhs))}
    residuals = [e for e in bp.equations if e.form == "implicit_residual" and not e.regime_condition.strip()]
    if any(e.regime_condition.strip() for e in rates.values()):
        return bp, []
    names = _renaming(bp, rates, residuals)
    if not names:
        return bp, []

    def rename(text: str) -> str:
        return _IDENT.sub(lambda m: names.get(m.group(0), m.group(0)), text)

    dropped = {e.id for e in residuals}
    equations = []
    for e in bp.equations:
        if e.id in dropped:
            continue
        if e.form == "ode" and (m := _ODE.fullmatch(e.lhs)):
            e = e.model_copy(update={"form": "implicit_residual", "lhs": "0", "solve_for": m.group(1)})
        equations.append(e.model_copy(update={"rhs": rename(e.rhs), "regime_condition": rename(e.regime_condition)}))
    analyses = [a.model_copy(update={"states": [rename(n) for n in a.states]}) for a in bp.analyses]
    if not any(a.kind in _EQUILIBRIUM_KINDS for a in analyses):
        analyses.append(IntentAnalysis(id="an_equilibrium", kind="equilibrium", states=list(rates), parameter="", output=""))
    update = {
        "equations": equations, "analyses": analyses,
        "symbols": [x.model_copy(update={"role": "output_metric"}) if x.name in rates else x
                    for x in bp.symbols if x.name not in names],
        "intent_items": [i.model_copy(update={"predicate_expr": rename(i.predicate_expr)}) for i in bp.intent_items],
        "assumptions_ledger": [a.model_copy(update={"symbol_or_eq_ref": "root"})
                               if set(_IDENT.findall(a.symbol_or_eq_ref)) & (dropped | set(names)) else a
                               for a in bp.assumptions_ledger],
    }
    restated = ", ".join(f"{u} is {state}" for u, state in names.items())
    return bp.model_copy(update=update), [f"steady-state residuals restate the rate laws ({restated}): solved once"]
