"""Deterministic shape repairs on a schema-valid blueprint (never touches claims or user numbers).

- a left-hand side that is an expression becomes a conservation pool, a verified constant relation or
  an implicit residual `0 = lhs - rhs`;
- a bare kinematic partner state (`d(a)/dt = b`) without a user-given unit gets `unit(a)/unit(t)`;
- an independent variable that was named but never declared is declared.
"""
from __future__ import annotations

from fractions import Fraction
import re

from invar_agent.nl.contracts import IntentAssumption, IntentBlueprint, IntentEquation, IntentPool, IntentSymbol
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
