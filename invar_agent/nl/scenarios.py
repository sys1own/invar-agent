"""Exact expansion of a parameter that the user gave several values into independent copies of what depends on it.

"Tabulate the level for c = 0.1, 0.2 and 0.3" asks for the same model at three values. One run evaluates one model, so
the model is copied once per value: every symbol, equation, functional and request that depends on the parameter gets a
suffixed copy with the parameter fixed at that value; everything independent of it stays single. The copies do not interact,
so each reads exactly what a separate run at that value would. A request that cannot be copied exactly (a claim about the
copies, a spatial field, a search over the parameter) is left as written for the existing diagnostics.
"""
from __future__ import annotations

import re
from fractions import Fraction

from invar_agent.nl.contracts import IntentBlueprint, IntentEquation, IntentSymbol

MAX_SCENARIOS = 8
_IDENT = re.compile(r"[A-Za-z_]\w*")


def _label(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z]", "_", text.strip().replace(".", "p").replace("-", "m"))


def _names(text: str) -> set[str]:
    return set(_IDENT.findall(text))


def _rename(text: str, mapping: dict[str, str]) -> str:
    return _IDENT.sub(lambda m: mapping.get(m.group(0), m.group(0)), text)


def _lhs_target(eq: IntentEquation) -> str:
    if eq.solve_for.strip():
        return eq.solve_for.strip()
    derivative = re.fullmatch(r"\s*d\(\s*(\w+)\s*\)\s*/\s*d\w+\s*", eq.lhs)
    return derivative.group(1) if derivative else eq.lhs.strip()


_NUMBER = re.compile(r"(?<![\w.])[+\-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+\-]?\d+)?")


def _written_in(prompt: str, values: list[str]) -> bool:
    """Whether the request itself lists every one of these values (a range the model invented is not a sweep)."""
    written = set()
    for token in _NUMBER.findall(prompt):
        try:
            written.add(Fraction(token))
        except (ValueError, ZeroDivisionError):
            continue
    try:
        return all(Fraction(v) in written or Fraction(v) * 100 in written for v in values)
    except (ValueError, ZeroDivisionError):
        return False


def expand_multivalued_parameters(bp: IntentBlueprint, prompt: str | None = None) -> tuple[IntentBlueprint, tuple[str, ...]]:
    """Return the blueprint with each multi-valued parameter expanded (a no-op when nothing qualifies)."""
    notes: list[str] = []
    for param in [s for s in bp.symbols if s.role == "parameter" and len(s.discrete_values) >= 2]:
        if prompt is not None and not _written_in(prompt, [v.strip() for v in param.discrete_values]):
            continue
        expanded = _expand_one(bp, param)
        if expanded is not None:
            bp = expanded
            notes.append(f"scenario_expansion:{param.name}={','.join(param.discrete_values)}")
    return bp, tuple(notes)


def _expand_one(bp: IntentBlueprint, param: IntentSymbol) -> IntentBlueprint | None:
    values = [v.strip() for v in param.discrete_values]
    if len(values) > MAX_SCENARIOS or len(set(values)) != len(values) or bp.families or bp.conservation_pools:
        return None
    try:
        [Fraction(v) for v in values]
    except (ValueError, ZeroDivisionError):
        return None
    if any(a.parameter == param.name or param.name in a.states or a.output == param.name for a in bp.analyses):
        return None  # a search or sensitivity over the parameter reads it as a variable, not as several cases
    # Everything that depends on the parameter, to a fixed point.
    dependent = {param.name}
    changed = True
    while changed:
        changed = False
        for eq in bp.equations:
            if _names(f"{eq.rhs} {eq.regime_condition}") & dependent and _lhs_target(eq) not in dependent:
                dependent.add(_lhs_target(eq))
                changed = True
        for s in bp.symbols:
            if s.name not in dependent and _names(s.value_expr) & dependent:
                dependent.add(s.name)
                changed = True
    if bp.independent_var in dependent:
        return None
    functionals = {f.id for f in bp.functionals if _names(f.target) & dependent}
    dependent |= functionals
    def lists_the_cases(item) -> bool:  # `c in {0.1, 0.2}` written as configuration says what the cases are
        return item.role == "SIMULATION_CONFIG" and bool(re.fullmatch(rf"\s*{re.escape(param.name)}\s+in\s*\{{[^{{}}]*\}}\s*", item.predicate_expr))

    for item in bp.intent_items:
        if (_names(item.predicate_expr) & dependent and not lists_the_cases(item)
                and item.role not in ("REQUESTED_QUANTITY", "OPERATING_DOMAIN", "DEFINITIONAL_IDENTITY")):
            return None  # a claim or configuration about the copies is not one claim any more
    if not any(item.role == "REQUESTED_QUANTITY" and _names(item.predicate_expr) & dependent for item in bp.intent_items):
        return None  # nothing asked depends on it: the values are only a stated range

    def suffix(value: str) -> dict[str, str]:
        tag = f"{param.name}{_label(value)}"
        return {name: f"{name}_{tag}" for name in dependent}

    dependent_equations = {e.id for e in bp.equations if _lhs_target(e) in dependent or _names(f"{e.rhs} {e.regime_condition}") & dependent}
    symbols = [s for s in bp.symbols if s.name not in dependent]
    equations = [e for e in bp.equations if e.id not in dependent_equations]
    out_functionals = [f for f in bp.functionals if f.id not in dependent]
    items = [i for i in bp.intent_items if not _names(i.predicate_expr) & dependent]
    ledger = [a for a in bp.assumptions_ledger if a.symbol_or_eq_ref not in dependent | dependent_equations]
    for value in values:
        names = suffix(value)
        tag = f"{param.name}{_label(value)}"
        for s in bp.symbols:
            if s.name not in dependent:
                continue
            if s.name == param.name:
                symbols.append(s.model_copy(update={"name": names[s.name], "role": "constant", "value_expr": value,
                                                    "domain_low": "", "domain_high": "", "discrete_values": []}))
            else:
                symbols.append(s.model_copy(update={"name": names[s.name], "value_expr": _rename(s.value_expr, names)}))
        for e in bp.equations:
            if e.id in dependent_equations:
                equations.append(e.model_copy(update={"id": f"{e.id}_{tag}", "lhs": _rename(e.lhs, names), "rhs": _rename(e.rhs, names),
                                                       "solve_for": _rename(e.solve_for, names),
                                                       "regime_condition": _rename(e.regime_condition, names)}))
        for f in bp.functionals:
            if f.id in dependent:
                out_functionals.append(f.model_copy(update={"id": names[f.id], "target": _rename(f.target, names)}))
        for item in bp.intent_items:
            if not _names(item.predicate_expr) & dependent:
                continue
            if item.role == "OPERATING_DOMAIN" or lists_the_cases(item):  # `c in {0.1, 0.2}` becomes the case it describes
                items.append(item.model_copy(update={"id": f"{item.id}_{tag}", "predicate_expr": f"{names[param.name]} == {value}"})
                             if param.name in _names(item.predicate_expr) else item.model_copy(update={"id": f"{item.id}_{tag}", "predicate_expr": _rename(item.predicate_expr, names)}))
            else:
                items.append(item.model_copy(update={"id": f"{item.id}_{tag}", "predicate_expr": _rename(item.predicate_expr, names)}))
        for a in bp.assumptions_ledger:
            ref = a.symbol_or_eq_ref
            if ref in dependent or ref in dependent_equations:
                ledger.append(a.model_copy(update={"id": f"{a.id}_{tag}",
                                                   "symbol_or_eq_ref": names.get(ref, f"{ref}_{tag}")}))
    return bp.model_copy(update={"symbols": symbols, "equations": equations, "functionals": out_functionals,
                                 "intent_items": items, "assumptions_ledger": ledger})

