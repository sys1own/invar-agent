"""Units of coefficients the request wrote as bare numbers, found from the equations that use them.

A user who writes `dx/dt = 0.55 x (1 - x/9) - 2.5 x^2/(1.21 + x^2)` gave no units for 0.55, 9, 2.5 or 1.21: they are
whatever makes the equation dimensionally sound. A model asked to declare them guesses, and repairing one guess per
round rarely finds all of them. This solves for them instead.

Every declared unit of a symbol that is not itself unknown is one formal generator; an unknown coefficient's unit is a
product of generators, so a solution is exact in scale as well as in dimension and is checked afterwards by the
ordinary unit check.
"""
from __future__ import annotations

import ast
from fractions import Fraction
import re
from typing import Any

from invar_agent.ir.units import UnitError, parse_unit
from invar_agent.nl.contracts import IntentBlueprint

_NUMBER = re.compile(r"[+\-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+\-]?\d+)?")
_ODE_LHS = re.compile(r"d\(\s*([A-Za-z_]\w*)\s*\)\s*/\s*d\s*([A-Za-z_]\w*)")
_FOLLOWING = re.compile(r"\s*(per\b|[A-Za-z°µμΩ][A-Za-z°µμΩ0-9_]*(?:\^-?\d+)?(?:\s*/\s*[A-Za-z°µμΩ][A-Za-z°µμΩ0-9_]*(?:\^-?\d+)?)*)")
_DIMENSIONLESS_FUNCTIONS = {"exp", "log", "ln", "sin", "cos", "tan", "tanh", "sinh", "cosh", "atan", "asin", "acos"}
_Form = dict[str, Fraction]  # generator or unknown name -> exponent


class _Bail(Exception):
    pass


def _unit_stated(prompt: str, literal: str, names: set[str]) -> bool:
    """Whether the request writes this number with a unit (`0.8 per minute`, `60 kJ/mol`) anywhere."""
    for m in re.finditer(rf"(?<![\w.]){re.escape(literal)}(?![\w.])", prompt):
        follow = _FOLLOWING.match(prompt, m.end())
        if follow is None:
            continue
        token = follow.group(1)
        if token == "per":
            return True
        if token.split("^")[0].split("/")[0] in names:
            continue
        try:
            parse_unit(token)
            return True
        except (UnitError, ValueError):
            continue
    return False


def _add(a: _Form, b: _Form, sign: int = 1) -> _Form:
    out = dict(a)
    for key, value in b.items():
        out[key] = out.get(key, Fraction(0)) + sign * value
        if out[key] == 0:
            del out[key]
    return out


def _scale(a: _Form, k: Fraction) -> _Form:
    return {key: value * k for key, value in a.items() if value * k != 0}


class _Walker:
    def __init__(self, forms: dict[str, _Form]) -> None:
        self.forms = forms
        self.rows: list[_Form] = []  # each: a form that must equal zero

    def require_equal(self, a: _Form, b: _Form) -> None:
        self.rows.append(_add(a, b, -1))

    def form(self, node: ast.AST) -> _Form:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return {}
        if isinstance(node, ast.Name):
            if node.id == "pi":
                return {}
            if node.id not in self.forms:
                raise _Bail(node.id)
            return self.forms[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return self.form(node.operand)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, (ast.Add, ast.Sub)):
                left, right = self.form(node.left), self.form(node.right)
                zero = lambda n: isinstance(n, ast.Constant) and n.value == 0  # noqa: E731
                if not (zero(node.left) or zero(node.right)):
                    self.require_equal(left, right)
                return right if zero(node.left) else left
            if isinstance(node.op, ast.Mult):
                return _add(self.form(node.left), self.form(node.right))
            if isinstance(node.op, ast.Div):
                return _add(self.form(node.left), self.form(node.right), -1)
            if isinstance(node.op, ast.Pow):
                exponent = node.right
                if isinstance(exponent, ast.UnaryOp) and isinstance(exponent.op, ast.USub) and isinstance(exponent.operand, ast.Constant):
                    value = -Fraction(str(exponent.operand.value))
                elif isinstance(exponent, ast.Constant) and isinstance(exponent.value, (int, float)):
                    value = Fraction(str(exponent.value))
                else:
                    raise _Bail("power")
                return _scale(self.form(node.left), value)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id
            args = [self.form(a) for a in node.args]
            if fn in _DIMENSIONAL_PASSTHROUGH_ONE and len(args) == 1:
                return args[0]
            if fn == "sqrt" and len(args) == 1:
                return _scale(args[0], Fraction(1, 2))
            if fn in _DIMENSIONLESS_FUNCTIONS and len(args) == 1:
                self.require_equal(args[0], {})
                return {}
            if fn in ("min", "max") and len(args) == 2:
                self.require_equal(args[0], args[1])
                return args[0]
        raise _Bail(ast.dump(node)[:40])


_DIMENSIONAL_PASSTHROUGH_ONE = {"abs"}


def _unit_form(unit: str) -> _Form:
    """A unit as exponents of its written atoms (`m/s` -> m:1, s:-1); an unreadable label is one atom of its own."""
    text = unit.strip()
    if text in ("", "1"):
        return {}

    def walk(node: ast.AST) -> _Form:
        if isinstance(node, ast.Constant) and node.value == 1:
            return {}
        if isinstance(node, ast.Name):
            return {node.id: Fraction(1)}
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
            return _add(walk(node.left), walk(node.right), 1 if isinstance(node.op, ast.Mult) else -1)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant):
            return _scale(walk(node.left), Fraction(str(node.right.value)))
        raise _Bail(text)

    if re.search(r"\s+per\s+", text):  # `thousands per hectare per day`: the first part over each of the others
        first, *rest = re.split(r"\s+per\s+", text)
        out = _unit_form(first)
        for part in rest:
            out = _add(out, _unit_form(part), -1)
        return out
    try:
        return walk(ast.parse(text.replace("^", "**"), mode="eval").body)
    except (SyntaxError, _Bail):
        return {text: Fraction(1)}


def _solve(rows: list[_Form], unknowns: list[str], generators: list[str]) -> dict[str, _Form] | None:
    """Unique exponents of every generator for each unknown, or None when a row contradicts the solution."""
    equations = []  # sum(coef[u] * u) == const, over generators
    for row in rows:
        coef = {u: row[u] for u in unknowns if u in row}
        if coef:  # a row with nothing unknown in it is not this solver's to judge
            equations.append((coef, {g: -row[g] for g in generators if g in row}))
    solved: dict[str, _Form] = {}
    progress = True
    while progress:
        progress = False
        for coef, const in equations:
            live = [u for u in coef if u not in solved]
            if len(live) != 1:
                continue
            rest = dict(const)
            for u, c in coef.items():
                if u in solved:
                    rest = _add(rest, _scale(solved[u], c), -1)
            solved[live[0]] = _scale(rest, Fraction(1) / coef[live[0]])
            progress = True
    for coef, const in equations:
        if any(u not in solved for u in coef):
            return None
        total: _Form = {}
        for u, c in coef.items():
            total = _add(total, _scale(solved[u], c))
        if _add(total, const, -1):
            return None
    return solved


def _unit_text(form: _Form) -> str | None:
    if any(v.denominator != 1 for v in form.values()):
        return None
    numerator = [f"({g})" + (f"^{int(e)}" if e != 1 else "") for g, e in sorted(form.items()) if e > 0]
    denominator = [f"({g})" + (f"^{int(-e)}" if e != -1 else "") for g, e in sorted(form.items()) if e < 0]
    if not numerator and not denominator:
        return "1"
    return ("*".join(numerator) or "1") + "".join(f"/{d}" for d in denominator)


def infer_coefficient_units(blueprint: IntentBlueprint, prompt: str) -> tuple[IntentBlueprint, tuple[str, ...]] | None:
    """The blueprint with the units of its unit-less numeric coefficients solved from its equations, or None."""
    names = {s.name for s in blueprint.symbols}
    candidates = [
        s.name for s in blueprint.symbols
        if s.role in ("constant", "parameter") and _NUMBER.fullmatch(s.value_expr.strip() or "x")
        and prompt.count(s.value_expr.strip()) > 0 and not _unit_stated(prompt, s.value_expr.strip(), names)
    ]
    if not candidates:
        return None
    generators: list[str] = []
    forms: dict[str, _Form] = {}
    for s in blueprint.symbols:
        if s.name in candidates:
            forms[s.name] = {s.name: Fraction(1)}
        else:
            forms[s.name] = _unit_form(s.unit)
            generators.extend(g for g in forms[s.name] if g not in generators)
    walker = _Walker(forms)
    for e in blueprint.equations:
        if e.form not in ("ode", "algebraic_explicit") or e.regime_condition.strip():
            continue
        try:
            tree = ast.parse(e.rhs.replace("^", "**"), mode="eval")
            if e.form == "ode":
                m = _ODE_LHS.fullmatch(e.lhs.strip())
                if m is None:
                    continue
                target = _add(forms[m.group(1)], forms[m.group(2)], -1)
            else:
                lhs = e.lhs.strip()
                if lhs not in forms or lhs in candidates or not any(s.name == lhs and s.unit.strip() for s in blueprint.symbols):
                    continue
                target = forms[lhs]
            before = len(walker.rows)
            try:
                walker.require_equal(walker.form(tree.body), target)
            except _Bail:
                del walker.rows[before:]
        except (SyntaxError, KeyError):
            continue
    used = [c for c in candidates if any(c in row for row in walker.rows)]
    if not used:
        return None
    solved = _solve(walker.rows, used, generators)
    if solved is None or set(solved) != set(used):
        return None
    texts: dict[str, str] = {}
    for name, form in solved.items():
        text = _unit_text(form)
        if text is None:
            return None
        try:
            parse_unit(text)
        except (UnitError, ValueError):
            return None
        texts[name] = text
    symbols = [s.model_copy(update={"unit": texts[s.name]}) if s.name in texts and s.unit.strip() != texts[s.name] else s for s in blueprint.symbols]
    changed = tuple(f"inferred_unit:{s.name}={texts[s.name]}" for s, old in zip(symbols, blueprint.symbols) if s is not old)
    if not changed:
        return None
    return blueprint.model_copy(update={"symbols": symbols}), changed
