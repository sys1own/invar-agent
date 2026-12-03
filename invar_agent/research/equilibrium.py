"""Certified equilibria of the sealed model: multi-start Newton, Krawczyk proof, stability, sensitivities.

Every reported root carries an interval enclosure proven by the native Krawczyk operator. Multi-start
search does not prove that all roots were found, and the result says so. Nothing is clamped: a step
that leaves the box or produces a non-finite residual is shortened or the start is abandoned.
"""
from __future__ import annotations

import itertools
import json
from typing import Any, Mapping, Sequence

import numpy as np
import sympy as sp
from sympy.printing.str import StrPrinter

from invar_agent import _native

from . import meaningfulness as m

EQUILIBRIUM_ANALYSES = frozenset({"equilibrium", "jacobian", "eigenvalues", "stability", "sensitivity"})
_MAX_UNKNOWNS = 6
_STARTS = (0.1, 0.5, 0.9)


class EquilibriumError(ValueError):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code


class _ProductPowers(StrPrinter):
    """Integer powers as products: the native certificate has no power operator."""

    def _print_Pow(self, expr, rational=False):
        base, exponent = expr.as_base_exp()
        if exponent.is_Integer and 0 < abs(int(exponent)) <= 32:
            product = "(" + "*".join([f"({self._print(base)})"] * abs(int(exponent))) + ")"
            return product if exponent > 0 else f"(1/{product})"
        return super()._print_Pow(expr, rational)


def encode_residual(expression: Any) -> str:
    return m._json(m._csel(m._parse(_ProductPowers().doprint(expression))))


_BINARY = {"add": sp.Add, "mul": sp.Mul, "sub": lambda a, b: a - b, "div": lambda a, b: a / b, "pow": sp.Pow}
_UNARY = {"neg": lambda a: -a, "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos, "tanh": sp.tanh}


def _symbolic(node: Any) -> Any:
    """Sealed expression node to SymPy; only smooth operators can carry a certificate."""
    if node.kind == "const":
        return sp.Rational(repr(float(node.value)))
    if node.kind == "sym":
        return sp.Symbol(node.name)
    if node.kind == "unary" and node.op in _UNARY:
        return _UNARY[node.op](_symbolic(node.arg))
    if node.kind == "binary" and node.op in _BINARY:
        return _BINARY[node.op](_symbolic(node.lhs), _symbolic(node.rhs))
    raise EquilibriumError("EQUILIBRIUM_NOT_SMOOTH", f"operator {getattr(node, 'op', node.kind)!r} cannot be certified")


def _system(ir: Any) -> tuple[list[str], list[Any], dict[str, float]]:
    """Unknowns, residual expressions with algebraic closures substituted, and the fixed parameters."""
    symbols = {s.name: s for s in ir.symbols}
    fixed_point = ir.archetype.value == "FIXED_POINT"
    wanted = ("RESIDUAL", "MAP") if fixed_point else ("DERIVATIVE",)
    clocks = {s.name for s in ir.symbols if s.role.value == "INDEPENDENT_VAR"}
    equations = [e for e in ir.dynamics_or_residuals
                 if e.semantics is not None and e.semantics.value in wanted and e.target not in clocks]
    if not equations:
        raise EquilibriumError("EQUILIBRIUM_SYSTEM_UNBOUND", "the sealed model has no residual or rate equations")
    unknowns = [e.target for e in equations]
    if len(unknowns) > _MAX_UNKNOWNS:
        raise EquilibriumError("EQUILIBRIUM_SYSTEM_TOO_LARGE", f"{len(unknowns)} unknowns exceed {_MAX_UNKNOWNS}")
    lets = {b.name: _symbolic(b.expr) for b in ir.let_bindings}
    residuals = []
    for equation in equations:
        value = _symbolic(equation.expr)
        for _ in range(len(lets) + 1):
            value = value.subs({sp.Symbol(n): v for n, v in lets.items()}, simultaneous=True)
        if equation.semantics.value == "MAP":
            value = value - sp.Symbol(equation.target)
        residuals.append(value)
    params: dict[str, float] = {}
    for name in sorted({str(s) for r in residuals for s in r.free_symbols} - set(unknowns)):
        slot = symbols.get(name)
        if slot is None or name in clocks or slot.role.value not in ("CONSTANT", "CONTROL_PARAM"):
            raise EquilibriumError("EQUILIBRIUM_NOT_AUTONOMOUS", f"{name!r} is neither an unknown nor a constant")
        params[name] = float(slot.initial_or_default)
    return unknowns, residuals, params


def _box(ir: Any, unknowns: Sequence[str], params: Mapping[str, float]) -> tuple[dict[str, tuple[float, float]], list[str]]:
    symbols = {s.name: s for s in ir.symbols}
    scale = max([1.0, *map(abs, params.values()), *(abs(float(symbols[u].initial_or_default)) for u in unknowns)])
    box, assumed = {}, []
    for name in unknowns:
        slot = symbols[name]
        if slot.domain is not None and slot.domain.lo < slot.domain.hi:
            box[name] = (float(slot.domain.lo), float(slot.domain.hi))
        else:
            box[name] = (0.0 if slot.strictly_positive else -10.0 * scale, 10.0 * scale)
            assumed.append(f"search box [{box[name][0]}, {box[name][1]}] assumed for {name}")
    return box, assumed


def _newton(f, j, start: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray | None:
    z = start.copy()
    value = f(z)
    for _ in range(60):
        norm = np.max(np.abs(value))
        if not np.isfinite(norm):
            return None
        try:
            step = np.linalg.solve(j(z), value)
        except np.linalg.LinAlgError:
            return None
        if np.max(np.abs(step)) <= 1e-12 * max(1.0, np.max(np.abs(z))):
            return z - step if np.all((z - step >= lower) & (z - step <= upper)) else z
        for halving in range(30):
            trial = z - step / 2.0**halving
            if np.all((trial >= lower) & (trial <= upper)):
                trial_value = f(trial)
                if np.all(np.isfinite(trial_value)) and np.max(np.abs(trial_value)) < norm:
                    z, value = trial, trial_value
                    break
        else:
            return z if norm <= 1e-11 else None
    return None


def solve_equilibria(ir: Any, sensitivity_parameters: Sequence[str] = ()) -> dict[str, Any]:
    unknowns, residuals, params = _system(ir)
    box, assumed = _box(ir, unknowns, params)
    variables = [sp.Symbol(u) for u in unknowns]
    exact = {sp.Symbol(n): sp.Rational(repr(v)) for n, v in params.items()}
    bound = [r.subs(exact) for r in residuals]
    jacobian = sp.Matrix(bound).jacobian(variables)
    f_raw = sp.lambdify(variables, bound, "numpy")
    j_raw = sp.lambdify(variables, jacobian.tolist(), "numpy")

    def f(z):
        with np.errstate(all="ignore"):
            return np.array(f_raw(*z), dtype=float)

    def j(z):
        with np.errstate(all="ignore"):
            return np.array(j_raw(*z), dtype=float)

    lower = np.array([box[u][0] for u in unknowns])
    upper = np.array([box[u][1] for u in unknowns])
    roots: list[np.ndarray] = []
    for fractions in itertools.product(_STARTS, repeat=len(unknowns)):
        root = _newton(f, j, lower + np.array(fractions) * (upper - lower), lower, upper)
        if root is not None and all(np.max(np.abs(root - r)) > 1e-7 * max(1.0, np.max(np.abs(r))) for r in roots):
            roots.append(root)
    encoded = [encode_residual(r) for r in bound]
    equilibria, uncertified = [], 0
    for root in sorted(roots, key=lambda r: tuple(r)):
        radius = 1e-7 * max(1.0, float(np.max(np.abs(root))))
        try:
            proof = json.loads(_native.py_certify_krawczyk_fixed_point(encoded, [float(v) for v in root], radius))
        except ValueError:
            proof = {"certified": False}
        if not proof.get("certified"):
            uncertified += 1
            continue
        enclosure = dict(zip(proof["symbols"], proof["krawczyk_box"]))
        point = dict(zip(unknowns, map(float, root)))
        stability = json.loads(_native.py_certify_interval_stability(m._json(proof["interval_jacobian"])))
        matrix = j(root)
        record: dict[str, Any] = {
            "values": {u: {"value": point[u], "lo": min(enclosure[u]["lo"], point[u]),
                           "hi": max(enclosure[u]["hi"], point[u])} for u in unknowns},
            "eigenvalues": [{"re": float(e.real), "im": float(e.imag)}
                            for e in sorted(np.linalg.eigvals(matrix), key=lambda e: (e.real, e.imag))],
            "stability_certified": bool(stability.get("certified")),
            "sensitivities": {},
        }
        for name in sensitivity_parameters:
            if name not in params:
                raise EquilibriumError("SENSITIVITY_PARAMETER_UNBOUND", f"{name!r} is not a parameter of the equations")
            partial = [sp.diff(r, sp.Symbol(name)).subs(exact) for r in residuals]
            column = np.array([float(p.subs({v: point[str(v)] for v in variables})) for p in partial])
            record["sensitivities"][name] = dict(zip(unknowns, map(float, -np.linalg.solve(matrix, column))))
        equilibria.append(record)
    return {
        "unknowns": unknowns, "equilibria": equilibria, "uncertified_candidates": uncertified,
        "search": "multi-start Newton; further equilibria are not excluded", "assumptions": assumed,
    }


def analyze_equilibria(ir: Any, analyses: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Result for the requested analyses (or for any fixed-point model); failures are typed, never raised."""
    requested = [a for a in analyses if a.get("kind") in EQUILIBRIUM_ANALYSES]
    if not requested and ir.archetype.value != "FIXED_POINT":
        return {}
    parameters = [a["parameter"] for a in requested if a.get("kind") == "sensitivity" and a.get("parameter")]
    try:
        return solve_equilibria(ir, sorted(set(parameters)))
    except (ValueError, TypeError, KeyError, np.linalg.LinAlgError) as exc:
        return {"error": getattr(exc, "code", "EQUILIBRIUM_UNRESOLVED"), "detail": str(exc)[:300], "equilibria": []}


def render_equilibrium_section(result: Mapping[str, Any]) -> str:
    """Report section for runs whose certificate carries a claim verdict; it judges no claim itself."""
    lines = ["## Equilibrium Analysis", "", "_Computed from the sealed equations. It does not decide any hypothesis._", ""]
    if not result.get("equilibria"):
        reason = result.get("error", "NO_CERTIFIED_EQUILIBRIUM")
        return "\n".join([*lines, f"Not established: `{reason}` {result.get('detail', '')}".rstrip()])
    for index, record in enumerate(result["equilibria"]):
        lines += [f"### Equilibrium {index + 1}", "", "| Unknown | Value | Proven enclosure [lo, hi] |", "|---|---:|---|"]
        lines += [f"| `{n}` | {v['value']:.10g} | [{v['lo']:.10g}, {v['hi']:.10g}] |" for n, v in record["values"].items()]
        lines += ["", equilibrium_summary(result, index), ""]
    if result.get("uncertified_candidates"):
        lines.append(f"{result['uncertified_candidates']} further numerical candidate(s) could not be certified.")
    return "\n".join(lines).rstrip()


def equilibrium_summary(result: Mapping[str, Any], index: int) -> str:
    """One line of uncertified midpoint diagnostics for a certified root."""
    record = result["equilibria"][index]
    eigen = ", ".join(f"{e['re']:.6g}{e['im']:+.6g}i" for e in record["eigenvalues"])
    parts = [f"stability {'certified' if record['stability_certified'] else 'not certified'}",
             f"midpoint eigenvalues {eigen}"]
    for name, column in record["sensitivities"].items():
        parts.append(", ".join(f"d{u}/d{name} = {v:.6g}" for u, v in column.items()) + " (midpoint)")
    return "; ".join([*parts, result["search"], *result["assumptions"]])
