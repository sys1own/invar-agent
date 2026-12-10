"""Rigorous enclosures of trajectory queries and claim margins, built from the sealed equations of an ODE run.

The system handed to the validated integrator (`_native/src/validated_flow.rs`) comes from the sealed
IHCG: the evolution equations with algebraic definitions substituted, the sealed initial state and
parameters, and the forcing schedule. Whatever cannot be handed over faithfully, or cannot be
enclosed, is declined with a typed reason; nothing is clamped or approximated on the engine's behalf.
"""
from __future__ import annotations

import ast
import copy
from dataclasses import dataclass, replace
from fractions import Fraction
import json
import math
from typing import Any, Callable, Mapping, Sequence

import blake3

from invar_agent import _native

from .level_set import cover_domain
from .meaningfulness import _DomainError, _csel, _iv, _parse, _truth, _variables

ENCLOSED = "ENCLOSED"
EVENT_ABSENT = "EVENT_PROVEN_ABSENT"
_NAMED_CONSTANTS = {"pi": math.pi, "e": math.e}
_LEVEL = "__period_level__"  # the mid level of a period, a ranged constant of the crossings request
# The tests of `eval_series_reducer`: the dip that arms a crossing, the spread of the periods and of the cycle amplitudes.
_ARMING, _JITTER, _DRIFT = 0.1, 0.01, 0.05
NOT_ESTABLISHED = "PERIOD_NOT_ESTABLISHED"
_BATCH = 8  # the engine takes at most eight integral queries per call
_BUDGET_MS = 10_000
_SEARCH_CALL_MS = 5_000
_MAX_INLINED_NODES = 4096
REDUCTION_OPS = {"TRAJECTORY_MAX": "max", "TRAJECTORY_MIN": "min", "TRAJECTORY_FINAL": "final"}
# Refusals that follow from the form of a model, so that no parameter box of it can be enclosed.
STRUCTURAL = {
    "ENCLOSURE_NOT_AN_ODE", "ENCLOSURE_MODEL_IS_SEMIDISCRETE", "ENCLOSURE_NONSMOOTH_SWITCH",
    "ENCLOSURE_UNSUPPORTED_OPERATOR", "ENCLOSURE_INPUT_UNSUPPORTED", "ENCLOSURE_DEFINITION_CYCLE",
    "ENCLOSURE_INITIAL_VALUE_UNBOUND", "ENCLOSURE_FORCING_UNALIGNED", "QUERY_ENSEMBLE_NOT_EXECUTABLE",
}
# Calls of an algebraic model whose interval extension rests on the native outward-rounded kernel.
_ALGEBRAIC_CALLS = {"abs", "min", "max", "sqrt", "exp", "log", "sin", "cos", "pow",
                    "logistic_sigmoid", "hill_eq", "michaelis_menten"}


class EnclosureDeclined(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True)
class FlowAnswer:
    """What the engine proved about one query; `lo`/`hi` are set only for `ENCLOSED`."""

    status: str
    detail: str = ""
    lo: float | None = None
    hi: float | None = None
    proven_negative_until: float | None = None  # an undecided event: the margin is negative before this
    order: int = 0
    steps: int = 0
    events: tuple[tuple[float, float, float], ...] = ()  # crossings: direction, earliest and latest instant

    def audit(self) -> dict[str, Any]:
        record = {"engine": "validated_flow", "status": self.status, "order": self.order, "steps": self.steps}
        return {**record, "detail": self.detail} if self.detail else record


class _Inline(ast.NodeTransformer):
    """Replace algebraically defined names by their definitions."""

    def __init__(self, definitions: Mapping[str, ast.AST], active: tuple[str, ...], budget: list[int]) -> None:
        self.definitions, self.active, self.budget = definitions, active, budget

    def visit_Call(self, node: ast.Call) -> ast.AST:
        node.args = [self.visit(a) for a in node.args]  # a function name is not a symbol
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        definition = self.definitions.get(node.id)
        if definition is None:
            return node
        if node.id in self.active:
            raise EnclosureDeclined("ENCLOSURE_DEFINITION_CYCLE", f"{node.id!r} is defined through itself")
        self.budget[0] -= sum(1 for _ in ast.walk(definition))
        if self.budget[0] < 0:
            raise EnclosureDeclined("ENCLOSURE_UNSUPPORTED_OPERATOR", "substituted definitions exceed the size budget")
        return _Inline(self.definitions, (*self.active, node.id), self.budget).visit(copy.deepcopy(definition))


def _native_expression(node: ast.AST, definitions: Mapping[str, ast.AST]) -> dict[str, Any]:
    inlined = _Inline(definitions, (), [_MAX_INLINED_NODES]).visit(copy.deepcopy(node))
    if any(isinstance(n, (ast.IfExp, ast.Compare, ast.BoolOp)) for n in ast.walk(inlined)):
        raise EnclosureDeclined("ENCLOSURE_NONSMOOTH_SWITCH", "a state-dependent switch has no enclosure")
    return _csel(inlined)


@dataclass(frozen=True)
class FlowSystem:
    request: Mapping[str, Any]
    definitions: Mapping[str, ast.AST]
    horizon: Fraction

    def _instant(self, raw: str) -> str:
        """A window edge; one that equals the horizon up to rounding is the horizon."""
        value = Fraction(raw.strip())
        near = abs(value - self.horizon) <= Fraction(1, 10**12) * max(1, abs(self.horizon))
        return str(self.horizon if near else value)

    def query(self, identity: str, query: Mapping[str, Any]) -> dict[str, Any]:
        if query.get("probes"):
            raise EnclosureDeclined("ENCLOSURE_MODEL_IS_SEMIDISCRETE", "a spatial probe reads a discretized field")
        if query.get("aggregator", "NONE") != "NONE":
            raise EnclosureDeclined("QUERY_ENSEMBLE_NOT_EXECUTABLE", "ensemble aggregators are not wired to execution")
        node = _parse(str(query["body"]).replace("^", "**"))
        if query["op"] == "first_time":
            if not (isinstance(node, ast.Compare) and len(node.ops) == 1
                    and isinstance(node.ops[0], (ast.Gt, ast.GtE, ast.Lt, ast.LtE))):
                raise EnclosureDeclined("ENCLOSURE_UNSUPPORTED_OPERATOR", "an event needs one ordering comparison")
            above, below = node.left, node.comparators[0]
            if isinstance(node.ops[0], (ast.Lt, ast.LtE)):
                above, below = below, above
            node = ast.BinOp(left=above, op=ast.Sub(), right=below)  # the margin that turns positive
        out = {"id": identity, "op": query["op"], "body": _native_expression(node, self.definitions)}
        for edge in ("t_start", "t_end"):
            if str(query.get(edge) or "").strip():
                out[edge] = self._instant(str(query[edge]))
        return out


def build_flow_system(graph: Any, sci: Mapping[str, Any], contract: Any, families: Mapping[str, Any]) -> FlowSystem:
    """The explicit first-order system of a sealed ODE graph, or a typed refusal."""
    if getattr(graph.archetype, "value", graph.archetype) != "ODE_PDE":
        raise EnclosureDeclined("ENCLOSURE_NOT_AN_ODE", "only deterministic ODE models are enclosed")
    if families:
        raise EnclosureDeclined("ENCLOSURE_MODEL_IS_SEMIDISCRETE", "the enclosure would cover the discretization only")
    slots = {s.symbol: s for s in graph.slots}
    initial = [float(v) for v in contract.initial_state]

    def sealed(name: str) -> str:
        index = slots[name].slot_idx
        if index >= len(initial) or not math.isfinite(initial[index]):
            raise EnclosureDeclined("ENCLOSURE_INITIAL_VALUE_UNBOUND", f"{name!r} has no sealed value")
        return repr(initial[index])  # the engine widens a non-integer decimal by one ulp each way

    evolution = {e.state_symbol: _parse(e.expression) for e in graph.equations.values() if e.kind == "ODE_RHS"}
    definitions = {name: _parse(e.expression) for name, e in graph.equations.items() if e.kind == "ALGEBRAIC"}
    states = sorted(evolution, key=lambda n: slots[n].slot_idx)
    if not states:
        raise EnclosureDeclined("ENCLOSURE_NOT_AN_ODE", "the model has no evolution equation")
    clocks = [s["name"] for s in sci.get("symbols", []) if s.get("role") == "INDEPENDENT_VAR"]
    clock = clocks[0] if len(clocks) == 1 else None
    t0 = Fraction(sealed(clock)) if clock in slots else Fraction(0)
    schedule = graph.forcing_schedule
    scheduled = set(schedule.symbols) if schedule is not None else set()
    if schedule is not None:
        if Fraction(schedule.segments[0].t_start) != t0:
            raise EnclosureDeclined("ENCLOSURE_FORCING_UNALIGNED", "the schedule does not start with the run")
        horizon = Fraction(schedule.segments[-1].t_end)
    else:  # the sealed span is a decimal; fifteen digits undo the rounding of `dt * steps`
        horizon = t0 + Fraction(f"{float(contract.dt) * int(contract.steps):.15g}")
    reserved = {*states, *definitions, *scheduled, clock}
    parameters = {name: sealed(name) for name, slot in slots.items() if slot.role == "CONTROL_PARAM" and name not in reserved}
    for symbol in sci.get("symbols", []):  # constants that only a query reads own no kernel slot
        if symbol["name"] not in slots and symbol["name"] not in reserved and symbol.get("role") in ("CONSTANT", "CONTROL_PARAM"):
            domain = symbol.get("domain") or {}
            if symbol.get("role") == "CONSTANT" or domain.get("lo") == domain.get("hi") is not None:
                parameters[symbol["name"]] = repr(float(symbol["initial_or_default"]))
    for name, value in _NAMED_CONSTANTS.items():
        if name not in slots and name not in reserved:
            parameters.setdefault(name, repr(value))
    request: dict[str, Any] = {
        "states": states, "rhs": [_native_expression(evolution[n], definitions) for n in states],
        "initial": [sealed(n) for n in states], "parameters": parameters, "t0": str(t0), "horizon": str(horizon),
        "time_budget_ms": _BUDGET_MS,
    }
    if clock is not None:
        request["time_symbol"] = clock
    if schedule is not None:
        request["forcing"] = [segment.model_dump(mode="json") for segment in schedule.segments]
    return FlowSystem(request, definitions, horizon)


def _call(system: FlowSystem, batch: Sequence[dict[str, Any]]) -> dict[str, FlowAnswer]:
    native = [q for q in batch if q["op"] != "period"]
    out = {q["id"]: _period(system, q) for q in batch if q["op"] == "period"}
    if not native:
        return out
    try:
        report = json.loads(_native.py_enclose_flow(json.dumps({**system.request, "queries": native})))
    except ValueError as exc:
        return {**out, **{q["id"]: FlowAnswer("ENCLOSURE_INPUT_UNSUPPORTED", str(exc)[:200]) for q in native}}
    for query in native:
        answer = report["queries"][query["id"]]
        lo, hi = answer.get("value") or (None, None)
        out[query["id"]] = FlowAnswer(answer["status"], answer.get("detail", ""), lo, hi, answer.get("lower"),
                                      report["order"], report["steps"], tuple(tuple(e) for e in answer.get("events") or ()))
    return out


def _period(system: FlowSystem, query: Mapping[str, Any]) -> FlowAnswer:
    """The period of `eval_series_reducer` as a functional of the window, proven on intervals: the mean spacing of
    the later upward crossings of the mid level. Every test the float reducer applies must hold on the enclosures,
    and a test that is merely undecided gives `PERIOD_NOT_ESTABLISHED`. Nothing is claimed beyond the window."""
    window = {k: query[k] for k in ("t_start", "t_end") if k in query}
    body, request = query["body"], system.request
    ends = _call(system, [{"id": "top", "op": "max", "body": body, **window}, {"id": "bottom", "op": "min", "body": body, **window}])
    top, bottom = ends["top"], ends["bottom"]
    if top.status != ENCLOSED or bottom.status != ENCLOSED:
        return top if top.status != ENCLOSED else bottom
    unsettled = lambda why: FlowAnswer(NOT_ESTABLISHED, why, order=top.order, steps=top.steps)
    amplitude = top.hi - bottom.lo
    if not top.lo - bottom.hi > 0:
        return unsettled("the window shows no oscillation")
    level = (math.nextafter(0.5 * (top.lo + bottom.lo), -math.inf), math.nextafter(0.5 * (top.hi + bottom.hi), math.inf))
    margin = {"kind": "binary", "op": "-", "left": body, "right": {"kind": "symbol", "name": _LEVEL}}
    leveled = FlowSystem({**request, "parameters": {**request["parameters"], _LEVEL: [repr(level[0]), repr(level[1])]}},
                         system.definitions, system.horizon)
    found = _call(leveled, [{"id": "c", "op": "crossings", "body": margin, **window}])["c"]
    if found.status != ENCLOSED:
        return unsettled(found.detail) if found.status == "ENCLOSURE_CROSSINGS_UNRESOLVED" else found
    ups = [(lo, hi) for direction, lo, hi in found.events if direction > 0]
    if len(ups) < 3:
        return unsettled(f"only {len(ups)} upward crossings of the mid level are proven")
    begin = float(Fraction(window.get("t_start", request["t0"])))
    windows = [("min", begin, ups[0][0])]  # the dip that arms the first crossing
    cycles = list(zip(ups, ups[1:]))
    for (a_lo, a_hi), (b_lo, b_hi) in cycles:  # inner windows lie inside the cycle, outer ones around it
        windows += [("min", a_hi, b_lo), ("max", a_hi, b_lo), ("min", a_lo, b_hi), ("max", a_lo, b_hi)]
    bounds = []
    for start in range(0, len(windows), 16):
        chunk = windows[start:start + 16]
        answers = _call(system, [{"id": str(start + i), "op": op, "body": body, "t_start": str(Fraction(a)), "t_end": str(Fraction(b))}
                                 for i, (op, a, b) in enumerate(chunk)])
        if any(answers[str(start + i)].status != ENCLOSED for i in range(len(chunk))):
            return next(a for a in answers.values() if a.status != ENCLOSED)
        bounds += [answers[str(start + i)] for i in range(len(chunk))]
    dips = [bounds[0]] + [bounds[1 + 4 * j] for j in range(len(cycles))]
    if any(dip.hi > level[0] - _ARMING * amplitude for dip in dips):
        return unsettled("a crossing is not preceded by a proven dip below the arming level")
    sizes = [(bounds[2 + 4 * j].lo - bounds[1 + 4 * j].hi, bounds[4 + 4 * j].hi - bounds[3 + 4 * j].lo) for j in range(len(cycles))]
    if (1.0 - _DRIFT) * max(hi for _, hi in sizes) > min(lo for lo, _ in sizes):
        return unsettled("the cycle amplitudes are not proven to settle")
    spacing = [(b[0] - a[1], b[1] - a[0]) for a, b in cycles]
    if max(hi for _, hi in spacing) - min(lo for lo, _ in spacing) > _JITTER * sum(lo for lo, _ in spacing) / len(spacing):
        return unsettled("the periods are not proven to agree")
    tail = max(2, (len(spacing) + 1) // 2)  # the settled cycles: the later half
    first, last = ups[-1 - tail], ups[-1]
    return FlowAnswer(ENCLOSED, lo=math.nextafter((last[0] - first[1]) / tail, -math.inf),
                      hi=math.nextafter((last[1] - first[0]) / tail, math.inf), order=found.order, steps=found.steps)


def query_for_output(sci: Mapping[str, Any], output: str) -> dict[str, Any]:
    for query in sci.get("queries") or []:
        if query["output"] == output:
            return dict(query)
    for obs in sci.get("observables") or []:
        if obs.get("target") == output and obs.get("reduction") in REDUCTION_OPS:
            return {"output": output, "op": REDUCTION_OPS[obs["reduction"]], "body": obs["expr"]["name"]}
    return {"output": output, "op": "final", "body": output}


def sealed_search(sci: Mapping[str, Any]) -> dict[str, Any]:
    """The meaning of a requested search, to be sealed with the graph: its condition, the query it
    reads, and the declarations that building the system needs."""
    spec = dict(sci["level_set"])
    keys = ("name", "role", "initial_or_default", "domain")
    return {
        "level_set": spec, "query": query_for_output(sci, spec["query_output"]),
        "symbols": [{k: s.get(k) for k in keys} for s in sci.get("symbols", [])
                    if s.get("role") in ("INDEPENDENT_VAR", "CONSTANT", "CONTROL_PARAM")],
    }


def threshold_truth(answer: FlowAnswer, comparator: str, threshold: float) -> str:
    """What an enclosure proves about `quantity <comparator> threshold` for every member of its box."""
    if answer.status in STRUCTURAL:
        return "REFUSED"
    if answer.lo is None:
        return "UNKNOWN"
    low, high = _widened(threshold)  # the stated threshold, not just its binary64 rounding
    lo, hi = answer.lo, answer.hi
    holds, fails = {">": (lo > high, hi <= low), ">=": (lo >= high, hi < low),
                    "<": (hi < low, lo >= high), "<=": (hi <= low, lo > high)}[comparator]
    return "TRUE" if holds else "FALSE" if fails else "UNKNOWN"


def _widened(value: float) -> tuple[float, float]:
    """Bounds of the decimal a binary64 value came from; integers are exact."""
    if value.is_integer():
        return value, value
    return math.nextafter(value, -math.inf), math.nextafter(value, math.inf)


@dataclass(frozen=True)
class ParameterProbe:
    """The searched quantity over a parameter box, and the values the other symbols are held at."""

    engine: str
    at: Callable[[float, float], FlowAnswer]
    held: Mapping[str, str]


def _flow_probe(graph: Any, sci: Mapping[str, Any], contract: Any, families: Mapping[str, Any], parameter: str,
                query: Mapping[str, Any]) -> ParameterProbe:
    system = build_flow_system(graph, sci, contract, families)
    states, given = system.request["states"], system.request["parameters"]
    if parameter not in states and parameter not in given:
        raise EnclosureDeclined("ENCLOSURE_INPUT_UNSUPPORTED", f"{parameter!r} is not a free input of the flow")
    native = system.query("0", query)
    end = Fraction(native.get("t_end") or system.request["horizon"])
    window_end = float(end) if Fraction(float(end)) <= end else math.nextafter(float(end), -math.inf)

    def at(a: float, b: float) -> FlowAnswer:
        value: Any = repr(a) if a == b else [repr(a), repr(b)]
        # A lower order is tighter over wide boxes; points get the full order.
        request = {**system.request, "order": 20 if a == b else 10, "time_budget_ms": _SEARCH_CALL_MS}
        if parameter in states:
            request["initial"] = [value if n == parameter else v for n, v in zip(states, request["initial"])]
        else:
            request["parameters"] = {**given, parameter: value}
        answer = _call(FlowSystem(request, system.definitions, system.horizon), [native])["0"]
        if native["op"] == "first_time":  # an event that has not happened yet is later than any proven prefix
            floor = window_end if answer.status == EVENT_ABSENT else answer.proven_negative_until
            if floor is not None:
                return replace(answer, lo=floor, hi=math.inf)
        return answer

    held = {n: v for n, v in {**dict(zip(states, system.request["initial"])), **given}.items()
            if n != parameter and n not in _NAMED_CONSTANTS}
    return ParameterProbe("validated_flow", at, held)


def _algebraic_probe(graph: Any, sci: Mapping[str, Any], contract: Any, parameter: str,
                     query: Mapping[str, Any]) -> ParameterProbe:
    """A model without a time axis needs no integrator: its definitions are evaluated over the box."""
    if query["op"] != "final" or query.get("probes") or query.get("aggregator", "NONE") != "NONE":
        raise EnclosureDeclined("ENCLOSURE_UNSUPPORTED_OPERATOR", "an algebraic model has values, not trajectories")
    definitions = {name: _parse(e.expression) for name, e in graph.equations.items()}
    body = _Inline(definitions, (), [_MAX_INLINED_NODES]).visit(_parse(str(query["body"]).replace("^", "**")))
    for node in ast.walk(body):
        if isinstance(node, (ast.IfExp, ast.Compare, ast.BoolOp)):
            raise EnclosureDeclined("ENCLOSURE_NONSMOOTH_SWITCH", "a switch has no certified interval extension")
        if isinstance(node, ast.Call) and node.func.id not in _ALGEBRAIC_CALLS:
            raise EnclosureDeclined("ENCLOSURE_UNSUPPORTED_OPERATOR", f"{node.func.id!r} is not certified")
    slots = {s.symbol: s for s in graph.slots}
    constants = {s["name"]: float(s["initial_or_default"]) for s in sci.get("symbols", [])
                 if s.get("role") != "INDEPENDENT_VAR" and s.get("initial_or_default") is not None}
    values = {**_NAMED_CONSTANTS, **constants,
              **{n: float(contract.initial_state[s.slot_idx]) for n, s in slots.items()
                 if s.slot_idx < len(contract.initial_state)}}
    names = _variables(body) - {parameter}
    if not names <= values.keys() or parameter in definitions:
        raise EnclosureDeclined("ENCLOSURE_INPUT_UNSUPPORTED", "the quantity reads an unbound or defined symbol")
    box = {n: _widened(values[n]) for n in names}

    def at(a: float, b: float) -> FlowAnswer:
        try:
            out = _iv(body, {**box, parameter: (_widened(a)[0], _widened(b)[1])})
        except (_DomainError, ArithmeticError, ValueError) as exc:
            return FlowAnswer("ENCLOSURE_DOMAIN_UNPROVEN", str(exc)[:200])
        if not (math.isfinite(out.lo) and math.isfinite(out.hi)):
            return FlowAnswer("ENCLOSURE_DOMAIN_UNPROVEN", "the value is unbounded on this box")
        return FlowAnswer(ENCLOSED, lo=out.lo, hi=out.hi)

    return ParameterProbe("interval_f64", at, {n: repr(values[n]) for n in sorted(names - _NAMED_CONSTANTS.keys())})


def parameter_probe(graph: Any, search: Mapping[str, Any], contract: Any, families: Mapping[str, Any]) -> ParameterProbe:
    """How to bound the quantity of a sealed search over parameter boxes, or a typed refusal."""
    graph.assert_sealed()
    parameter, query = search["level_set"]["parameter"], search["query"]
    equations = graph.equations.values()
    if getattr(graph.archetype, "value", graph.archetype) == "PARAM_SWEEP" and all(e.kind == "ALGEBRAIC" for e in equations):
        return _algebraic_probe(graph, search, contract, parameter, query)
    return _flow_probe(graph, search, contract, families, parameter, query)


def seal_claim_queries(queries: Any, equations: Mapping[str, Any], domain: dict[str, list[float]], clock: str,
                       t0: float, span: float) -> dict[str, dict[str, str]]:
    """The sealed meaning of the queries a claim reads, adding each output's range to `domain`. The range
    follows from the declared boxes alone, never from a computed trajectory, so it cannot imply the claim."""
    definitions = {n: _parse(e["expression"]) for n, e in equations.items() if e["kind"] == "ALGEBRAIC"}
    box = {n: tuple(b) for n, b in {**{n: (v, v) for n, v in _NAMED_CONSTANTS.items()}, **domain}.items()}
    if clock:
        box[clock] = (t0, t0 + span)
    out = {}
    for query in queries:
        if query.probes or query.aggregator != "NONE":
            raise ValueError("a spatial probe or an ensemble aggregate cannot be judged yet")
        if query.op == "first_time":
            lo, hi = t0, t0 + span
        elif query.op == "period":  # one cycle at most fits the window it is read in
            lo, hi = 0.0, float(Fraction(query.t_end or t0 + span) - Fraction(query.t_start or t0))
        else:
            body = _Inline(definitions, (), [_MAX_INLINED_NODES]).visit(_parse(query.body.replace("^", "**")))
            value = _iv(body, box)
            lo, hi = value.lo, value.hi
            if query.op == "peak_abs":
                lo, hi = 0.0, max(abs(lo), abs(hi))
            if query.op == "integral":
                width = float(Fraction(query.t_end or t0 + span) - Fraction(query.t_start or t0))
                lo, hi = (v * width if v == 0.0 else math.nextafter(v * width, side) for v, side in ((lo, -math.inf), (hi, math.inf)))
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ValueError(f"the range of {query.output!r} is unbounded on the declared domain")
        domain[query.output] = [lo, hi]
        out[query.output] = {"op": query.op, "body": query.body, "t_start": query.t_start, "t_end": query.t_end, "clock": clock}
    return out


def claim_probe(graph: Any, contract: Any, families: Mapping[str, Any] | None, margin: ast.AST,
                ) -> tuple[Callable[[Mapping[str, tuple[float, float]]], FlowAnswer], dict[str, tuple[float, float]]]:
    """Bounds of a claim margin over boxes of the model's constants, and the ranged constants it depends on."""
    graph.assert_sealed()
    if families is None:  # without the plan's declarations a discretized field cannot be told from an ODE
        raise EnclosureDeclined("ENCLOSURE_INPUT_UNSUPPORTED", "the run carries no model declarations")
    sealed = getattr(graph, "queries", None) or {}
    clocks = [{"name": q["clock"], "role": "INDEPENDENT_VAR"} for q in sealed.values() if q["clock"]]
    system = build_flow_system(graph, {"symbols": clocks[:1]}, contract, families)
    states, given, read = system.request["states"], system.request["parameters"], _variables(margin)
    queries = []
    for name in sorted(read - given.keys()):
        equation = graph.equations.get(name)
        if name in sealed:
            queries.append(system.query(name, sealed[name]))
            read = read | _variables(_Inline(system.definitions, (), [_MAX_INLINED_NODES]).visit(
                _parse(sealed[name]["body"].replace("^", "**"))))
        elif equation is not None and equation.kind in REDUCTION_OPS:
            queries.append(system.query(name, {"op": REDUCTION_OPS[equation.kind], "body": equation.state_symbol}))
        elif name in states:
            queries.append(system.query(name, {"op": "final", "body": name}))
        else:
            raise EnclosureDeclined("ENCLOSURE_INPUT_UNSUPPORTED", f"{name!r} has no enclosure")
    if not 0 < len(queries) <= _BATCH:
        raise EnclosureDeclined("ENCLOSURE_INPUT_UNSUPPORTED", "the claim reads no or too many trajectory values")
    for equation in graph.equations.values():
        if equation.kind == "ODE_RHS":
            read = read | _variables(_Inline(system.definitions, (), [_MAX_INLINED_NODES]).visit(_parse(equation.expression)))
    ranged = {n: tuple(graph.omega[n]) for n in sorted(read & given.keys() & graph.omega.keys())
              if graph.omega[n][0] < graph.omega[n][1]}

    def at(box: Mapping[str, tuple[float, float]]) -> FlowAnswer:
        if not box.keys() <= given.keys():
            return FlowAnswer("ENCLOSURE_INPUT_UNSUPPORTED", "an override is not a constant of the flow")
        values = {n: repr(float(a)) if a == b else [repr(float(a)), repr(float(b))] for n, (a, b) in box.items()}
        request = {**system.request, "parameters": {**given, **values}, "time_budget_ms": _SEARCH_CALL_MS,
                   "order": 20 if all(a == b for a, b in box.values()) else 10}
        answers = _call(FlowSystem(request, system.definitions, system.horizon), queries)
        bounds, absent = {}, None
        for query in queries:
            answer = answers[query["id"]]
            if answer.status == ENCLOSED:
                bounds[query["id"]] = (answer.lo, answer.hi)
                continue
            floor = answer.proven_negative_until  # an undecided or absent event is later than every proven prefix
            if answer.status == EVENT_ABSENT:
                floor = math.nextafter(float(Fraction(query.get("t_end") or system.request["horizon"])), math.inf)
            if floor is None:
                return answer
            absent, bounds[query["id"]] = answer, (floor, math.inf)
        for name in _variables(margin) & given.keys():
            a, b = box.get(name, (float(given[name]),) * 2)
            bounds[name] = (_widened(float(a))[0], _widened(float(b))[1])
        try:
            out = _iv(margin, bounds)
        except (_DomainError, ArithmeticError, ValueError) as exc:
            return FlowAnswer("ENCLOSURE_DOMAIN_UNPROVEN", str(exc)[:200])
        if absent and not out.hi < 0:  # an event that never happens refutes a deadline and proves nothing else
            return absent
        return FlowAnswer(ENCLOSED, lo=out.lo, hi=out.hi)

    return at, ranged


def evaluate_claim(graph: Any, contract: Any, families: Mapping[str, Any] | None, margin: ast.AST,
                   part: Mapping[str, tuple[float, float]] | None = None) -> dict[str, Any]:
    """What a cover of the declared constants (or of `part` of their ranges) proves about a claim:
    `PROVED_ON_DOMAIN`, `REFUTED` or `UNDECIDED` with the reason. A `witness` is the counterexample of a universal claim or the example of an
    existential one; the other answer of either needs the whole cover. The record is evidence, not a verdict."""
    quantifier = getattr(graph, "quantifier_mode", "FORALL")
    sign = -1 if quantifier == "EXISTS" else 1  # the margin sign a complete cover has to show
    covered, met = ("REFUTED", "PROVED_ON_DOMAIN") if sign < 0 else ("PROVED_ON_DOMAIN", "REFUTED")
    record: dict[str, Any] = {"quantifier": quantifier, "engine": "validated_flow", "status": "UNDECIDED"}
    try:
        at, ranged = claim_probe(graph, contract, families, margin)
        environment = [_parse(e) for e in graph.environmental_assumptions]
    except (ValueError, KeyError, SyntaxError, ZeroDivisionError) as exc:
        return {**record, "reason": getattr(exc, "code", "ENCLOSURE_INPUT_UNSUPPORTED")}
    span, stated = float(contract.dt) * int(contract.steps), getattr(graph, "claim_bounds", None) or {}
    covered_ranges = {n: (max(a, part[n][0]), min(b, part[n][1])) if n in (part or {}) else (a, b) for n, (a, b) in ranged.items()}
    for slot in graph.slots:  # a stated range that the cover would not vary, an initial level for one
        lo, hi = stated.get(slot.symbol, (0.0, 0.0))
        clock = slot.role == "CONTROL_PARAM" and lo < hi and lo == contract.initial_state[slot.slot_idx] and math.isclose(hi - lo, span)
        if lo < hi and slot.symbol not in ranged and not clock:
            return {**record, "reason": "ENCLOSURE_STATED_RANGE_NOT_COVERED", "detail": slot.symbol}

    pinned = {n: tuple(b) for n, b in getattr(graph, "omega", {}).items() if b[0] == b[1]}

    def bounded(box: Mapping[str, tuple[float, float]]) -> FlowAnswer:
        known = {**pinned, **box}
        admissible = [_truth(e, known) for e in environment if _variables(e) <= known.keys()]
        if False in admissible:
            return FlowAnswer(ENCLOSED, lo=sign * math.inf, hi=sign * math.inf)  # no admissible point to judge
        answer = at(box)
        if answer.lo is not None and (answer.hi < 0 if sign > 0 else answer.lo > 0) and not all(admissible):
            return FlowAnswer("ENVIRONMENT_UNDECIDED")  # a witness must lie where the claim is stated
        return answer

    cover = cover_domain(bounded, covered_ranges, sign, refused=STRUCTURAL)
    leaves = [leaf for leaf in cover.leaves if math.isfinite(leaf[1]) or math.isfinite(leaf[2])]
    if cover.status == "OPPOSITE":
        leaves = leaves[-1:]
        record |= {"status": met, "witness": cover.witness}
    elif cover.status == "COMPLETE" and leaves:
        record["status"] = covered
    else:
        record["reason"] = cover.reason or "NO_ADMISSIBLE_POINT"
    if leaves and cover.status != "UNDECIDED":
        ends = min(leaf[1] for leaf in leaves), max(leaf[2] for leaf in leaves)
        record["margin"] = [v if math.isfinite(v) else None for v in ends]  # unbounded where an event never happens
    return {**record, "domain": {n: list(b) for n, b in covered_ranges.items()}, "boxes": len(cover.leaves), "calls": cover.calls,
            "digest": blake3.blake3(json.dumps(cover.leaves).encode()).hexdigest()}


def widen_fidelity(audit: Any, value: float, answer: FlowAnswer) -> Any:
    """Grow the error budget until `value ± epsilon_total` holds the enclosure of the same quantity at the
    same constants. The budget never shrinks, and a value the enclosure excludes fails."""
    if not audit.passed or answer.status not in (ENCLOSED, EVENT_ABSENT):
        return audit
    reach = audit.epsilon_total + 1e-12 * max(1.0, abs(value))  # the executed value carries its own rounding
    if answer.status == EVENT_ABSENT or not math.isfinite(answer.lo) or answer.lo > value + reach or answer.hi < value - reach:
        return audit.model_copy(update={"passed": False, "failure_reason": "ENCLOSURE_EXECUTABLE_MISMATCH"})
    needed = math.nextafter(max(value - answer.lo, answer.hi - value), math.inf)
    if needed <= audit.epsilon_total:
        return audit
    disc = audit.epsilon_disc + (needed - audit.epsilon_total)
    while disc + audit.epsilon_stat + audit.epsilon_round < needed:
        disc = math.nextafter(disc, math.inf)
    return audit.model_copy(update={"epsilon_disc": disc, "epsilon_total": disc + audit.epsilon_stat + audit.epsilon_round})


def enclose_queries(graph: Any, sci: Mapping[str, Any], contract: Any, families: Mapping[str, Any],
                    queries: Sequence[Mapping[str, Any]]) -> list[FlowAnswer]:
    """One answer per query, in order. A refusal is an answer with the reason as its status."""
    graph.assert_sealed()  # a broken seal is not a reason to fall back to an estimate
    answers: dict[str, FlowAnswer] = {}
    accepted: list[dict[str, Any]] = []
    try:
        system = build_flow_system(graph, sci, contract, families)
    except (ValueError, KeyError, SyntaxError, ZeroDivisionError) as exc:
        refusal = FlowAnswer(getattr(exc, "code", "ENCLOSURE_INPUT_UNSUPPORTED"), str(exc)[:200])
        return [refusal for _ in queries]
    for index, query in enumerate(queries):
        try:
            accepted.append(system.query(str(index), query))
        except (ValueError, KeyError, SyntaxError, ZeroDivisionError) as exc:
            answers[str(index)] = FlowAnswer(getattr(exc, "code", "ENCLOSURE_UNSUPPORTED_OPERATOR"), str(exc)[:200])
    for start in range(0, len(accepted), _BATCH):
        answers.update(_call(system, accepted[start:start + _BATCH]))
    return [answers[str(index)] for index in range(len(queries))]
