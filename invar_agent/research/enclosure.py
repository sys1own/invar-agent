"""Rigorous enclosures of trajectory queries, built from the sealed equations of an ODE run.

The system handed to the validated integrator (`_native/src/validated_flow.rs`) comes from the sealed
IHCG: the evolution equations with algebraic definitions substituted, the sealed initial state and
parameters, and the forcing schedule. Whatever cannot be handed over faithfully, or cannot be
enclosed, is declined with a typed reason; nothing is clamped or approximated on the engine's behalf.
"""
from __future__ import annotations

import ast
import copy
from dataclasses import dataclass
from fractions import Fraction
import json
import math
from typing import Any, Mapping, Sequence

from invar_agent import _native

from .meaningfulness import _csel, _parse

ENCLOSED = "ENCLOSED"
EVENT_ABSENT = "EVENT_PROVEN_ABSENT"
_NAMED_CONSTANTS = {"pi": math.pi, "e": math.e}
_BATCH = 8  # the engine takes at most eight integral queries per call
_BUDGET_MS = 10_000
_MAX_INLINED_NODES = 4096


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
    try:
        report = json.loads(_native.py_enclose_flow(json.dumps({**system.request, "queries": list(batch)})))
    except ValueError as exc:
        return {q["id"]: FlowAnswer("ENCLOSURE_INPUT_UNSUPPORTED", str(exc)[:200]) for q in batch}
    out = {}
    for query in batch:
        answer = report["queries"][query["id"]]
        lo, hi = answer.get("value") or (None, None)
        out[query["id"]] = FlowAnswer(answer["status"], answer.get("detail", ""), lo, hi, answer.get("lower"),
                                      report["order"], report["steps"])
    return out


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
