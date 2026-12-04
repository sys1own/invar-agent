"""Fail-closed execution of trajectory queries and level-set brackets for claimless runs.

A query of an ODE model is reported with the validated enclosure of the sealed equations
(`VALIDATED_FLOW`). Three nested time grids evaluate the executable as an independent cross-check, and
where the engine declines a query their estimate is reported, labelled `TRAJECTORY_FUNCTIONAL`.
Anything that can be neither enclosed nor bounded ends `INCONCLUSIVE_UNVERIFIED` with a typed reason;
a level-set bracket is reported but never certified.
"""
from __future__ import annotations

from dataclasses import asdict
import math
from typing import Any, Mapping

import blake3

from invar_agent.ir.forcing import apply_forcing, forcing_grid, merge_segment_result

from .claims import ComputationCertificate, ComputedQuantity, seal_computation_certificate
from .enclosure import ENCLOSED, EVENT_ABSENT, FlowAnswer, enclose_queries
from .epistemic import incomplete_certificate
from .equilibrium import equilibrium_summary
from .kernel_purity import instrument_purity
from .level_set import search_level_set
from .query_algebra import QueryEvaluationError, eval_temporal_query, run_coarse_spatial_companion

_REDUCTION_OPS = {"TRAJECTORY_MAX": "max", "TRAJECTORY_MIN": "min", "TRAJECTORY_FINAL": "final"}
_MIN_COARSE_STEPS = 200
# Failures of the grid estimator itself, which a proof about the same query supersedes.
_ESTIMATOR_LIMITS = {"QUERY_NOT_GRID_CONVERGED", "EVENT_NOT_REACHED_IN_HORIZON", "PERIOD_NOT_ESTABLISHED"}


class _TraceRunner:
    def __init__(self, state: Any, bridge: Any, sci: Mapping[str, Any], families: Mapping[str, Any]) -> None:
        contract = self.contract = state.blueprint.contracts[-1]
        self.bridge, self.graph = bridge, state.ihcg
        self.code = instrument_purity(state.blueprint.code_template)
        self.slots = {s.symbol: s.slot_idx for s in state.ihcg.slots}
        self.initial = list(contract.initial_state)
        self.initial.extend([0.0] * max(0, max(self.slots.values()) + 1 - len(self.initial)))
        self.span = float(contract.dt) * int(contract.steps)
        clocks = [s["name"] for s in sci.get("symbols", []) if s.get("role") == "INDEPENDENT_VAR"]
        self.clock = clocks[0] if len(clocks) == 1 else ""
        self.t0 = float(self.initial[self.slots[self.clock]]) if self.clock in self.slots else 0.0
        self.base_steps = max(_MIN_COARSE_STEPS, int(contract.steps))
        self.families = dict(families or {})
        self._traces: dict[int, tuple] = {}
        # Fixed parameters read only by a query own no kernel slot; their value is the declared one.
        self.constants = {
            s["name"]: float(s["initial_or_default"]) for s in sci.get("symbols", [])
            if s["name"] not in self.slots and (s.get("role") == "CONSTANT" or (
                s.get("role") == "CONTROL_PARAM" and (s.get("domain") or {}).get("lo") == (s.get("domain") or {}).get("hi") is not None))
        }

    def _execute(self, init: list[float], dt: float, steps: int, trace: tuple[int, ...]) -> dict[str, Any]:
        result = self.bridge.run_python(self.code, init, dt, steps, timeout_seconds=10.0, trace_slots=trace)
        if not result.get("finite"):
            raise QueryEvaluationError("NONFINITE_EXECUTABLE_RESULT", "Kernel produced a non-finite state")
        return result

    def trace(self, steps: int, overrides: Mapping[str, float]) -> tuple[list[float], list[dict[str, float]]]:
        if overrides:  # parameter searches solve many models: keep only the nominal traces
            return self._solve(steps, overrides)
        if steps not in self._traces:
            self._traces[steps] = self._solve(steps, overrides)
        return self._traces[steps]

    def _solve(self, steps: int, overrides: Mapping[str, float]) -> tuple[list[float], list[dict[str, float]]]:
        names = sorted(self.slots, key=self.slots.__getitem__)
        indices = tuple(self.slots[n] for n in names)
        init = list(self.initial)
        for name, value in overrides.items():
            init[self.slots[name]] = float(value)
        dt = self.span / steps
        schedule = self.graph.forcing_schedule
        segments = list(forcing_grid(schedule, self.slots, dt, steps)) if schedule is not None else [(steps, {})]
        # A zero-width step makes observables consistent with the initial state before sampling it.
        head = list(self._execute(apply_forcing(init, segments[0][1]), 0.0, 1, ())["state"])
        state, merged = apply_forcing(init, segments[0][1]), None
        for count, values in segments:
            state = apply_forcing(state, values)
            result = self._execute(state, dt, count, indices)
            state, merged = list(result["state"]), merge_segment_result(merged, result)
        rows = [{**self.constants, **{n: float(head[self.slots[n]]) for n in names}}]
        rows += [{**self.constants, **dict(zip(names, map(float, row)))} for row in merged["trace_values"]]
        return [self.t0 + k * dt for k in range(len(rows))], rows

    def evaluate(self, query: Mapping[str, Any], overrides: Mapping[str, float] | None = None) -> tuple[float, float]:
        if query.get("aggregator", "NONE") != "NONE":
            raise QueryEvaluationError("QUERY_ENSEMBLE_NOT_EXECUTABLE", "Ensemble aggregators are not wired to execution")
        probed = sorted({p["family"] for p in query.get("probes") or []})
        if len(probed) > 1:
            raise QueryEvaluationError("SPATIAL_COMPANION_UNAVAILABLE", "Probes across several families are unsupported")
        grids = [self.trace(self.base_steps * r, overrides or {}) for r in (1, 2, 4)]
        extra: dict[str, Any] = {}
        if probed:
            meta = self.families.get(probed[0])
            env = {n: float(self.initial[i]) for n, i in self.slots.items()}
            env.update({k: float(v) for k, v in (overrides or {}).items()})
            companion = run_coarse_spatial_companion(meta or {}, self.t0, self.t0 + self.span, self.base_steps * 4, env)
            if companion is None:
                raise QueryEvaluationError("SPATIAL_COMPANION_UNAVAILABLE", f"No coarse grid for family {probed[0]!r}")
            extra = {"spatial_coarse_times": companion[0], "spatial_coarse_rows": companion[1], "coarse_families": companion[2]}
        coarse, _ = eval_temporal_query(query, *grids[0], families=self.families, **extra)
        mid, _ = eval_temporal_query(query, *grids[1], families=self.families, **extra)
        value, bound = eval_temporal_query(
            query, *grids[2], coarse_times=grids[1][0], coarse_rows=grids[1][1], families=self.families, **extra,
        )
        floor = 1e-10 * max(1.0, abs(value))
        if abs(value - mid) > abs(mid - coarse) + floor:
            raise QueryEvaluationError("QUERY_NOT_GRID_CONVERGED", f"Refinement does not contract for {query.get('output')!r}")
        bound = max(bound, floor)
        if not (math.isfinite(value) and math.isfinite(bound)):
            raise QueryEvaluationError("NONFINITE_EXECUTABLE_RESULT", "Query value or bound is not finite")
        return value, bound


def _query_for_output(sci: Mapping[str, Any], output: str) -> dict[str, Any]:
    for query in sci.get("queries") or []:
        if query["output"] == output:
            return dict(query)
    for obs in sci.get("observables") or []:
        if obs.get("target") == output and obs.get("reduction") in _REDUCTION_OPS:
            return {"output": output, "op": _REDUCTION_OPS[obs["reduction"]], "body": obs["expr"]["name"]}
    return {"output": output, "op": "final", "body": output}


# A scan proves nothing about the points it did not visit, so its statuses are never reported as verdicts.
_SCAN_STATUS = {
    "CERTIFIED": "SCAN_CROSSING_BRACKETED", "VERIFIED_EVERYWHERE": "SCAN_SATISFIED_AT_EVERY_SAMPLE",
    "VERIFIED_NOWHERE": "SCAN_SATISFIED_AT_NO_SAMPLE", "BOUNDARY_NOT_IN_DOMAIN": "SCAN_FOUND_NO_CROSSING",
    "INCONCLUSIVE_UNVERIFIED": "SCAN_UNRESOLVED",
}


def _search_boundary(runner: _TraceRunner, sci: Mapping[str, Any]) -> dict[str, Any]:
    spec = sci["level_set"]
    parameter = spec["parameter"]
    if parameter not in runner.graph.omega or parameter not in runner.slots:
        raise QueryEvaluationError("BOUNDARY_PARAMETER_UNBOUND", f"{parameter!r} has no executable domain")
    lo, hi = runner.graph.omega[parameter]
    if not lo < hi:
        raise QueryEvaluationError("BOUNDARY_PARAMETER_UNBOUND", f"{parameter!r} has a degenerate domain")
    query = _query_for_output(sci, spec["query_output"])
    found = search_level_set(
        lambda p: runner.evaluate(query, {parameter: p}), p_min=lo, p_max=hi,
        comparator=spec["comparator"], threshold=spec["threshold"], want=spec["want"],
    )
    return {"level_set": {**asdict(found), "status": _SCAN_STATUS[found.status], "parameter": parameter, "output": spec["query_output"],
                          "comparator": spec["comparator"], "threshold": spec["threshold"], "certified_verdict": False}}


def _telemetry_quantities(state: Any) -> list[ComputedQuantity]:
    """Observables of a model without a time axis; run diagnostics are not results."""
    return [
        ComputedQuantity(name=str(k), expression=str(k), unit="1", value=float(v), lo=float(v) - 1e-12 * max(1.0, abs(v)),
                         hi=float(v) + 1e-12 * max(1.0, abs(v)), epsilon_total=1e-12 * max(1.0, abs(v)), method="ALGEBRAIC_INTERVAL")
        for r in state.results for k, v in (getattr(r, "telemetry", None) or {}).items()
        if str(k).startswith("obs_") and isinstance(v, (int, float)) and math.isfinite(float(v))
    ]


def _requested_queries(sci: Mapping[str, Any], steady: bool) -> list[dict[str, Any]]:
    """Explicit queries plus requested trajectory reductions; a bare time model reports its final states and outputs."""
    queries = [dict(q) for q in sci.get("queries") or []]
    queries += [_query_for_output(sci, o["target"]) for o in sci.get("observables") or [] if o.get("reduction") in _REDUCTION_OPS]
    if not queries and not steady and sci.get("archetype") == "ODE_PDE":
        queries = [{"output": s["name"], "op": "final", "body": s["name"]} for s in sci.get("symbols", []) if s.get("role") == "STATE"]
        queries += [_query_for_output(sci, o["target"]) for o in sci.get("observables") or []]  # a derived value is an answer too
    return queries[:32]


def _checked_value(runner: _TraceRunner, query: Mapping[str, Any], proof: FlowAnswer) -> tuple[float, float, float, str]:
    """`(value, lo, hi, method)` of one query. The enclosure decides; the grid estimate cross-checks
    it, and stands in, under its own label, only where the engine declines."""
    try:
        value, bound = runner.evaluate(query)
    except QueryEvaluationError as exc:
        if exc.code not in _ESTIMATOR_LIMITS:
            raise
        if proof.status == ENCLOSED:
            return 0.5 * proof.lo + 0.5 * proof.hi, proof.lo, proof.hi, "VALIDATED_FLOW"
        if proof.status == EVENT_ABSENT:
            raise QueryEvaluationError("EVENT_NOT_REACHED_IN_HORIZON", "Proven: the predicate never turns true inside the window") from exc
        raise
    low, high = value - bound, value + bound
    disjoint = (proof.status == ENCLOSED and (high < proof.lo or low > proof.hi)) or proof.status == EVENT_ABSENT or (
        proof.proven_negative_until is not None and high < proof.proven_negative_until)
    if disjoint:
        found = f"[{proof.lo}, {proof.hi}]" if proof.status == ENCLOSED else proof.status
        raise QueryEvaluationError("ENCLOSURE_EXECUTABLE_MISMATCH",
                                   f"The executable gives {value} +- {bound} for {query.get('output')!r}, the sealed equations {found}")
    if proof.status == ENCLOSED:
        return 0.5 * proof.lo + 0.5 * proof.hi, proof.lo, proof.hi, "VALIDATED_FLOW"
    return value, low, high, "TRAJECTORY_FUNCTIONAL"


def _query_quantities(runner: _TraceRunner, sci: Mapping[str, Any], queries: list[dict[str, Any]]
                      ) -> tuple[list[ComputedQuantity], dict[str, Any]]:
    units = {s["name"]: s["dimension"].get("unit_label") or "1" for s in sci.get("symbols", [])}
    proofs = enclose_queries(runner.graph, sci, runner.contract, runner.families, queries)
    out, audits = [], {}
    for query, proof in zip(queries, proofs):
        value, lo, hi, method = _checked_value(runner, query, proof)
        out.append(ComputedQuantity(
            name=query["output"], expression=f"{query['op']}({query['body']})", unit=units.get(query["output"], "1"),
            value=value, lo=lo, hi=hi, epsilon_total=max(value - lo, hi - value), method=method,
        ))
        audits[query["output"]] = proof.audit()
    return out, audits


def _equilibrium_quantities(sci: Mapping[str, Any], result: Mapping[str, Any]) -> list[ComputedQuantity]:
    units = {s["name"]: s["dimension"].get("unit_label") or "1" for s in sci.get("symbols", [])}
    out = []
    for index, record in enumerate(result["equilibria"]):
        summary = equilibrium_summary(result, index)
        for name, root in record["values"].items():
            out.append(ComputedQuantity(
                name=f"{name}[equilibrium {index + 1}]", expression=summary, unit=units.get(name, "1"),
                value=root["value"], lo=root["lo"], hi=root["hi"], epsilon_total=(root["hi"] - root["lo"]) / 2,
                method="FIXED_POINT_KRAWCZYK",
            ))
    return out


def _unverified(state: Any, reason: str, detail: str, diagnostics: Mapping[str, Any] | None = None) -> None:
    state.status = state.epistemic_verdict = "INCONCLUSIVE_UNVERIFIED"
    state.reason_code = reason
    state.meaningfulness_certificate = incomplete_certificate(
        state.blueprint.blueprint_id, state.blueprint.falsifiable_hypothesis,
        f"{reason}: {detail}" if detail else reason, diagnostics=dict(diagnostics or {}),
    )


def seal_claimless_run(state: Any, planner_result: Mapping[str, Any], bridge: Any) -> None:
    """Attach the computation certificate of a claimless run, or fail closed with a typed reason."""
    sci = planner_result.get("sci_ir") if isinstance(planner_result.get("sci_ir"), Mapping) else {}
    steady = planner_result.get("equilibrium_analytics") or {}
    queries = _requested_queries(sci, bool(steady))
    try:
        runner = None
        if queries or sci.get("level_set"):
            runner = _TraceRunner(state, bridge, sci, planner_result.get("state_families") or {})
        if runner is not None and sci.get("level_set"):
            found = _search_boundary(runner, sci)
            summary = found["level_set"]
            _unverified(state, "BOUNDARY_BRACKET_NOT_CERTIFIED",
                        f"{summary['status']} p* in [{summary['p_lo']}, {summary['p_hi']}] for {summary['parameter']}", found)
            return
        if steady and not steady.get("equilibria"):
            _unverified(state, steady.get("error", "NO_CERTIFIED_EQUILIBRIUM"), steady.get("detail", ""),
                        {"equilibrium": dict(steady)})
            return
        quantities, audits = _equilibrium_quantities(sci, steady) if steady else [], {}
        if runner is not None:
            computed, audits = _query_quantities(runner, sci, queries)
            quantities += computed
        elif not steady and sci.get("archetype") != "FIXED_POINT":  # a fixed-point kernel trace holds residuals, not values
            quantities += _telemetry_quantities(state)
        if not quantities:
            raise QueryEvaluationError("NO_COMPUTED_QUANTITY", "The run produced no bounded value for this request")
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        _unverified(state, getattr(exc, "code", "QUERY_EXECUTION_UNVERIFIED"), str(exc)[:300])
        return
    state.meaningfulness_certificate = seal_computation_certificate(ComputationCertificate(
        run_id=state.blueprint.blueprint_id,
        ihcg_digest=getattr(state.ihcg, "h_ihcg", "") or "0" * 64,
        uast_digest=state.executed_module_digest or "0" * 64,
        purity_audit={"preserved_vs_enforced": {k: str(v) for k, v in state.preserved_vs_enforced.items()}},
        fidelity_audits=audits, quantities=tuple(quantities[:32]), claim_set_digest=blake3.blake3(b"claimless").hexdigest(), blake3_receipt="0" * 64,
    ))
    state.status = state.epistemic_verdict = "COMPUTED_NO_CLAIM"
