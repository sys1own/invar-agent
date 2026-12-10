"""Fail-closed execution of trajectory queries and threshold searches.

A query of an ODE model is reported with the validated enclosure of the sealed equations
(`VALIDATED_FLOW`). Three nested time grids evaluate the executable as an independent cross-check, and
where the engine declines a query their estimate is reported, labelled `TRAJECTORY_FUNCTIONAL`.
A threshold search is certified by an exclusion cover of its parameter range; where nothing can be
enclosed a sampling scan is recorded as an estimate only. Anything that can be neither enclosed nor
bounded ends `INCONCLUSIVE_UNVERIFIED` with a typed reason.
"""
from __future__ import annotations

from dataclasses import asdict
import json
import math
from typing import Any, Mapping

import blake3

from invar_agent.ir.forcing import apply_forcing, forcing_grid, merge_segment_result

from .claims import ComputationCertificate, ComputedQuantity, seal_computation_certificate
from .enclosure import (ENCLOSED, EVENT_ABSENT, REDUCTION_OPS, STRUCTURAL, FlowAnswer, enclose_queries,
                        parameter_probe, query_for_output, threshold_truth)
from .epistemic import incomplete_certificate, with_computed_evidence
from .equilibrium import equilibrium_summary
from .kernel_purity import instrument_purity
from .level_set import certify_level_set, search_level_set
from .query_algebra import (QueryEvaluationError, _compile_eval, eval_temporal_query, evaluate_ensemble_pairs,
                            run_coarse_spatial_companion)

_MIN_COARSE_STEPS = 200
_ENSEMBLE_PAIRS = 512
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

    def ensemble(self, query: Mapping[str, Any], unit: str = "1") -> ComputedQuantity:
        """`mean`, `variance`, `std` or `prob` of the end-of-path state over independent seeded paths.

        The estimate is statistical and carries the estimator's own error bound; the step of the
        sampling scheme is disclosed because its bias is not bounded."""
        if query["op"] != "final":
            raise QueryEvaluationError("QUERY_ENSEMBLE_OP_UNSUPPORTED", f"Ensemble statistics of {query['op']!r} are not executable")
        if "mc_seed" not in self.slots:
            raise QueryEvaluationError("ENSEMBLE_STREAM_UNBOUND", "The kernel has no seed slot to vary between paths")
        pairs, agg = _ENSEMBLE_PAIRS, query["aggregator"]
        base = int(self.initial[self.slots["mc_seed"]])
        result = self.bridge.run_python(
            self.code, list(self.initial), float(self.contract.dt), 1, timeout_seconds=120.0,
            ensemble={"slot": self.slots["mc_seed"], "seeds": [base + k for k in range(2 * pairs)]},
        )
        if not result.get("finite"):
            raise QueryEvaluationError("NONFINITE_EXECUTABLE_RESULT", "A sampled path left the finite range")
        names = sorted(self.slots, key=self.slots.__getitem__)
        body = _compile_eval(query["body"])
        values = [float(body({**self.constants, **{n: row[self.slots[n]] for n in names}})) for row in result["ensemble"]]
        threshold = (lambda x: x > 0.5) if agg == "PROB" else None
        estimate = evaluate_ensemble_pairs(list(zip(values[0::2], values[1::2])), aggregator=agg, threshold_fn=threshold)
        if not estimate.reliable:
            raise QueryEvaluationError("STATISTICAL_ESTIMATOR_UNRELIABLE", str(estimate.failure_reason))
        lo, hi = estimate.estimate - estimate.halfwidth, estimate.estimate + estimate.halfwidth
        if agg == "PROB":
            lo, hi = max(0.0, lo), min(1.0, hi)
        size = self.constants.get("dt_step", self.initial[self.slots["dt_step"]] if "dt_step" in self.slots else None)
        step = f", sampling step dt_step={size:.8g}" if size is not None else ""
        return ComputedQuantity(
            name=query["output"], unit=unit, value=estimate.estimate, lo=lo, hi=hi, epsilon_total=estimate.halfwidth,
            expression=(f"{agg.lower()}({query['body']}) at the end of the horizon: statistical estimate from {2 * pairs} "
                        f"independent seeded paths, 95% confidence half-width {estimate.halfwidth:.3g}{step}; "
                        "the bias of the time-stepping scheme is not bounded"),
            method="MC_EMPIRICAL_BERNSTEIN",
        )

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


# A scan proves nothing about the points it did not visit, so its statuses are never reported as verdicts.
_SCAN_STATUS = {
    "CERTIFIED": "SCAN_CROSSING_BRACKETED", "VERIFIED_EVERYWHERE": "SCAN_SATISFIED_AT_EVERY_SAMPLE",
    "VERIFIED_NOWHERE": "SCAN_SATISFIED_AT_NO_SAMPLE", "BOUNDARY_NOT_IN_DOMAIN": "SCAN_FOUND_NO_CROSSING",
    "INCONCLUSIVE_UNVERIFIED": "SCAN_UNRESOLVED",
}
_CERTIFIED_SEARCH = {"BOUNDARY_CERTIFIED", "SATISFIED_AT_RANGE_END", "NOT_SATISFIABLE_IN_RANGE"}


def _scan_boundary(runner: _TraceRunner, search: Mapping[str, Any], lo: float, hi: float) -> dict[str, Any]:
    spec, query = search["level_set"], search["query"]
    try:
        found = search_level_set(
            lambda p: runner.evaluate(query, {spec["parameter"]: p}), p_min=lo, p_max=hi,
            comparator=spec["comparator"], threshold=spec["threshold"], want=spec["want"],
        )
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        return {"status": "SCAN_FAILED", "reason": getattr(exc, "code", "QUERY_EXECUTION_UNVERIFIED")}
    return {**asdict(found), "status": _SCAN_STATUS[found.status]}


def _cross_check(runner: _TraceRunner, query: Mapping[str, Any], parameter: str, end: tuple[float, FlowAnswer]) -> None:
    """The executable, evaluated at an end of a certified search, may not contradict its enclosure."""
    try:
        _checked_value(runner, query, end[1], {parameter: end[0]})
    except QueryEvaluationError as exc:
        if exc.code not in _ESTIMATOR_LIMITS:
            raise


def _end_record(end: tuple[float, FlowAnswer] | None) -> dict[str, Any] | None:
    if end is None:
        return None
    parameter, answer = end
    bounded = answer.lo is not None and math.isfinite(answer.hi)
    return {"p": parameter, "status": answer.status, "value": [answer.lo, answer.hi] if bounded else None,
            "at_least": None if bounded else answer.lo}


def _certified_search(runner: _TraceRunner, search: Mapping[str, Any]) -> dict[str, Any]:
    """The record of a sealed threshold search: what is proven, over what range, at which other values."""
    spec, query = search["level_set"], search["query"]
    parameter = spec["parameter"]
    if parameter not in runner.graph.omega or parameter not in runner.slots:
        raise QueryEvaluationError("BOUNDARY_PARAMETER_UNBOUND", f"{parameter!r} has no executable domain")
    lo, hi = runner.graph.omega[parameter]
    if not lo < hi:
        raise QueryEvaluationError("BOUNDARY_PARAMETER_UNBOUND", f"{parameter!r} has a degenerate domain")
    record: dict[str, Any] = {**spec, "output": spec["query_output"], "op": query["op"], "body": query["body"], "range": [lo, hi]}
    runner.graph.assert_sealed()
    try:
        probe = parameter_probe(runner.graph, search, runner.contract, runner.families)
    except (ValueError, KeyError, SyntaxError, ZeroDivisionError) as exc:
        return {**record, "status": "BOUNDARY_NOT_CERTIFIED", "reason": getattr(exc, "code", "ENCLOSURE_INPUT_UNSUPPORTED"),
                "detail": str(exc)[:200], "scan": _scan_boundary(runner, search, lo, hi)}
    steps = [0]

    def enclose(a: float, b: float) -> FlowAnswer:
        answer = probe.at(a, b)
        steps[0] += answer.steps
        return answer

    found = certify_level_set(
        enclose, lambda answer: threshold_truth(answer, spec["comparator"], spec["threshold"]),
        p_min=lo, p_max=hi, want=spec["want"], continuous=query["op"] not in ("first_time", "period"),
    )
    if found.status != "BOUNDARY_NOT_CERTIFIED":
        for end in (found.satisfied, found.unsatisfied):
            if end is not None:
                _cross_check(runner, query, parameter, end)
    start = lo if spec["want"] == "min" else hi
    bracket = {"BOUNDARY_CERTIFIED": lambda: sorted((found.excluded_to, found.satisfied[0])),
               "SATISFIED_AT_RANGE_END": lambda: [start, start]}.get(found.status, lambda: None)()
    record.update(
        status=found.status, reason=found.reason, engine=probe.engine, held=dict(probe.held), bracket=bracket,
        crossing=sorted(found.crossing) if found.crossing else None,
        excluded={"from": start, "to": found.excluded_to, "boxes": len(found.excluded),
                  "digest": blake3.blake3(json.dumps(found.excluded).encode()).hexdigest()},
        satisfied=_end_record(found.satisfied), unsatisfied=_end_record(found.unsatisfied),
        calls=found.calls, steps=steps[0],
    )
    if found.reason in STRUCTURAL:
        record["scan"] = _scan_boundary(runner, search, lo, hi)
    return record


def _boundary_quantity(record: Mapping[str, Any], units: Mapping[str, str]) -> ComputedQuantity | None:
    if record["status"] not in _CERTIFIED_SEARCH:
        return None
    parameter, absent = record["parameter"], record["status"] == "NOT_SATISFIABLE_IN_RANGE"
    lo, hi = (0.0, 0.0) if absent else record["bracket"]  # an absence is a satisfying set of measure zero
    name = f"measure of {parameter} meeting the condition" if absent else f"{record['want']} {parameter}"
    return ComputedQuantity(
        name=name, unit=units.get(parameter, "1"), value=0.5 * lo + 0.5 * hi, lo=lo, hi=hi, epsilon_total=0.5 * (hi - lo),
        expression=f"{record['want']} {parameter}: {record['op']}({record['body']}) {record['comparator']} {record['threshold']!r}",
        method="VALIDATED_BOUNDARY",
    )


def attach_run_evidence(state: Any, planner_result: Mapping[str, Any], bridge: Any) -> None:
    """What a claim run computed beside its verdict: the claim's evaluation on its domain, and a search it
    also asked for. Both are signed with the certificate and read by no gate."""
    graph = state.ihcg
    if graph is None or graph.claimless or getattr(state.meaningfulness_certificate, "schema_version", "") == "claim_proved_on_domain.v1":
        return  # a proof certificate carries its own enclosure record
    evidence = {"claim_evaluation": state.claim_evaluation} if state.claim_evaluation else {}
    if graph.search is not None and state.executed_module_digest is not None:
        sci = planner_result.get("sci_ir") if isinstance(planner_result.get("sci_ir"), Mapping) else {}
        try:
            runner = _TraceRunner(state, bridge, sci, planner_result.get("state_families") or {})
            evidence["boundary"] = _certified_search(runner, graph.search)
        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
            evidence["boundary"] = {**graph.search["level_set"], "status": "BOUNDARY_NOT_CERTIFIED",
                                    "reason": getattr(exc, "code", "QUERY_EXECUTION_UNVERIFIED"), "detail": str(exc)[:300]}
    if evidence:
        state.meaningfulness_certificate = with_computed_evidence(state.meaningfulness_certificate, evidence)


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
    queries += [query_for_output(sci, o["target"]) for o in sci.get("observables") or [] if o.get("reduction") in REDUCTION_OPS]
    if not queries and not steady and sci.get("archetype") == "ODE_PDE":
        queries = [{"output": s["name"], "op": "final", "body": s["name"]} for s in sci.get("symbols", []) if s.get("role") == "STATE"]
        queries += [query_for_output(sci, o["target"]) for o in sci.get("observables") or []]  # a derived value is an answer too
    return queries[:32]


def _checked_value(runner: _TraceRunner, query: Mapping[str, Any], proof: FlowAnswer,
                   overrides: Mapping[str, float] | None = None) -> tuple[float, float, float, str]:
    """`(value, lo, hi, method)` of one query. The enclosure decides; the grid estimate cross-checks
    it, and stands in, under its own label, only where the engine declines."""
    try:
        value, bound = runner.evaluate(query, overrides) if overrides else runner.evaluate(query)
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


def _units(sci: Mapping[str, Any]) -> dict[str, str]:
    return {s["name"]: s["dimension"].get("unit_label") or "1" for s in sci.get("symbols", [])}


def _query_quantities(runner: _TraceRunner, sci: Mapping[str, Any], queries: list[dict[str, Any]],
                      searched: str | None = None) -> tuple[list[ComputedQuantity], dict[str, Any]]:
    """`searched` names the output of a threshold search: that its nominal value cannot be bounded
    does not withhold the search, which is the request."""
    units = _units(sci)
    proofs = enclose_queries(runner.graph, sci, runner.contract, runner.families, queries)
    out, audits = [], {}
    for query, proof in zip(queries, proofs):
        if query.get("aggregator", "NONE") != "NONE":
            out.append(runner.ensemble(query, units.get(query["output"], "1")))
            continue
        if sci.get("archetype") == "MONTE_CARLO" and (query["op"] != "final" or any(
                s["name"] in query["body"] and s.get("role") == "STATE" for s in sci.get("symbols", []))):
            # One execution of a sampled model is one whole path, so a trace of it has no time axis and a state of it is one draw.
            raise QueryEvaluationError("SAMPLED_MODEL_NEEDS_ENSEMBLE_STATISTIC",
                                       f"{query['output']!r} reads a single sampled path; ask for mean, variance, std or prob of it")
        try:
            value, lo, hi, method = _checked_value(runner, query, proof)
        except QueryEvaluationError as exc:
            if query["output"] != searched or exc.code not in _ESTIMATOR_LIMITS:
                raise
            audits[query["output"]] = {**proof.audit(), "unreported": exc.code}
            continue
        if query["op"] == "first_time" and not str(query.get("t_start") or "").strip() and value <= runner.t0 + 1e-12:
            # "The first time it is true" is no answer when it is true at the start; a cycle is asked for as a period.
            raise QueryEvaluationError("EVENT_HOLDS_AT_START", f"{query['body']!r} already holds at the initial time, so its first time is the start")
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
    search = getattr(state.ihcg, "search", None)
    queries = _requested_queries(sci, bool(steady))
    boundary: dict[str, Any] | None = None
    try:
        if sci.get("level_set") and search is None:
            raise QueryEvaluationError("BOUNDARY_SEARCH_UNSEALED", "The requested search is not part of the sealed graph")
        runner = None
        if queries or search:
            runner = _TraceRunner(state, bridge, sci, planner_result.get("state_families") or {})
        if search:
            boundary = _certified_search(runner, search)
        if steady and not steady.get("equilibria"):
            _unverified(state, steady.get("error", "NO_CERTIFIED_EQUILIBRIUM"), steady.get("detail", ""),
                        {"equilibrium": dict(steady), **({"boundary": boundary} if boundary else {})})
            return
        found = _boundary_quantity(boundary, _units(sci)) if boundary else None
        quantities = ([found] if found else []) + (_equilibrium_quantities(sci, steady) if steady else [])
        audits: dict[str, Any] = {}
        if runner is not None:
            computed, audits = _query_quantities(runner, sci, queries, search["level_set"]["query_output"] if search else None)
            quantities += computed
        elif sci.get("archetype") == "MONTE_CARLO" and not steady:
            raise QueryEvaluationError("SAMPLED_MODEL_NEEDS_ENSEMBLE_STATISTIC",
                                       "a sampled model reports a statistic over paths: ask for mean, variance, std or prob")
        elif not steady and sci.get("archetype") != "FIXED_POINT":  # a fixed-point kernel trace holds residuals, not values
            quantities += _telemetry_quantities(state)
        if boundary and found is None:
            _unverified(state, boundary["status"], f"{boundary['reason']} while searching {boundary['parameter']}",
                        {"boundary": boundary, "quantities": [q.model_dump(mode="json") for q in quantities]})
            return
        if not quantities:
            raise QueryEvaluationError("NO_COMPUTED_QUANTITY", "The run produced no bounded value for this request")
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        _unverified(state, getattr(exc, "code", "QUERY_EXECUTION_UNVERIFIED"), str(exc)[:300],
                    {"boundary": boundary} if boundary else None)
        return
    state.meaningfulness_certificate = seal_computation_certificate(ComputationCertificate(
        run_id=state.blueprint.blueprint_id,
        ihcg_digest=getattr(state.ihcg, "h_ihcg", "") or "0" * 64,
        uast_digest=state.executed_module_digest or "0" * 64,
        purity_audit={"preserved_vs_enforced": {k: str(v) for k, v in state.preserved_vs_enforced.items()}},
        fidelity_audits=audits, quantities=tuple(quantities[:32]), boundary=boundary,
        claim_set_digest=blake3.blake3(b"claimless").hexdigest(), blake3_receipt="0" * 64,
    ))
    state.status = state.epistemic_verdict = "COMPUTED_NO_CLAIM"
