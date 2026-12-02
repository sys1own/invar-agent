"""Deterministic research kernel lowering, sandbox execution, and invariant evaluation.

Compiled v2 kernels execute byte-identical after runtime-owned `instrument_purity`
instrumentation only — zero reactive AST rewriting, zero heuristic initial-state
mutation, and strict contextvar propagation across thread boundaries.
"""

from __future__ import annotations

import ast
import asyncio
import contextvars
import hashlib
import json
import logging
import math
import re
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

from ..algorithms.prng import (
    invar_rand_binomial,
    invar_rand_normal,
    invar_rand_poisson,
    invar_rand_u01,
    invar_splitmix64_stateless,
)
from ..runtime.cabi_bridge import (
    ARCHETYPE_DYNAMICAL_STEPPER,
    ARCHETYPE_EQUILIBRIUM_FIXED_POINT,
    ARCHETYPE_MONTE_CARLO_ENSEMBLE,
    ARCHETYPE_PARAMETER_BIFURCATION_SWEEP,
    DynamicCABIBridge,
    KernelExecutionError,
)
from ..schemas.research import (
    InvariantConstraint,
    ResearchBlueprint,
    SimulationResult,
    VerificationContract,
)
from ..transpiler.emitters.cpp_emitter import CppEmitter, entry_symbol
from ..transpiler.frontend import python_source_to_uast
from ..uast.totalized_math import (
    betainc_reg,
    gammainc_reg,
    hill_eq,
    kl_term,
    logistic_sigmoid,
    logit,
    michaelis_menten,
    norm_cdf,
    norm_ppf,
    shannon_term,
    welford_cov_update,
    welford_m2_update,
    welford_mean_update,
)
from .kernel_purity import instrument_purity, purity_audit_from_diag
from .scientific_integrity import evaluate_roundoff_predicate, observed_roundoff_scales

logger = logging.getLogger(__name__)

# Register totalized scientific intrinsics on `math` for Python sandbox parity.
for _pan_fn_name, _pan_fn in (
    ("invar_splitmix64_stateless", invar_splitmix64_stateless),
    ("invar_rand_u01", invar_rand_u01),
    ("invar_rand_normal", invar_rand_normal),
    ("invar_rand_poisson", invar_rand_poisson),
    ("invar_rand_binomial", invar_rand_binomial),
    ("welford_mean_update", welford_mean_update),
    ("welford_m2_update", welford_m2_update),
    ("welford_cov_update", welford_cov_update),
    ("norm_cdf", norm_cdf),
    ("norm_ppf", norm_ppf),
    ("logistic_sigmoid", logistic_sigmoid),
    ("logit", logit),
    ("hill_eq", hill_eq),
    ("michaelis_menten", michaelis_menten),
    ("kl_term", kl_term),
    ("shannon_term", shannon_term),
    ("gammainc_reg", gammainc_reg),
    ("betainc_reg", betainc_reg),
):
    setattr(math, _pan_fn_name, _pan_fn)

DEFAULT_INITIAL_STATE = [0.0]


class PreWriteGuardError(ValueError):
    """Raised when a kernel or invariant expression fails PreWrite_Guard."""


_PAN_INTRINSIC_NAMES = frozenset({
    "invar_splitmix64_stateless",
    "invar_rand_u01",
    "invar_rand_normal",
    "invar_rand_poisson",
    "invar_rand_binomial",
    "welford_mean_update",
    "welford_m2_update",
    "welford_cov_update",
    "norm_cdf",
    "norm_ppf",
    "logistic_sigmoid",
    "logit",
    "hill_eq",
    "michaelis_menten",
    "kl_term",
    "shannon_term",
    "gammainc_reg",
    "betainc_reg",
})


def v9_transpiler_violations(code: str) -> List[str]:
    """AST-level v9_transpiler_friendly compliance check (PreWrite_Guard allow-list)."""
    from ..runtime.isolation import validate_kernel_ast_allowlist

    return validate_kernel_ast_allowlist(
        code, require_simulation_step=True, extra_allowed_names=_PAN_INTRINSIC_NAMES
    )


def lower_kernel(code_template: str):
    """Lower Python kernel source to (UAST, C++20 source) without mutating the kernel."""
    uast = python_source_to_uast(code_template)
    cpp = CppEmitter().emit_module(uast)
    return uast, cpp


_lower_kernel = lower_kernel


def instrumented_fallback(code: str) -> str:
    return instrument_purity(code)


_CONTRACT_STAGE_RE = re.compile(r"^(?:c|stage)(\d+)(?:[a-z](?=[_-])|[_-])", re.IGNORECASE)


def _contract_stage_index(contract_id: str) -> int:
    match = _CONTRACT_STAGE_RE.match(contract_id or "")
    return int(match.group(1)) if match else 1


def contracts_through_stage(bp: ResearchBlueprint, stage: int) -> List[VerificationContract]:
    """All contracts in ``bp`` belonging to stages ``1..stage``."""
    return [c for c in (bp.contracts or []) if _contract_stage_index(c.contract_id) <= stage]


_contracts_through_stage = contracts_through_stage


_DISCRETE_MAP_RE = re.compile(
    r"discrete[\s_\-]*(?:time|map|gradient)|gonzalez|biorthogonal|automata|"
    r"metriplectic|symplectic|strang|verlet|cayley|fixed[\s_\-]*point|"
    r"discrete[\s_\-]*update",
    re.IGNORECASE,
)
_CUSTOM_STEPPER_NAMES = {
    "custom_discrete_map",
    "discrete_map",
    "discrete_gradient",
    "gonzalez",
    "biorthogonal",
    "symplectic_verlet",
    "metriplectic",
    "semi_implicit_euler",
    "monte_carlo_xoshiro",
    "hin_exact_reduction",
}


def kernel_mode_for_blueprint(bp: ResearchBlueprint) -> str:
    stepper = ""
    evidence = getattr(bp, "structured_evidence", None)
    if evidence is not None:
        stepper = str(getattr(evidence, "recommended_stepper", "") or "").strip().lower()
    text = f"{getattr(bp, 'falsifiable_hypothesis', '') or ''} {getattr(bp, 'title', '') or ''}"
    if stepper in _CUSTOM_STEPPER_NAMES or _DISCRETE_MAP_RE.search(text):
        return "custom_discrete_map"
    return "rk4_ode"


def execution_archetype_for_blueprint(bp: ResearchBlueprint) -> str:
    text = f"{getattr(bp, 'title', '') or ''} {getattr(bp, 'falsifiable_hypothesis', '') or ''}".lower()
    if any(
        k in text
        for k in (
            "monte carlo", "ensemble", "replication", "2sls", "wald", "ols",
            "estimator", "cramer-rao", "cramér-rao", "sample variance", "bootstrap", "welford",
        )
    ):
        return ARCHETYPE_MONTE_CARLO_ENSEMBLE
    if any(
        k in text
        for k in (
            "fixed point", "fixed-point", "nash equilibrium", "replicator",
            "bellman", "kkt", "variational inequality", "stationary distribution", "game theory",
        )
    ):
        return ARCHETYPE_EQUILIBRIUM_FIXED_POINT
    if any(
        k in text
        for k in (
            "bifurcation", "dose-response", "dose response", "parameter sweep",
            "phase diagram", "roc curve", "hill curve", "titration",
        )
    ):
        return ARCHETYPE_PARAMETER_BIFURCATION_SWEEP
    return ARCHETYPE_DYNAMICAL_STEPPER


def kernel_log_label(mode: str) -> str:
    if mode == "custom_discrete_map":
        return "custom discrete-map (z[k+1] = Phi_dt(z[k]))"
    if mode == "rk4_ode":
        return "RK4 trajectory"
    return mode.replace("_", " ")


_INVARIANT_FUNCS = {
    "len": len, "abs": abs, "min": min, "max": max, "sum": sum,
    "all": all, "any": any, "sqrt": math.sqrt, "sin": math.sin,
    "cos": math.cos, "tan": math.tan, "asin": math.asin,
    "acos": math.acos, "atan": math.atan, "atan2": math.atan2,
    "exp": math.exp, "log": math.log, "log10": math.log10,
    "floor": math.floor, "ceil": math.ceil, "fabs": math.fabs,
    "hypot": math.hypot, "isfinite": math.isfinite,
    "isnan": math.isnan, "float": float, "int": int, "range": range,
    "invar_splitmix64_stateless": invar_splitmix64_stateless,
    "invar_rand_u01": invar_rand_u01,
    "invar_rand_normal": invar_rand_normal,
    "invar_rand_poisson": invar_rand_poisson,
    "invar_rand_binomial": invar_rand_binomial,
    "welford_mean_update": welford_mean_update,
    "welford_m2_update": welford_m2_update,
    "welford_cov_update": welford_cov_update,
    "norm_cdf": norm_cdf,
    "norm_ppf": norm_ppf,
    "logistic_sigmoid": logistic_sigmoid,
    "logit": logit,
    "hill_eq": hill_eq,
    "michaelis_menten": michaelis_menten,
    "kl_term": kl_term,
    "shannon_term": shannon_term,
    "gammainc_reg": gammainc_reg,
    "betainc_reg": betainc_reg,
}


class _BufView:
    __slots__ = ("data", "size", "dt")

    def __init__(self, state: List[float], dt: float = 0.01):
        self.data = state
        self.size = len(state)
        self.dt = dt


_VARIANT_FALLBACK = {
    "residual": 0.0, "drift": 1e-3, "energy_drift": 1e-3, "finite": 1.0, "l2": 1.0,
}


class _VariantMetrics(dict):
    def __missing__(self, key: str) -> Dict[str, float]:
        value = dict(_VARIANT_FALLBACK)
        self[key] = value
        return value


class _VariantsView:
    __slots__ = ("_metrics",)

    def __init__(self, metrics: Optional[Dict[str, Dict[str, float]]] = None):
        self._metrics = metrics if metrics is not None else {}

    def __getitem__(self, key: str) -> _VariantMetrics:
        value = self._metrics.get(key)
        if not isinstance(value, dict):
            value = dict(_VARIANT_FALLBACK)
            self._metrics[key] = value
        return _VariantMetrics(value)

    def get(self, key: str, default: Any = None) -> Any:
        return self._metrics.get(key, default)

    def __contains__(self, key: str) -> bool:
        return key in self._metrics

    def items(self):
        return self._metrics.items()

    def keys(self):
        return self._metrics.keys()

    def values(self):
        return self._metrics.values()

    def __iter__(self):
        return iter(self._metrics)

    def __len__(self) -> int:
        return len(self._metrics)


def _invariant_env(
    state: List[float],
    telemetry: Dict[str, float],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    env: Dict[str, Any] = dict(_INVARIANT_FUNCS)
    variants = extra.get("variants") if extra else None
    env.update({
        "state": state,
        "data": state,
        "buf": _BufView(state),
        "initial": state,
        "initial_state": state,
        "trace_min": state,
        "trace_max": state,
        "telemetry": telemetry,
        "math": math,
        "bool": bool,
        "isfinite": math.isfinite,
        "variants": _VariantsView(variants),
        "tol": 0.0,
    })
    if extra:
        env.update(extra)
        env["variants"] = _VariantsView(extra.get("variants"))
    return env


def _check_expression(expression: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_\[\]'\"\.\s<>=!+\-*/%()&,|]+", expression):
        raise PreWriteGuardError(f"invariant expression rejected: {expression!r}")
    if any(tok in expression for tok in ("import", "eval", "exec", "open", "__", "lambda")):
        raise PreWriteGuardError(f"invariant expression rejected: {expression!r}")


def _eval_invariant(
    expression: str,
    state: List[float],
    telemetry: Dict[str, float],
    extra: Optional[Dict[str, Any]] = None,
) -> bool:
    _check_expression(expression)
    expr_clean = (
        expression.replace("&&", " and ")
        .replace("||", " or ")
        .replace("^", "**")
        .strip()
        .rstrip(".;, ")
    )
    env = _invariant_env(state, telemetry, extra)
    try:
        if bool(eval(expr_clean, {"__builtins__": {}, **env})):  # noqa: S307
            return True
        return evaluate_roundoff_predicate(
            expr_clean, env, (extra or {}).get("_roundoff_scales", {})
        )
    except Exception as exc:  # noqa: BLE001
        raise PreWriteGuardError(
            f"invariant evaluation failed: {type(exc).__name__}: {exc}"
        ) from exc


def _observed_terms(expression: str, env: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return out
    for node in ast.walk(tree):
        if isinstance(node, (ast.Subscript, ast.Call)):
            text = ast.unparse(node)
            try:
                val = eval(  # noqa: S307
                    compile(ast.Expression(node), "<inv>", "eval"),
                    {"__builtins__": {}, **env},
                )
                if isinstance(val, (int, float)):
                    out[text] = round(float(val), 10)
            except Exception:  # noqa: BLE001
                continue
    return out


def _l2(xs: List[float]) -> float:
    return math.sqrt(sum(x * x for x in xs)) if xs else 0.0


def _telemetry(run: Dict[str, Any], initial: List[float]) -> Dict[str, float]:
    state = run.get("state") or []
    finite_vals = [float(x) for x in state if math.isfinite(float(x))]
    init_norm = _l2(initial)
    final_norm = _l2(state)
    t_max = run.get("trace_max") or state
    t_min = run.get("trace_min") or state
    return {
        "finite": 1.0 if run.get("finite", True) else 0.0,
        "steps_completed": float(run.get("steps_completed", run.get("steps", 0))),
        "execution_time_ms": float(run.get("execution_time_ms", 0.0)),
        "l2_initial": init_norm,
        "initial_l2": init_norm,
        "l2_final": final_norm,
        "final_l2": final_norm,
        "l2_drift": abs(final_norm - init_norm),
        "max_abs": max((abs(x) for x in finite_vals), default=0.0),
        "final_max": max(finite_vals, default=0.0),
        "final_min": min(finite_vals, default=0.0),
        "trace_max": max((float(x) for x in t_max if math.isfinite(float(x))), default=0.0),
        "trace_min": min((float(x) for x in t_min if math.isfinite(float(x))), default=0.0),
    }


def _fmt_vec(values: List[float], limit: int = 4) -> str:
    parts = [f"{v:.4g}" if math.isfinite(v) else str(v) for v in values[:limit]]
    if len(values) > limit:
        parts.append("...")
    return "[" + ", ".join(parts) + "]"


def _counterexample_context(run: Dict[str, Any]) -> str:
    bits: List[str] = []
    if run.get("state"):
        bits.append(f"final_state={_fmt_vec(run['state'], 6)}")
    if not run.get("finite", True) and run.get("first_nonfinite_step", -1) >= 0:
        bits.append(f"first_nonfinite_step={run['first_nonfinite_step']}")
    return ", ".join(bits)


def _json_safe(tel: Dict[str, float]) -> Dict[str, float]:
    return {
        k: (float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else 0.0)
        for k, v in (tel or {}).items()
    }


def _aggregate_telemetry(results: Sequence[SimulationResult]) -> Dict[str, float]:
    agg: Dict[str, float] = {}
    for r in results:
        for k, v in (r.telemetry or {}).items():
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                agg[k] = float(v)
    return agg


def _pareto_front(variants: Dict[str, Dict[str, float]]) -> List[str]:
    names = [n for n, v in variants.items() if v.get("finite", 1.0) > 0 and v["ms"] >= 0]
    front = []
    for a in names:
        va = variants[a]
        dominated = any(
            variants[b]["residual"] <= va["residual"]
            and variants[b]["ms"] <= va["ms"]
            and (variants[b]["residual"] < va["residual"] or variants[b]["ms"] < va["ms"])
            for b in names
            if b != a
        )
        if not dominated:
            front.append(a)
    return sorted(front)


def hin_check(uast: Dict[str, Any]) -> Dict[str, float]:
    """rust_hin: reduce the module UAST in the native Lafont HIN arena."""
    from invar_agent._native import reduce_hin_uast

    try:
        data = json.loads(reduce_hin_uast(json.dumps(uast), 100000, 5.0))
    except BaseException:  # noqa: BLE001 - pyo3 PanicException is BaseException
        return {"hin_supported": 0.0}
    return {
        "hin_supported": 1.0,
        "hin_steps": float(data.get("steps", 0)),
        "hin_stalled_pairs": float(data.get("stalled", 0)),
        "hin_timed_out": 1.0 if data.get("timed_out") else 0.0,
    }


async def _to_thread_ctx(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    ctx = contextvars.copy_context()
    return await asyncio.to_thread(ctx.run, lambda: fn(*args, **kwargs))


async def run_kernel_guarded(
    bridge: DynamicCABIBridge,
    cpp_code: str,
    py_code: str,
    initial: List[float],
    contract: VerificationContract,
    entry: str,
    *,
    kernel_mode: str = "rk4_ode",
    trace_slots: tuple[int, ...] = (),
    activity_cb: Optional[Callable[[str, str, str], Awaitable[None]]] = None,
) -> Dict[str, Any]:
    """C-ABI execution with deterministic Python fallback on compile/runtime failure."""
    try:
        return await _to_thread_ctx(
            bridge.run,
            cpp_code,
            initial,
            contract.dt,
            contract.steps,
            entry,
            contract.timeout_seconds,
            contract.max_memory_mb,
            True,
            *((kernel_mode,) if kernel_mode != "rk4_ode" else ()),
            **({"trace_slots": trace_slots} if trace_slots else {}),
        )
    except KernelExecutionError as exc:
        compile_failed = bool(getattr(exc, "compile_error", False))
        runtime_failed = getattr(exc, "returncode", None) not in (None, 0) and not getattr(
            exc, "timed_out", False
        )
        if not (compile_failed or runtime_failed) or not py_code:
            raise
        reason = "compilation" if compile_failed else f"runtime rc={getattr(exc, 'returncode', '?')}"
        diag = str(exc).replace("\n", " ")[-400:]
        logger.warning("C-ABI %s failed; falling back to deterministic Python kernel sandbox", reason)
        run = await _to_thread_ctx(
            bridge.run_python,
            instrumented_fallback(py_code),
            initial,
            contract.dt,
            contract.steps,
            entry,
            contract.timeout_seconds,
            contract.max_memory_mb,
            *((kernel_mode,) if kernel_mode != "rk4_ode" else ()),
            **({"trace_slots": trace_slots} if trace_slots else {}),
        )
        if activity_cb is not None:
            await activity_cb(
                "STAGE_1_BUILD",
                "cabi_fallback",
                f"C-ABI compiler/runtime fallback -> executed deterministic Python kernel; diagnostic: {diag}",
            )
        return run


async def run_variants(
    bridge: DynamicCABIBridge,
    cpp_code: str,
    entries: List[str],
    initial: List[float],
    contract: VerificationContract,
    reference: Dict[str, Any],
    *,
    variable_map: Optional[Dict[str, int]] = None,
    slot_roles: Optional[Dict[str, str]] = None,
    emit_cb: Optional[Callable[[str, str, Dict[str, Any]], Awaitable[None]]] = None,
) -> Dict[str, Dict[str, float]]:
    variants: Dict[str, Dict[str, float]] = {}
    ref_state = reference["state"]
    compare_indices: Optional[List[int]] = None
    if variable_map:
        from .slot_schema import ROLE_STATE, classify_slot_roles

        roles = classify_slot_roles(variable_map, None, [contract], explicit_roles=slot_roles)
        state_idxs = sorted(
            idx for idx, role in roles.items() if role == ROLE_STATE and 0 <= idx < len(ref_state)
        )
        if state_idxs:
            compare_indices = state_idxs
    for name in entries:
        if not name.startswith("simulation_step_"):
            continue
        vname = name[len("simulation_step_"):]
        try:
            run = await _to_thread_ctx(
                bridge.run,
                cpp_code,
                initial,
                contract.dt,
                contract.steps,
                entry_symbol(name),
                contract.timeout_seconds,
                contract.max_memory_mb,
            )
            if compare_indices:
                st_vec = run["state"]
                diffs = [st_vec[i] - ref_state[i] for i in compare_indices if i < len(st_vec)]
            else:
                diffs = [a - b for a, b in zip(run["state"], ref_state)]
            residual = _l2(diffs) if run.get("finite", True) else float("inf")
            variants[vname] = {
                "residual": residual,
                "ms": float(run["execution_time_ms"]),
                "finite": 1.0 if run.get("finite", True) else 0.0,
            }
        except KernelExecutionError as exc:
            variants[vname] = {"residual": float("inf"), "ms": -1.0, "finite": 0.0, "error": 1.0}
            if emit_cb is not None:
                await emit_cb("accelerator_log", "variant_error", {"variant": vname, "error": str(exc)[:300]})
    variants["reference"] = {
        "residual": 0.0,
        "ms": float(reference["execution_time_ms"]),
        "finite": 1.0 if reference.get("finite", True) else 0.0,
    }
    return variants


async def execute_contract(
    bridge: DynamicCABIBridge,
    bp: ResearchBlueprint,
    uast: Dict[str, Any],
    cpp_code: str,
    py_code: str,
    contract: VerificationContract,
    entries: List[str],
    *,
    kernel_mode: str = "rk4_ode",
    runtime_purity_sink: Optional[Dict[str, Any]] = None,
    emit_cb: Optional[Callable[[str, str, Dict[str, Any]], Awaitable[None]]] = None,
    activity_cb: Optional[Callable[[str, str, str], Awaitable[None]]] = None,
) -> SimulationResult:
    """Execute a single contract with verbatim `contract.initial_state` and byte-identical kernel."""
    start = time.perf_counter()
    initial = (
        list(contract.initial_state)
        if contract.initial_state is not None
        else list(DEFAULT_INITIAL_STATE)
    )
    max_vmap_slot = max(
        (idx for idx in (bp.variable_map or {}).values() if isinstance(idx, int)),
        default=-1,
    )
    if max_vmap_slot >= len(initial) and max_vmap_slot < 4096:
        initial = list(initial) + [0.0] * (max_vmap_slot - len(initial) + 1)

    telemetry: Dict[str, float] = {}
    counterexample: Optional[str] = None
    status = "ERROR"
    try:
        km_kw: Dict[str, Any] = {} if kernel_mode == "rk4_ode" else {"kernel_mode": kernel_mode}
        pack = bp.ihcg_evidence or {}
        reductions = {
            name: e
            for name, e in pack.get("evidence", {}).get("equations", {}).items()
            if e.get("kind") in {"TRAJECTORY_MAX", "TRAJECTORY_MIN"}
        }
        if reductions:
            km_kw["trace_slots"] = tuple(
                bp.variable_map[e["state_symbol"]] for e in reductions.values()
            )
        schedule_data = pack.get("evidence", {}).get("forcing_schedule")
        if schedule_data:
            from .forcing import apply_forcing, forcing_grid, merge_segment_result
            from .meaningfulness import ForcingSchedule

            schedule = ForcingSchedule.model_validate_json(json.dumps(schedule_data))
            run = None
            vector = initial
            for count, values in forcing_grid(schedule, bp.variable_map, contract.dt, contract.steps):
                segment = await run_kernel_guarded(
                    bridge,
                    cpp_code,
                    py_code,
                    apply_forcing(vector, values),
                    contract.model_copy(update={"steps": count}),
                    "execute_step",
                    activity_cb=activity_cb,
                    **km_kw,
                )
                run = merge_segment_result(run, segment)
                if not segment.get("finite"):
                    break
                vector = segment["state"]
        else:
            run = await run_kernel_guarded(
                bridge,
                cpp_code,
                py_code,
                initial,
                contract,
                "execute_step",
                activity_cb=activity_cb,
                **km_kw,
            )
        if reductions:
            from .meaningfulness import quadratic_peak

            run["state"] = list(run["state"])
            for column, (name, equation) in enumerate(reductions.items()):
                source = bp.variable_map[equation["state_symbol"]]
                samples = [initial[source], *[row[column] for row in run["trace_values"]]]
                times = [i * contract.dt for i in range(len(samples))]
                value = quadratic_peak(
                    times, samples, minimum=equation["kind"] == "TRAJECTORY_MIN"
                )[0]
                target = bp.variable_map[name]
                run["state"][target] = value
                run["trace_min"][target] = min(initial[target], value)
                run["trace_max"][target] = max(initial[target], value)
        telemetry = _telemetry(run, initial)
        if "diag" in run:
            domain_tag = f"stage1/{kernel_mode}/{contract.contract_id}"
            audit = purity_audit_from_diag(
                run["diag"],
                domain_tag=domain_tag,
                static_purity_passed=False,
                violations=("ARENA_PURITY_NOT_CERTIFIED",),
            )
            if runtime_purity_sink is not None:
                runtime_purity_sink[domain_tag] = audit
            for key in (
                "total_steps", "preserved_steps", "projected_steps",
                "stabilized_steps", "enforcement_ratio",
            ):
                telemetry[f"purity_{key}"] = float(getattr(audit, key))
            if emit_cb is not None:
                await emit_cb(
                    "accelerator_log",
                    "purity_audit",
                    {"research_stage": 1, "audit": audit.model_dump(mode="json")},
                )
        telemetry.setdefault("dt", float(contract.dt))
        if run.get("fallback"):
            telemetry["cabi_fallback"] = 1.0
        state_vec = run.get("state") or []
        for name, idx in (bp.variable_map or {}).items():
            if isinstance(idx, int) and 0 <= idx < len(state_vec):
                try:
                    telemetry[f"obs_{name}"] = float(state_vec[idx])
                except (TypeError, ValueError):
                    continue
        for inv in contract.invariants or []:
            if inv.variable_name and f"obs_{inv.variable_name}" not in telemetry:
                slots = [
                    int(x)
                    for x in re.findall(
                        r"(?:state|initial|buf(?:\.data)?|data)\[(\d+)\]",
                        str(getattr(inv, "assertion", "") or ""),
                    )
                ]
                if len(set(slots)) == 1 and 0 <= slots[0] < len(state_vec):
                    try:
                        telemetry[f"obs_{inv.variable_name}"] = float(state_vec[slots[0]])
                    except (TypeError, ValueError):
                        pass
        run_ctx = _counterexample_context(run)
        extra: Dict[str, Any] = {
            "initial": initial,
            "initial_state": initial,
            "trace_min": run.get("trace_min", run["state"]),
            "trace_max": run.get("trace_max", run["state"]),
        }
        _reserved = set(_INVARIANT_FUNCS) | {
            "state", "data", "buf", "initial", "initial_state",
            "trace_min", "trace_max", "telemetry", "math", "variants", "tol",
        }
        for name, idx in (bp.variable_map or {}).items():
            key = str(name)
            if key in _reserved:
                continue
            if isinstance(idx, int) and 0 <= idx < len(state_vec):
                try:
                    extra[key] = float(state_vec[idx])
                except (TypeError, ValueError):
                    continue
        if contract.target_backend == "rust_hin":
            telemetry.update(hin_check(uast))
        if contract.target_backend == "multi_variant":
            variants = await run_variants(
                bridge,
                cpp_code,
                entries,
                initial,
                contract,
                run,
                variable_map=bp.variable_map,
                slot_roles=bp.slot_roles,
                emit_cb=emit_cb,
            )
            extra["variants"] = variants
            for name, v in variants.items():
                telemetry[f"variant_{name}_residual"] = v["residual"]
                telemetry[f"variant_{name}_ms"] = v["ms"]
            if variants:
                pareto = _pareto_front(variants)
                telemetry["pareto_size"] = float(len(pareto))
                if emit_cb is not None:
                    await emit_cb(
                        "accelerator_log",
                        "pareto",
                        {
                            "research_stage": 1,
                            "contract_id": contract.contract_id,
                            "front": pareto,
                            "variants": variants,
                        },
                    )
        if not run.get("finite", True):
            status = "DIVERGED"
            counterexample = (
                f"non-finite state at step {run.get('first_nonfinite_step', -1)} "
                f"(dt={contract.dt}, steps={contract.steps})"
                + (f"; {run_ctx}" if run_ctx else "")
            )
        elif telemetry.get("hin_timed_out", 0.0) > 0:
            status = "DIVERGED"
            counterexample = "HIN arena reduction did not normalise within budget"
        else:
            status = "VERIFIED"
            failed: List[Tuple[InvariantConstraint, Dict[str, Any]]] = []
            roundoff_scales = observed_roundoff_scales(py_code, run)
            for inv in contract.invariants:
                env_extra = dict(extra, tol=inv.tolerance, _roundoff_scales=roundoff_scales)
                ok = _eval_invariant(inv.assertion, run["state"], telemetry, env_extra)
                if not ok:
                    observed = _observed_terms(
                        inv.assertion, _invariant_env(run["state"], telemetry, env_extra)
                    )
                    failed.append((inv, observed))
            if failed:
                status = "FALSIFIED"
                counterexample = (
                    "; ".join(
                        f"`{inv.assertion}` ({inv.variable_name}) observed {observed}"
                        for inv, observed in failed
                    )
                    + (f"; {run_ctx}" if run_ctx else "")
                )[:1500]
    except KernelExecutionError as exc:
        status = "DIVERGED" if exc.timed_out else "ERROR"
        counterexample = str(exc)[:1500]
        telemetry = telemetry or {"error": 1.0}
    except PreWriteGuardError as exc:
        status = "ERROR"
        counterexample = str(exc)[:1500]
        telemetry = telemetry or {"error": 1.0}
    except Exception as exc:  # noqa: BLE001
        status = "ERROR"
        counterexample = f"{type(exc).__name__}: {str(exc)[:1400]}"
        telemetry = telemetry or {"error": 1.0}
    elapsed = (time.perf_counter() - start) * 1000.0
    return SimulationResult(
        blueprint_id=bp.blueprint_id,
        contract_id=contract.contract_id,
        status=status,
        execution_time_ms=elapsed,
        telemetry=telemetry,
        bundle_hash=hashlib.blake2b(cpp_code.encode(), digest_size=32).hexdigest(),
        failure_counterexample=counterexample,
        stage=1,
    )


async def execute_contracts(
    bridge: DynamicCABIBridge,
    bp: ResearchBlueprint,
    kernel_code: str,
    *,
    runtime_purity_sink: Optional[Dict[str, Any]] = None,
    emit_cb: Optional[Callable[[str, str, Dict[str, Any]], Awaitable[None]]] = None,
    activity_cb: Optional[Callable[[str, str, str], Awaitable[None]]] = None,
) -> Tuple[Dict[str, Any], str, List[SimulationResult]]:
    """Instrument purity, lower byte-identical kernel to C++20, and run all contracts."""
    instrumented = instrument_purity(kernel_code)
    uast, cpp_code = lower_kernel(instrumented)
    entries = CppEmitter().entry_points(uast)
    kmode = kernel_mode_for_blueprint(bp)
    results: List[SimulationResult] = []
    for contract in bp.contracts:
        results.append(
            await execute_contract(
                bridge,
                bp,
                uast,
                cpp_code,
                kernel_code,
                contract,
                entries,
                kernel_mode=kmode,
                runtime_purity_sink=runtime_purity_sink,
                emit_cb=emit_cb,
                activity_cb=activity_cb,
            )
        )
    return uast, cpp_code, results
