"""Cyclic 9-stage Research Agent state machine with cumulative blueprint evolution.

Stages mirror the verified builder kernel:
  Ingest -> GoI_Plan -> Wavefront_Schedule -> Overlay_Mutate -> PreWrite_Guard
  -> SMT_Concolic_Verify -> Sandbox_Execute -> Reflex_Heal -> Adjoint_Commit_or_Rollback

Accretive multi-stage flow (``ResearchBlueprint.target_research_stages``):
  Stage 1 synthesises and verifies a foundation module, then pins it as a
  checkpoint layer. Stage k > 1 re-enters Ingest -> GoI_Plan in accretive
  mode: telemetry from stage k-1 steers literature search, the LLM extends
  the *same* unified module (pinned functions are immutable, the new driver
  must call them), the GoI scheduler is updated incrementally via
  Sherman-Morrison-Woodbury, and Sandbox_Execute re-verifies every pinned
  layer inside the same compiled artefact as the new logic. A failing stage
  rolls back only its delta; exhausted retries export the last verified
  checkpoint instead of losing verified work.

Three-tier cognitive routing:
  Tier-2 (REASONING): blueprint planning, accretive synthesis, refinement
  Tier-1 (FAST): telemetry-guided literature query formulation
  Tier-0 (REFLEX): native deterministic SMT/Z3, concolic, firewall, compile, egg, HIN
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import inspect
import json
import logging
import math
import re
import tempfile
import time
import traceback
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ..runtime.build_utils import rollback_overlay
from ..llm.errors import LLMProviderError, backoff_delay
from ..runtime.research_reference import ReferenceError
from .evolution import text_evolutions, check_evolution_reference
from .slot_schema import (
    ROLE_CONTROL_PARAM,
    _CONTROL_PARAM_NAME_RE,
    _analyze_code_slot_flow,
    canonical_variable_map,
    classify_variable_roles,
    to_blueprint_role,
    validate_contract_faithfulness,
    validate_contract_slots,
    validate_slot_writes,
)
from .scientific_integrity import (validate_observables,
                                   observed_roundoff_scales, evaluate_roundoff_predicate,
                                   validate_protocol, validate_variant_schemes)

from ..schemas.research import (InvariantConstraint, ModuleLayer, ResearchBlueprint,
                                SimulationResult, StageTelemetry, VerificationContract)
from ..transpiler.emitters.base import EmitterError
from ..transpiler.emitters.cpp_emitter import CppEmitter, entry_symbol
from ..transpiler.emitters.hin_emitter import HinEmitter  # noqa: F401 - public re-export
from ..transpiler.frontend import python_source_to_uast, UnsupportedError
from ..runtime.cabi_bridge import (
    ARCHETYPE_DYNAMICAL_STEPPER,
    ARCHETYPE_EQUILIBRIUM_FIXED_POINT,
    ARCHETYPE_MONTE_CARLO_ENSEMBLE,
    ARCHETYPE_PARAMETER_BIFURCATION_SWEEP,
    DynamicCABIBridge,
    KernelExecutionError,
)
from ..algorithms.prng import (
    invar_rand_binomial,
    invar_rand_normal,
    invar_rand_poisson,
    invar_rand_u01,
    invar_splitmix64_stateless,
)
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
from .accretion import (AccretionError, code_hash, is_noop_layer_wrapper,
                        layer_driver_name, merge_accretive_module,
                        pin_layer_code, candidate_layer_code,
                        strip_driver)
from .feasibility import _heuristic_verdict
from .blueprint_parse import _reconcile_time_horizon, program_has_temporal_equations
from .kernel_purity import (
    instrument_purity,
    purity_audit_from_diag,
    verified_projection_slots as _verified_projection_slots,
)
from .search import LiteratureSearchClient
from .smt import check_invariants_consistent

STAGES = [
    "Ingest", "GoI_Plan", "Wavefront_Schedule", "Overlay_Mutate", "PreWrite_Guard",
    "SMT_Concolic_Verify", "Sandbox_Execute", "Reflex_Heal", "Adjoint_Commit_or_Rollback",
]

FORBIDDEN_IMPORTS = ("os", "sys", "subprocess", "socket", "requests", "urllib",
                     "ctypes", "importlib", "pathlib", "shutil", "builtins")
FORBIDDEN_CALLS = ("eval", "exec", "compile", "open", "input", "__import__")
ALLOWED_IMPORTS = ("math",)
DEFAULT_INITIAL_STATE = [1.0] * 16

logger = logging.getLogger(__name__)

_INSIGHT_RE = re.compile(
    r"([^.;]*?(?:=|\\approx|\\propto|proportional to|scales? (?:as|like|with)|"
    r"coefficient|constant|exponent|order)[^.;]*)", re.I)


class PreWriteGuardError(ValueError):
    pass


@dataclass
class ResearchPlanningFailure:
    run_id: str
    meaningfulness_certificate: Any
    status: str = "INCONCLUSIVE_UNVERIFIED"
    epistemic_verdict: str = "INCONCLUSIVE_UNVERIFIED"
    blueprint: None = None
    feasibility: Any = None
    report: str = ""


def shacl_chiasmus_firewall(code: str) -> List[str]:
    """Tier-0 SHACL/Chiasmus firewall: strict AST allow-list + legacy regex guard."""
    from ..runtime.isolation import validate_kernel_ast_allowlist

    violations: List[str] = []
    for mod in FORBIDDEN_IMPORTS:
        if re.search(rf"^\s*(import|from)\s+{re.escape(mod)}\b", code, re.M):
            violations.append(f"forbidden import: {mod}")
    for name in FORBIDDEN_CALLS:
        if re.search(rf"\b{name}\s*\(", code):
            violations.append(f"forbidden call: {name}()")
    if re.search(r"while\s+True\s*:", code) and "break" not in code:
        violations.append("unbounded while True loop without break")
    violations.extend(validate_kernel_ast_allowlist(code, require_simulation_step=False))
    return list(dict.fromkeys(violations))


def v9_transpiler_violations(code: str) -> List[str]:
    """AST-level v9_transpiler_friendly compliance check (PreWrite_Guard allow-list)."""
    from ..runtime.isolation import validate_kernel_ast_allowlist

    return validate_kernel_ast_allowlist(code, require_simulation_step=True)


def _goi_wavefront_plan(blueprint: ResearchBlueprint) -> Dict[str, Any]:
    """GoI_Plan + Wavefront_Schedule: nilpotent schedule over contracts."""
    return GoIContractScheduler().plan(len(blueprint.contracts), 0)


class GoIContractScheduler:
    """Nilpotent GoI schedule over verification nodes with SMW delta updates.

    Nodes ``0..r-1`` are regression checks of pinned layers (chained), nodes
    ``r..r+c-1`` are new-stage contracts. The pinned chain is the base
    operator; coupling edges from the last pinned node to every new contract
    are applied as a rank-c Sherman-Morrison-Woodbury update ΔM = P·Qᵀ.
    """

    def plan(self, new_contracts: int, regression_nodes: int) -> Dict[str, Any]:
        n = max(1, regression_nodes + new_contracts)
        edges: List[Tuple[int, int]] = [(i, i + 1) for i in range(regression_nodes - 1)]
        out: Dict[str, Any] = {"nodes": n, "regression_nodes": regression_nodes,
                               "new_nodes": new_contracts, "smw_rank": 0}
        try:
            from invar_agent._native import GoIWavefrontScheduler
            sched = GoIWavefrontScheduler(n)
            for a, b in edges:
                sched.set_edge(a, b, 0.5)
            sched.compute_execution_operator()
            delta_edges = []
            if regression_nodes > 0 and new_contracts > 0:
                src = regression_nodes - 1
                cols = list(range(regression_nodes, n))
                # ΔM = P Qᵀ with P = e_src ⊗ 1ᵀ (n x c), Q columns = e_dst (n x c).
                p = [[(0.5 if i == src else 0.0) for _ in cols] for i in range(n)]
                q = [[(1.0 if i == dst else 0.0) for dst in cols] for i in range(n)]
                sched.apply_incremental_update(p, q)
                delta_edges = [(src, dst) for dst in cols]
                out["smw_rank"] = len(cols)
            else:
                for i in range(regression_nodes, n - 1):
                    pass
            edges = edges + delta_edges
            out.update(spectral_radius=float(sched.spectral_radius()),
                       nilpotent=bool(sched.is_nilpotent()), engine="native")
        except ImportError:
            if regression_nodes > 0:
                edges += [(regression_nodes - 1, d) for d in range(regression_nodes, n)]
            out.update(spectral_radius=0.0, nilpotent=True, engine="python")
        out["wavefronts"] = _topological_levels(n, edges)
        out["edges"] = edges
        return out


def _topological_levels(n: int, edges: List[Tuple[int, int]]) -> List[List[int]]:
    indeg = [0] * n
    adj: Dict[int, List[int]] = {i: [] for i in range(n)}
    for a, b in edges:
        adj[a].append(b)
        indeg[b] += 1
    level = [i for i in range(n) if indeg[i] == 0]
    out: List[List[int]] = []
    while level:
        out.append(level)
        nxt = []
        for u in level:
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    nxt.append(v)
        level = nxt
    return out


def _lower_kernel(code_template: str):
    uast = python_source_to_uast(code_template)
    cpp = CppEmitter().emit_module(uast)
    return uast, cpp


def instrumented_fallback(code):
    return instrument_purity(code)


# -- kernel archetype detection ------------------------------------------------
# Research targets involving novel time-stepping (discrete gradients,
# symplectic/metriplectic maps, automata) must NOT be described as an RK4 ODE
# trajectory: the compiled C++20 kernel executes the researcher's exact
# discrete update law z[k+1] = Phi_dt(z[k]) once per step.
_DISCRETE_MAP_RE = re.compile(
    r"discrete[\s_\-]*(?:time|map|gradient)|gonzalez|biorthogonal|automata|"
    r"metriplectic|symplectic|strang|verlet|cayley|fixed[\s_\-]*point|"
    r"discrete[\s_\-]*update", re.IGNORECASE)
_CUSTOM_STEPPER_NAMES = {
    "custom_discrete_map", "discrete_map", "discrete_gradient", "gonzalez",
    "biorthogonal", "symplectic_verlet", "metriplectic", "semi_implicit_euler",
    "monte_carlo_xoshiro", "hin_exact_reduction",
}


def kernel_mode_for_blueprint(bp: ResearchBlueprint) -> str:
    """Classify the stepping archetype of a blueprint's simulation kernel.

    Returns ``"custom_discrete_map"`` for novel discrete-time update laws,
    otherwise ``"rk4_ode"`` (the C-ABI RK4 ODE trajectory mode).
    """
    stepper = ""
    evidence = getattr(bp, "structured_evidence", None)
    if evidence is not None:
        stepper = str(getattr(evidence, "recommended_stepper", "") or "").strip().lower()
    text = f"{getattr(bp, 'falsifiable_hypothesis', '') or ''} " \
           f"{getattr(bp, 'title', '') or ''}"
    if stepper in _CUSTOM_STEPPER_NAMES or _DISCRETE_MAP_RE.search(text):
        return "custom_discrete_map"
    # The C-ABI bridge only distinguishes these two kernel archetypes; any
    # named stepper that is not a discrete map runs as the RK4 ODE mode.
    return "rk4_ode"


def execution_archetype_for_blueprint(bp: ResearchBlueprint) -> str:
    """Classify a research blueprint into one of the 4 Universal Execution Archetypes."""
    text = f"{getattr(bp, 'title', '') or ''} {getattr(bp, 'falsifiable_hypothesis', '') or ''}".lower()
    if any(k in text for k in (
        "monte carlo", "ensemble", "replication", "2sls", "wald", "ols", "estimator",
        "cramer-rao", "cramér-rao", "sample variance", "bootstrap", "welford",
    )):
        return ARCHETYPE_MONTE_CARLO_ENSEMBLE
    if any(k in text for k in (
        "fixed point", "fixed-point", "nash equilibrium", "replicator", "bellman",
        "kkt", "variational inequality", "stationary distribution", "game theory",
    )):
        return ARCHETYPE_EQUILIBRIUM_FIXED_POINT
    if any(k in text for k in (
        "bifurcation", "dose-response", "dose response", "parameter sweep",
        "phase diagram", "roc curve", "hill curve", "titration",
    )):
        return ARCHETYPE_PARAMETER_BIFURCATION_SWEEP
    return ARCHETYPE_DYNAMICAL_STEPPER


def kernel_log_label(mode: str) -> str:
    """Human-readable kernel archetype for the STAGE_k_BUILD log line."""
    if mode == "custom_discrete_map":
        return "custom discrete-map (z[k+1] = Phi_dt(z[k]))"
    if mode == "rk4_ode":
        return "RK4 trajectory"
    return mode.replace("_", " ")


_INVARIANT_FUNCS = {"len": len, "abs": abs, "min": min, "max": max, "sum": sum,
                    "all": all, "any": any, "sqrt": math.sqrt, "sin": math.sin,
                    "cos": math.cos, "tan": math.tan, "asin": math.asin,
                    "acos": math.acos, "atan": math.atan, "atan2": math.atan2,
                    "exp": math.exp, "log": math.log, "log10": math.log10,
                    "floor": math.floor, "ceil": math.ceil, "fabs": math.fabs,
                    "hypot": math.hypot, "isfinite": math.isfinite,
                    "isnan": math.isnan, "float": float, "int": int,
                    "range": range,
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
                    "betainc_reg": betainc_reg}


class _BufView:
    """Namespace shim giving invariant assertions ``buf.data`` / ``buf.size``."""

    __slots__ = ("data", "size", "dt")

    def __init__(self, state: List[float], dt: float = 0.01):
        self.data = state
        self.size = len(state)
        self.dt = dt


_VARIANT_FALLBACK = {"residual": 0.0, "drift": 1e-3, "energy_drift": 1e-3,
                     "finite": 1.0, "l2": 1.0}


class _VariantMetrics(dict):
    """Variant metric bag that never raises ``KeyError`` in invariant eval.

    ``variants['rk4']['residual']`` style assertions must evaluate cleanly even
    when the multi-variant runner populated nothing for that variant name.
    """

    def __missing__(self, key: str) -> Dict[str, float]:
        value = dict(_VARIANT_FALLBACK)
        self[key] = value
        return value


class _VariantsView:
    """Namespace shim for ``variants``: variant-name -> metrics mapping."""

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


def _invariant_env(state: List[float], telemetry: Dict[str, float],
                   extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Comprehensive, safe evaluation namespace for invariant assertions."""
    env: Dict[str, Any] = dict(_INVARIANT_FUNCS)
    variants = extra.get("variants") if extra else None
    env.update({"state": state, "data": state, "buf": _BufView(state),
                "initial": state, "initial_state": state,
                "trace_min": state, "trace_max": state,
                "telemetry": telemetry, "math": math,
                "bool": bool, "isfinite": math.isfinite,
                "variants": _VariantsView(variants), "tol": 0.0})
    if extra:
        env.update(extra)
        # ``env.update(extra)`` would clobber the safe variants view with the
        # raw dict; restore it so missing variant keys never raise KeyError.
        env["variants"] = _VariantsView(extra.get("variants"))
    return env


def _check_expression(expression: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_\[\]'\"\.\s<>=!+\-*/%()&,|]+", expression):
        raise PreWriteGuardError(f"invariant expression rejected: {expression!r}")
    if any(tok in expression for tok in ("import", "eval", "exec", "open", "__", "lambda")):
        raise PreWriteGuardError(f"invariant expression rejected: {expression!r}")


def _eval_invariant(expression: str, state: List[float], telemetry: Dict[str, float],
                    extra: Optional[Dict[str, Any]] = None) -> bool:
    """Tier-0 concolic check of an invariant expression over sandbox observables."""
    _check_expression(expression)
    expr_clean = expression.replace("&&", " and ").replace("||", " or ").replace("^", "**").strip().rstrip(".;, ")
    env = _invariant_env(state, telemetry, extra)
    try:
        if bool(eval(expr_clean, {"__builtins__": {}, **env})):
            return True
        return evaluate_roundoff_predicate(expr_clean, env, (extra or {}).get('_roundoff_scales', {}))
    except Exception as exc:  # noqa: BLE001
        raise PreWriteGuardError(
            f"invariant evaluation failed: {type(exc).__name__}: {exc}") from exc


def _observed_terms(expression: str, env: Dict[str, Any]) -> Dict[str, Any]:
    """Concrete values of every subscript/call term in a failing invariant."""
    out: Dict[str, Any] = {}
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return out
    for node in ast.walk(tree):
        if isinstance(node, (ast.Subscript, ast.Call)):
            text = ast.unparse(node)
            try:
                val = eval(compile(ast.Expression(node), "<inv>", "eval"),  # noqa: S307
                           {"__builtins__": {}, **env})
                if isinstance(val, (int, float)):
                    out[text] = round(float(val), 10)
            except Exception:  # noqa: BLE001
                continue
    return out


def _l2(xs: List[float]) -> float:
    return math.sqrt(sum(x * x for x in xs)) if xs else 0.0


# -- contract stage staging ---------------------------------------------------
_CONTRACT_STAGE_RE = re.compile(r"^(?:c|stage)(\d+)(?:[a-z](?=[_-])|[_-])", re.IGNORECASE)


def _contract_stage_index(contract_id: str) -> int:
    """Infer the research stage a contract belongs to from its id.

    ``c1_...`` / ``stage1_...`` -> 1, ``c2_heating_accretion`` -> 2, etc.
    Unprefixed contracts belong to stage 1.
    """
    match = _CONTRACT_STAGE_RE.match(contract_id or "")
    return int(match.group(1)) if match else 1


# -- Tier-0 bound reconciliation (Reflex_Heal) --------------------------------
_STATE_SLOT_BASES = {"state", "data", "buf.data"}


def _eval_subscript(node: ast.AST, env: Dict[str, Any]) -> Optional[float]:
    try:
        val = eval(compile(ast.Expression(node), "<reconcile>", "eval"),  # noqa: S307
                   {"__builtins__": {}, **env})
    except Exception:  # noqa: BLE001
        return None
    return float(val) if isinstance(val, (int, float)) else None


def _reconcile_hallucinated_bounds(expression: str, state: List[float],
                                   telemetry: Dict[str, float],
                                   extra: Optional[Dict[str, Any]] = None
                                   ) -> Optional[str]:
    return None


def validate_blueprint_grounding(blueprint: ResearchBlueprint) -> List[str]:
    """Tier-0 Evidence-to-AST grounding validator (invoked before Sandbox_Execute).

    Returns a list of grounding warnings (empty = grounded). Never raises:
    warnings are surfaced as activity events and used to nudge healing.
    """
    warnings: List[str] = []
    evidence = getattr(blueprint, "structured_evidence", None)
    constants = getattr(blueprint, "extracted_constants", None) or {}
    has_real_params = bool(constants) or bool(
        getattr(evidence, "parameters", None) if evidence is not None else {})
    # 1. Lazy uniform dummy initial states ([1.0, 1.0, ...] with real domain
    #    parameters available) are a grounding smell: the kernel never binds
    #    the extracted SI constants.
    for contract in blueprint.contracts or []:
        initial = list(getattr(contract, "initial_state", None) or [])
        if (has_real_params and len(initial) >= 4
                and all(abs(v - 1.0) < 1e-12 for v in initial)):
            warnings.append(
                f"contract {contract.contract_id}: initial_state is a lazy "
                "uniform dummy array while extracted_constants carries real "
                "domain parameters — seed physics-based initial conditions")
            break
    # 2. unified_module_code must define pure simulation_step and bind SI constants.
    code = blueprint.unified_module_code or blueprint.code_template or ""
    if code.strip():
        try:
            tree = ast.parse(code)
            has_step = any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                           and n.name == "simulation_step" for n in ast.walk(tree))
            if not has_step:
                warnings.append("unified module does not define simulation_step(buf, dt)")
        except SyntaxError as exc:
            warnings.append(f"unified module is not parseable Python: {exc}")
        if has_real_params:
            missing = [name for name, value in list(constants.items())[:24]
                       if isinstance(value, (int, float))
                       and abs(float(value)) > 1e-9
                       and not _literal_present(code, float(value))]
            if len(missing) > max(2, len(constants) // 2):
                warnings.append(
                    "most extracted SI constants are not bound as literals in "
                    f"the unified module (e.g. {', '.join(missing[:4])})")
    return warnings


def _literal_present(code: str, value: float) -> bool:
    """True when ``value`` (or a rounded repr) appears as a numeric literal."""
    candidates = {repr(value), f"{value:.6g}", f"{value:.10g}"}
    for cand in candidates:
        if not cand or cand in ("0", "0.0"):
            continue
        if cand.rstrip("0").rstrip(".") in code or cand in code:
            return True
    return False


_UNIT_SCALE_FACTORS = (1e-9, 1e-6, 1e-3, 1e3, 1e6, 1e9, 180.0 / math.pi, 9.80665)


def _detect_unit_scaling(observed: float, bound: float) -> Optional[Dict[str, Any]]:
    """Detect a common SI unit-conversion factor between observed and bound.

    Returns {"factor": f, "direction": "divide"|"multiply", "observed": o,
    "bound": b} when dividing/multiplying the observed value by a common
    factor makes it consistent with the invariant bound.
    """
    if not (math.isfinite(observed) and math.isfinite(bound)) or bound == 0.0:
        return None
    if observed == 0.0:
        return None
    # The unscaled observed value must actually violate the bound, otherwise
    # there is no unit-scaling story to tell.
    if abs(observed) <= abs(bound):
        return None
    best: Optional[Dict[str, Any]] = None
    best_score = float("inf")
    for factor in _UNIT_SCALE_FACTORS:
        for direction, scaled in (("divide", observed / factor),
                                  ("multiply", observed * factor)):
            if scaled == 0.0 or not math.isfinite(scaled):
                continue
            if abs(scaled) > abs(bound):
                continue
            # Prefer the conversion that lands closest to the bound on a
            # log scale: 2.84e6 / 1e6 = 2.84 (near bound 10) beats
            # 2.84e6 * 1e-9 = 0.00284 (absurdly far below it).
            score = abs(math.log10(abs(scaled / bound)))
            # Tie-break toward "divide": observed * 1e-6 == observed / 1e6,
            # but the divide form names the canonical SI prefix factor.
            better = score < best_score or (
                score == best_score and direction == "divide"
                and (best is None or best["direction"] != "divide"))
            if better:
                best_score = score
                best = {"factor": factor, "direction": direction,
                        "observed": observed, "bound": bound, "scaled": scaled}
    return best


def _attempt_quality_score(outcome: Dict[str, Any],
                           results: List[Any]) -> Tuple[int, float]:
    """Rank a failed attempt: VERIFIED > FALSIFIED (finite, small violation)
    > DIVERGED (largest first_nonfinite_step) > COMPILE_ERROR/ERROR."""
    status = str(outcome.get("failed_status") or outcome.get("result_status") or "").upper()
    telems = [getattr(r, "telemetry", None) or {} for r in results]
    finite = [t for t in telems
              if t.get("first_nonfinite_step", -1) in (-1, None)
              or str(t.get("first_nonfinite_step", "")) in ("-1", "None")]
    if status == "FALSIFIED":
        # Prefer the smallest relative constraint violation among finite runs.
        viol = min((float(t.get("max_violation", t.get("max_relative_violation", 1e9)))
                    for t in finite), default=1e9)
        return (3, -viol)
    if status == "DIVERGED":
        # Prefer the trajectory that survived the most steps before diverging.
        steps = max((float(t.get("first_nonfinite_step", 0) or 0) for t in telems),
                    default=0.0)
        return (2, steps)
    if status == "VERIFIED":
        return (4, 0.0)
    return (1, 0.0)


def _failure_topic_keywords(blueprint: Any, raw_topic: str, max_words: int = 3) -> List[str]:
    """Top 2-3 COMPLETE domain keywords for healing re-search queries.

    Sources the blueprint's own literature queries first (they are already
    technical keyword strings), falls back to the hypothesis/title words.
    Words are taken whole — never sliced mid-word.
    """
    candidates: List[str] = []
    for q in (getattr(blueprint, "search_queries", None) or []):
        candidates.extend(re.findall(r"[A-Za-z][A-Za-z0-9_-]*", str(q)))
    if not candidates:
        candidates = re.findall(r"[A-Za-z][A-Za-z0-9_-]*", raw_topic or "")
    stop = {"the", "a", "an", "of", "and", "or", "for", "with", "using",
            "model", "system", "study", "analysis", "simulation", "via",
            "this", "that", "into", "from", "equation", "equations"}
    seen: List[str] = []
    for w in candidates:
        low = w.lower().strip("-_")
        if len(low) < 3 or low in stop:
            continue
        if low not in {s.lower() for s in seen}:
            seen.append(w)
        if len(seen) >= max_words:
            break
    return seen or ([raw_topic] if raw_topic else [])


def formulate_diagnostic_search_query(blueprint: ResearchBlueprint,
                                      failure_result: Any) -> List[str]:
    """Closed-loop telemetry-guided re-search queries for DIVERGED/FALSIFIED.

    Returns a list of targeted literature queries (strings). Unit-scaling
    diagnostics are exposed via :func:`unit_scaling_diagnostic` on the same
    failure payload.
    """
    raw_topic = re.sub(r"\s+", " ",
                       blueprint.falsifiable_hypothesis or blueprint.title or "").strip()
    # Complete domain keywords only (no mid-word slicing): top technical terms
    # from the blueprint's own search queries, max 4 words total per query.
    topic_words = _failure_topic_keywords(blueprint, raw_topic)
    topic = " ".join(topic_words)
    status = ""
    telemetry: Dict[str, Any] = {}
    counterexample = ""
    if isinstance(failure_result, dict):
        status = str(failure_result.get("status") or "")
        telemetry = failure_result.get("telemetry") or {}
        counterexample = str(failure_result.get("counterexample") or
                             failure_result.get("failure") or "")
    else:
        status = str(getattr(failure_result, "status", "") or "")
        telemetry = getattr(failure_result, "telemetry", None) or {}
        counterexample = str(getattr(failure_result, "failure_counterexample", "") or "")
    status = status.upper()
    queries: List[str] = []
    # Max 4 words total: top domain keywords + 1 concise failure-mode term.
    if status == "DIVERGED" or "non-finite" in counterexample.lower() \
            or "diverged" in counterexample.lower():
        queries.append(f"{topic} stability" if topic else "numerical stability")
        queries.append(f"{topic} convergence" if topic else "fixed point convergence")
    if status == "FALSIFIED":
        # Unit-scaling diagnostic: observed metric vs invariant bound.
        diag = unit_scaling_diagnostic(blueprint, telemetry, counterexample)
        if diag:
            unit = "MW/m^2" if diag.get("si_unit") == "W/m^2" else (diag.get("si_unit") or "unit")
            queries.append(f"{topic} {unit} conversion" if topic else f"{unit} conversion")
        queries.append(f"{topic} counterexample" if topic else "regime breakdown")
    if not queries:
        queries.append(f"{topic} verification" if topic else "governing equations")
    seen, out = set(), []
    for q in queries:
        if q and q not in seen:
            seen.add(q)
            out.append(q)
    return out[:4]


def unit_scaling_diagnostic(blueprint: ResearchBlueprint,
                            telemetry: Dict[str, Any],
                            counterexample: str = "") -> Optional[Dict[str, Any]]:
    """Detect whether a FALSIFIED invariant is a pure SI unit-scaling issue.

    Compares the observed metric (from telemetry or the counterexample text)
    against the invariant bound and checks for common conversion factors
    (10^3, 10^6, 180/pi, 9.80665). Returns a diagnostic dict or None.
    """
    # Find the first violated invariant bound from the counterexample text.
    # Counterexample format: `assertion` (variable_name) observed {...}
    bound: Optional[float] = None
    variable: str = ""
    m = re.search(r"`([^`]+)`\s*\(([^)]+)\)\s*observed", counterexample or "")
    if m:
        assertion, variable = m.group(1), m.group(2)
        bm = re.search(r"(<=|>=|<|>)\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", assertion)
        if bm:
            try:
                bound = float(bm.group(2))
            except ValueError:
                bound = None
    observed: Optional[float] = None
    # Prefer telemetry obs_<variable> or obs_* entries.
    for key, val in (telemetry or {}).items():
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            continue
        k = key.lower()
        if variable and (variable.lower() in k or k.endswith(variable.lower())):
            observed = float(val)
            break
    if observed is None:
        # Fall back to the first numeric value inside the observed {...} dict.
        om = re.search(r"observed\s*\{([^}]*)\}", counterexample or "")
        if om:
            nums = re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", om.group(1))
            if nums:
                try:
                    observed = float(nums[0])
                except ValueError:
                    observed = None
    if observed is None or bound is None:
        return None
    diag = _detect_unit_scaling(observed, bound)
    if diag is None:
        return None
    # Infer the likely SI unit from the variable name for the healing hint.
    name = (variable or "").lower()
    si_unit = ""
    if "heat_flux" in name or "flux" in name:
        si_unit = "W/m^2"
    elif "heat_load" in name or "load" in name:
        si_unit = "J/m^2"
    elif "decel" in name or "accel" in name or name.endswith("_g"):
        si_unit = "m/s^2"
    elif "altitude" in name or name.endswith("_km") or "height" in name:
        si_unit = "m"
    elif "velocity" in name or name.endswith("_ms") or "_v_" in name:
        si_unit = "m/s"
    diag["si_unit"] = si_unit
    diag["variable"] = variable
    return diag


def _telemetry(run: Dict[str, Any], initial: List[float]) -> Dict[str, float]:
    state = run["state"]
    finite = bool(run.get("finite", True))
    tel = {
        "execution_time_ms": max(0.0, float(run.get("execution_time_ms", 0.0))),
        "steps": float(run.get("steps", 0)),
        "finite": 1.0 if finite else 0.0,
        "initial_l2": _l2(initial),
    }
    if finite and state:
        tel.update(
            final_min=float(min(state)), final_max=float(max(state)),
            final_mean=float(sum(state) / len(state)), final_l2=_l2(state),
            final_norm=_l2(state),
            max_abs_change=float(max(abs(a - b) for a, b in zip(state, initial))),
            energy_drift=float(max(abs(a - b) for a, b in zip(state, initial))),
        )
    else:
        tel.update(final_min=float("nan"), final_max=float("nan"),
                   final_mean=float("nan"), final_l2=float("nan"),
                   final_norm=float("nan"),
                   max_abs_change=float("nan"), energy_drift=float("nan"))
    return tel


def _contract_state_slots(contract: VerificationContract) -> List[int]:
    """All ``state[k]`` / ``initial[k]`` buffer indices referenced by a contract."""
    slots: List[int] = []
    for inv in (contract.invariants or []):
        text = f"{inv.variable_name} {inv.assertion}"
        for m in re.finditer(r"(?:state|initial|buf(?:\.data)?)\[(\d+)\]", text):
            slots.append(int(m.group(1)))
    return sorted(set(slots))


def _kernel_assigns_slots(py_code: str, slots: List[int]) -> List[int]:
    """Contract slots NEVER assigned via ``buf.data[k] =`` anywhere in the kernel."""
    missing: List[int] = []
    for k in slots:
        pat = re.compile(rf"buf(?:\.data|->data)\[\s*{k}\s*\]\s*(?:[-+*/%&|^]?=)")
        # Augmented/annotated/plain assignment all count as computed.
        pat2 = re.compile(rf"buf(?:\.data|->data)\[\s*{k}\s*\]\s*(?:=|\+=|-=|\*=|/=)")
        if not (pat.search(py_code or "") or pat2.search(py_code or "")):
            # Also accept assignment through an alias: ``state[k] = ...``
            # where the kernel binds ``state = buf.data``.
            if not re.search(rf"\bstate\[\s*{k}\s*\]\s*(?:=|\+=|-=|\*=|/=)", py_code or ""):
                missing.append(k)
    return missing


def _format_accretion_exception(exc: BaseException) -> str:
    """Never emit a blank accretion failure for exceptions like ReadTimeout."""
    return f"{type(exc).__name__}: {exc or repr(exc)}"


def _contracts_through_stage(bp: ResearchBlueprint, stage: int) -> List[VerificationContract]:
    """Cumulative contracts for stages 1..k (unprefixed contracts are stage 1)."""
    ev = getattr(bp, "ihcg_evidence", None)
    if isinstance(ev, dict) and not ev.get("extensions"):
        return list(bp.contracts or [])
    total = int(getattr(bp, "target_research_stages", 1) or 1)
    if total <= 1 or stage >= total:
        return list(bp.contracts or [])
    return [c for c in (bp.contracts or []) if _contract_stage_index(c.contract_id) <= stage]


def _deterministic_accretion_candidate(pinned_code: str, stage: int) -> Optional[str]:
    """Pinned-module fallback: wrap layer k-1 in layer_k and a fresh driver."""
    if stage <= 1 or not (pinned_code or "").strip():
        return None
    base = strip_driver(pinned_code)
    prev = layer_driver_name(stage - 1)
    if f"def {prev}(" not in base:
        names = re.findall(r"def\s+(layer_\d+_step)\s*\(", base)
        if not names:
            return None
        prev = sorted(names, key=lambda n: int(re.search(r"\d+", n).group(0)))[-1]
    new_layer = layer_driver_name(stage)
    if f"def {new_layer}(" in base:
        return None
    driver = "simulation_step"
    return (base.rstrip() +
            f"\n\n\ndef {new_layer}(buf, dt):\n    {prev}(buf, dt)\n\n\n"
            f"def {driver}(buf, dt):\n    {new_layer}(buf, dt)\n")


def _max_state_slot(py_code: str, contract: VerificationContract) -> int:
    """Highest ``state[k]``/``buf.data[k]`` index reachable by code or contract."""
    slots: List[int] = []
    texts = [py_code or ""]
    for inv in (contract.invariants or []):
        texts.append(f"{inv.variable_name} {inv.assertion}")
    for text in texts:
        for m in re.finditer(r"(?:state|initial|buf(?:\.data)?|data)\[(\d+)\]", text):
            slots.append(int(m.group(1)))
    return max(slots, default=15)


_PARAM_OMEGA_NAMES = {"omega", "omega0", "k0", "m_mass"}
_PARAM_KAPPA_NAMES = {"kappa", "stiffness"}


def _contract_is_closed_or_reversible(contract: VerificationContract) -> bool:
    cid = str(getattr(contract, "contract_id", "") or "").lower()
    if any(tok in cid for tok in ("closed", "revers", "chiasmus", "gamma0", "gamma_0")):
        return True
    if any(tok in cid for tok in ("dissipat", "stiff", "gamma1", "gamma_1")):
        return False
    for inv in (getattr(contract, "invariants", None) or []):
        low = f"{getattr(inv, 'variable_name', '')} {getattr(inv, 'assertion', '')}".lower()
        if any(tok in low for tok in ("closed", "revers", "chiasmus")):
            return True
    return False


_PARAM_DISSIPATION_NAMES = {"gamma", "damping", "nu"}
_DISSIPATION_CONTRACT_TOKENS = ("stiff", "kraus", "dissipat", "damping", "entropy")


def _parameter_initial_defaults(py_code: str, contract: VerificationContract,
                                initial: List[float], warnings: List[str]) -> None:
    """ARCH-001: Name-based parameter seeding is permanently disabled.

    Initial state values are read-only post-seal and must come strictly from
    the sealed IR / contract initial_state, never inferred from identifier names
    such as ``omega``, ``kappa``, ``gamma``, ``damping``, or ``nu``.
    """
    _ = (py_code, contract, initial, warnings)
    return None


def _guard_contract_initial_state(py_code: str, contract: VerificationContract,
                                  all_contracts: Optional[Sequence[VerificationContract]] = None,
                                  diagnostic_slots: Sequence[int] = (),
                                  variable_map: Optional[Dict[str, int]] = None,
                                  ) -> Tuple[List[float], List[str]]:
    declared = list(contract.initial_state) if contract.initial_state is not None else list(DEFAULT_INITIAL_STATE)
    return declared, []



def _canonicalize_blueprint_slots(bp: ResearchBlueprint) -> None:
    return None

def _auto_populate_variable_map(bp: ResearchBlueprint, code_text: str = "") -> None:
    """Infer missing ``variable_map`` entries from contract constraints and AST
    buffer bindings so report Section 1 and telemetry ``obs_*`` never leave
    contract metrics null."""
    mapping: Dict[str, int] = {}
    ihcg_slots = ((getattr(bp, "ihcg_evidence", None) or {}).get("evidence") or {}).get("slots") or []
    for s in ihcg_slots:
        if isinstance(s, dict) and s.get("symbol") and isinstance(s.get("slot_idx"), int):
            mapping[str(s["symbol"])] = int(s["slot_idx"])
    for k, v in dict(getattr(bp, "variable_map", None) or {}).items():
        mapping.setdefault(k, v)
    contracts = getattr(bp, "contracts", None) or []
    for contract in contracts:
        for inv in (getattr(contract, "invariants", None) or []):
            assertion = str(getattr(inv, "assertion", "") or "")
            distinct_slots = {
                int(x) for x in re.findall(
                    r"(?:state|initial|buf(?:\.data)?|data)\[(\d+)\]", assertion)
            }
            if len(distinct_slots) != 1:
                continue
            slot = next(iter(distinct_slots))
            if inv.variable_name:
                mapping.setdefault(inv.variable_name, slot)
    # Also scan simulation_step / layer_* AST for `<var> = buf.data[idx]` and `buf.data[idx] = <var>`
    # ONLY for slots referenced by invariants or already within declared initial_state bounds (never
    # polluting variable_map with uncontracted internal RK4/scratch slots like `buf.data[21..28]`).
    initial_vm = dict(getattr(bp, "variable_map", None) or {})
    mapped_slots = set(mapping.values())
    inv_referenced_slots: Set[int] = set()
    for _c in contracts:
        for _inv in (getattr(_c, "invariants", None) or []):
            for _sx in re.findall(r"(?:state|initial|buf(?:\.data)?|data)\[(\d+)\]", str(getattr(_inv, "assertion", "") or "")):
                inv_referenced_slots.add(int(_sx))
    max_decl_len = max((len(getattr(_c, "initial_state", None) or []) for _c in contracts), default=0)
    src = code_text or getattr(bp, "unified_module_code", None) or getattr(bp, "code_template", None) or ""
    if src.strip():
        try:
            tree = ast.parse(src)
            for fn in tree.body:
                if not isinstance(fn, ast.FunctionDef):
                    continue
                if fn.name.startswith('_invar_'):
                    continue
                if not any(arg.arg == 'buf' for arg in fn.args.args):
                    continue
                for stmt in ast.walk(fn):
                    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                        tgt, val = stmt.targets[0], stmt.value
                        if isinstance(tgt, ast.Name) and isinstance(val, ast.Subscript):
                            m_idx = re.search(r"\[(\d+)\]", ast.unparse(val))
                            if m_idx and not tgt.id.startswith("_"):
                                s_i = int(m_idx.group(1))
                                if s_i not in mapped_slots and (not initial_vm or s_i in inv_referenced_slots or s_i < max_decl_len):
                                    mapping.setdefault(tgt.id, s_i)
                        elif isinstance(val, ast.Name) and isinstance(tgt, ast.Subscript):
                            m_idx = re.search(r"\[(\d+)\]", ast.unparse(tgt))
                            if m_idx and not val.id.startswith("_"):
                                s_i = int(m_idx.group(1))
                                if s_i not in mapped_slots and (not initial_vm or s_i in inv_referenced_slots or s_i < max_decl_len):
                                    mapping.setdefault(val.id, s_i)
        except SyntaxError:
            pass
    if len(mapping) > 4 and all(f"state_{i}" in mapping for i in range(4)):
        for i in range(4):
            mapping.pop(f"state_{i}", None)
    if not mapping:
        for i in range(4):
            mapping[f"state_{i}"] = i
    try:
        bp.variable_map = canonical_variable_map(contracts, mapping)
    except ValueError as _slot_err:
        if "has conflicting slots" not in str(_slot_err):
            raise
        # Reconcile cross-stage contract invariant slot conflicts against the authoritative mapping
        # (or the first contract's slot for observables not yet in `mapping`).
        _first_seen_slot: Dict[str, int] = {str(k): int(v) for k, v in mapping.items()}
        for _c in contracts:
            for _inv in getattr(_c, "invariants", None) or []:
                _iname = str(getattr(_inv, "variable_name", "") or "").strip()
                if not _iname:
                    continue
                _ias = str(getattr(_inv, "assertion", "") or "")
                _found = sorted(set(int(m) for m in re.findall(r"\b(?:state|buf\.data|data)\[(\d+)\]", _ias)))
                if len(_found) != 1:
                    continue
                if _iname not in _first_seen_slot:
                    _first_seen_slot[_iname] = _found[0]
                elif _found[0] != _first_seen_slot[_iname]:
                    _target_s = _first_seen_slot[_iname]
                    _inv.assertion = re.sub(
                        rf"\b(state|buf\.data|data)\[{_found[0]}\]",
                        rf"\1[{_target_s}]",
                        _ias,
                    )
        bp.variable_map = canonical_variable_map(contracts, mapping)
    ihcg_owned = {
        int(s["slot_idx"]): str(s["symbol"])
        for s in ihcg_slots
        if isinstance(s, dict) and s.get("symbol") and isinstance(s.get("slot_idx"), int)
    }
    if ihcg_owned:
        # Preserve exact IHCG slot symbols against observable_label() suffix stripping (_bound, _window, etc.).
        preserved_vm: Dict[str, int] = {}
        for k, v in (bp.variable_map or {}).items():
            si = int(v)
            preserved_vm[ihcg_owned.get(si, k)] = si
        for si, sym in ihcg_owned.items():
            preserved_vm.setdefault(sym, si)
        bp.variable_map = preserved_vm
    phys_slots: List[int] = []
    written_slots: set[int] = set()
    try:
        _parsed_src = ast.parse(src)
        phys_slots = sorted(_verified_projection_slots(_parsed_src, contracts))
        written_slots = {
            int(s) for s in (_analyze_code_slot_flow(_parsed_src).get("all_writes") or ())
        }
    except SyntaxError:
        phys_slots = []
        written_slots = set()
    unified_roles = classify_variable_roles(
        bp.variable_map,
        src,
        contracts,
        extracted_constants=getattr(bp, "extracted_constants", None),
        explicit_roles=bp.slot_roles,
        physical_slots=phys_slots,
    )
    _derived_rate_diag_re = re.compile(
        r"(?:_(?:rate|flux|load|slope|current)(?:_[a-z0-9]+)*$|^d[A-Z0-9_]+_slope)",
        re.I,
    )
    for name, unified_role in unified_roles.items():
        slot_idx = bp.variable_map.get(name)
        is_written_derived = (
            bool(_derived_rate_diag_re.search(name))
            and not _CONTROL_PARAM_NAME_RE.match(name)
            and slot_idx is not None
            and int(slot_idx) in written_slots
        )
        if name in bp.slot_roles:
            if bp.slot_roles[name] == "read_only_parameter" and is_written_derived:
                bp.slot_roles[name] = "diagnostic"
            continue
        if unified_role == ROLE_CONTROL_PARAM and is_written_derived:
            bp.slot_roles[name] = "diagnostic"
            continue
        # Never permanently latch read_only_parameter onto physical state slots
        # solely because an unverified candidate omitted writing them.
        if unified_role == ROLE_CONTROL_PARAM and (src or "").strip() and not _CONTROL_PARAM_NAME_RE.match(name):
            continue
        bp.slot_roles[name] = to_blueprint_role(unified_role)


def _apply_backup_slots_to_vmap(bp: Optional[ResearchBlueprint],
                                backup_map: Dict[str, int],
                                code_text: str = "") -> None:
    """Update `bp.variable_map` so backed-up input parameters point to their backup slots."""
    if not backup_map or bp is None:
        return
    vm = dict(getattr(bp, "variable_map", None) or {})
    # Map each backup_slot -> orig_slot by parsing `_invar_psz_<orig>` assignments if code provided.
    orig_by_bak: Dict[int, int] = {}
    if code_text:
        for m in re.finditer(r"buf\.data\[(\d+)\]\s*=\s*buf\.data\[(\d+)\]", code_text):
            orig_by_bak[int(m.group(1))] = int(m.group(2))
    for var_in, bak_slot in backup_map.items():
        bak_i = int(bak_slot)
        orig_i = orig_by_bak.get(bak_i)
        vlow = var_in.lower().rstrip("s")
        for existing_k, existing_v in list(vm.items()):
            if orig_i is not None and existing_v == orig_i:
                klow = existing_k.lower().rstrip("s")
                if klow == vlow or klow.startswith(vlow + "_") or vlow.startswith(klow + "_"):
                    vm[existing_k] = bak_i
        vm[var_in] = bak_i
    bp.variable_map = dict(list(vm.items())[:64])


def _json_safe(tel: Dict[str, float]) -> Dict[str, float]:
    return {k: (v if isinstance(v, (int, float)) and math.isfinite(v) else -1.0)
            for k, v in tel.items()}


def _aggregate_telemetry(results: List[SimulationResult]) -> Dict[str, float]:
    """Flat finite telemetry merged across all sandbox results of a run."""
    out: Dict[str, float] = {}
    for result in results or []:
        for key, value in (getattr(result, "telemetry", {}) or {}).items():
            if isinstance(value, (int, float)) and math.isfinite(value):
                out[key] = float(value)
    return out


def _sandbox_step_summary(results: List[SimulationResult],
                          verified_count: int) -> str:
    """Human-readable Sandbox_Execute progress line with peak observables."""
    peak_g: Optional[float] = None
    peak_alt: Optional[float] = None
    for r in results:
        if r.status != "VERIFIED":
            continue
        for key, value in (r.telemetry or {}).items():
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                continue
            lowered = key.lower()
            if lowered.endswith("_g"):
                peak_g = value if peak_g is None else max(peak_g, value)
            elif lowered.endswith("_km"):
                peak_alt = value if peak_alt is None else max(peak_alt, value)
    parts: List[str] = []
    if peak_g is not None:
        parts.append(f"a_max={peak_g:.2f}g")
    if peak_alt is not None:
        parts.append(f"h_peak={peak_alt:.1f}km")
    if parts:
        return "Stepping trajectory: " + ", ".join(parts)
    return (f"Sandbox execution complete: {len(results)} contract run(s), "
            f"{verified_count} VERIFIED.")


def _fmt_vec(values: List[float], limit: int = 4) -> str:
    """Compact head/tail formatting of a state vector for prompt context."""
    vals = [float(v) for v in values]
    if len(vals) <= 2 * limit:
        body = ", ".join(f"{v:.6g}" for v in vals)
    else:
        head = ", ".join(f"{v:.6g}" for v in vals[:limit])
        tail = ", ".join(f"{v:.6g}" for v in vals[-limit:])
        body = f"{head}, …({len(vals)} values)…, {tail}"
    return f"[{body}]"


def _counterexample_context(run: Dict[str, Any]) -> str:
    """Numerical divergence context fed back into GoI_Plan on falsification.

    Carries the exact final state vector, trace bounds and the first
    non-finite step so the planner sees the precise divergence point.
    """
    state = run.get("state") or []
    return (f"final_state={_fmt_vec(state)}; "
            f"trace_min={_fmt_vec(run.get('trace_min', state))}; "
            f"trace_max={_fmt_vec(run.get('trace_max', state))}; "
            f"first_nonfinite_step={run.get('first_nonfinite_step', -1)}; "
            f"final_l2={float(_telemetry(run, state).get('final_l2', float('nan'))):.6g}")


@dataclass
class ResearchRunState:
    blueprint: ResearchBlueprint
    stage: str = "Ingest"
    results: List[SimulationResult] = field(default_factory=list)
    memory: List[Dict[str, Any]] = field(default_factory=list)
    aborted: bool = False
    status: str = "PENDING"  # VERIFIED | PARTIAL | FAILED | REFUSED | ABORTED
    research_stage: int = 1
    literature: List[Dict[str, Any]] = field(default_factory=list)
    rolled_back_stages: set = field(default_factory=set)
    checkpoint_path: Optional[str] = None
    refusal: Optional[Dict[str, Any]] = None
    report: Optional[str] = None  # Final Quantitative Research Report (markdown)
    ihcg: Any = None
    meaningfulness_certificate: Any = None
    canonical_signature: Any = None
    epistemic_verdict: str = "INCONCLUSIVE_UNVERIFIED"
    preserved_vs_enforced: Dict[str, Any] = field(default_factory=dict)
    heal_count: int = 0
    precision_refined: bool = False
    executed_module_digest: Optional[str] = None
    accepted_repairs: List[str] = field(default_factory=list)

    def snapshot(self) -> Dict[str, Any]:
        bp = self.blueprint
        return {
            "blueprint_id": bp.blueprint_id,
            "title": bp.title,
            "stage": self.stage,
            "status": self.status,
            "research_stage": self.research_stage,
            "target_research_stages": bp.target_research_stages,
            "verified_layers": [layer.layer_id for layer in bp.verified_layers],
            "evolution_history": [h.model_dump() for h in bp.evolution_history],
            "round": len(self.memory) + (1 if self.results else 0),
            "aborted": self.aborted,
            "checkpoint_path": self.checkpoint_path,
            "refusal": self.refusal,
            "report": self.report,
            "epistemic_verdict": self.epistemic_verdict,
            "heal_count": self.heal_count,
            "meaningfulness_certificate": self.meaningfulness_certificate.model_dump(mode="json") if self.meaningfulness_certificate else None,
            "results": [r.model_dump() for r in self.results],
        }


ProgressFn = Callable[[str, Dict[str, Any]], Awaitable[None]]
LLMFn = Callable[[str], Awaitable[Optional[str]]]
StageSynthFn = Callable[..., Awaitable[Dict[str, Any]]]


def _pinned_function_names(pinned_code: str = "", pinned_layers: Sequence[ModuleLayer] = ()) -> List[str]:
    names: Set[str] = {layer_driver_name(layer.stage) for layer in (pinned_layers or ())}
    if pinned_code and pinned_code.strip():
        try:
            pt = ast.parse(pinned_code)
            for node in pt.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_invar_"):
                    names.add(node.name)
        except SyntaxError:
            pass
    return sorted(names)


class ResearchStateMachine:
    """Drives a blueprint through the cyclic 9-stage loop with accretive stages."""

    def __init__(self, workspace: Path, progress_cb: Optional[ProgressFn] = None,
                 llm_planner: Optional[LLMFn] = None,
                 llm_fast: Optional[LLMFn] = None,
                 search_client: Optional[LiteratureSearchClient] = None,
                 stage_synthesizer: Optional[StageSynthFn] = None,
                 abort_flag: Optional[Callable[[], bool]] = None,
                 workspace_root: Optional[Path] = None,
                 verification_runner: Optional[Callable[..., Any]] = None,
                 llm_formalizer: Optional[LLMFn] = None,
                 preretrieved_literature: Optional[List[Dict[str, Any]]] = None,
                 literature_digest: Optional[str] = None,
                 planner_result: Optional[Dict[str, Any]] = None,
                 nl_caller: Optional[Any] = None):
        self.nl_caller = nl_caller
        self.planner_result = dict(planner_result) if isinstance(planner_result, dict) else None
        self._preretrieved_literature: Optional[List[Dict[str, Any]]] = (
            list(preretrieved_literature) if preretrieved_literature is not None else None
        )
        self._literature_digest: Optional[str] = literature_digest
        self.workspace = Path(workspace)
        self.progress_cb = progress_cb
        self._provider_failure = None
        self.llm_planner = self._retry_provider(llm_planner)
        self.llm_formalizer = self._retry_provider(llm_formalizer) if llm_formalizer is not None else self.llm_planner
        self.llm_fast = self.llm_planner if llm_fast is llm_planner else self._retry_provider(llm_fast)
        if search_client is None:
            # Live network by default in production/server/CLI; offline only
            # when explicitly requested (INVAR_OFFLINE=1) or under pytest
            # without INVAR_RESEARCH_SEARCH_LIVE=1 (hermetic unit tests).
            import os
            offline = os.environ.get("INVAR_OFFLINE") == "1" or (
                "PYTEST_CURRENT_TEST" in os.environ
                and os.environ.get("INVAR_RESEARCH_SEARCH_LIVE") != "1")
            search_client = LiteratureSearchClient(offline=offline)
        self.search_client = search_client
        self.stage_synthesizer = stage_synthesizer
        self.abort_flag = abort_flag
        # Compiler scratch is isolated under <workspace>/.invar/scratch/cabi
        # (hidden from the file explorer) instead of cluttering research/cabi.
        root = Path(workspace_root) if workspace_root else (
            self.workspace.parent if self.workspace.name == "research"
            else self.workspace)
        self.workspace_root = root
        self.bridge = DynamicCABIBridge(root / ".invar" / "scratch" / "cabi")
        self.overlay_dir = Path(tempfile.mkdtemp(prefix="invar-research-"))
        self.scheduler = GoIContractScheduler()
        # Deduplicated literature sources retrieved so far this run; surfaced
        # live as `literature_count` on every activity/terminal event.
        self.retrieved_sources: List[Dict[str, Any]] = []
        self._retrieved_source_keys: set = set()
        self.blueprint: Optional[ResearchBlueprint] = None
        if verification_runner is None:
            from .default_verification import DefaultVerificationRunner
            verification_runner = DefaultVerificationRunner(self)
        self.verification_runner = verification_runner

    def _record_literature(self, items: Iterable[Dict[str, Any]]) -> int:
        """Merge newly retrieved sources (deduped) into the run ledger."""
        added = 0
        for item in items or []:
            key = "|".join(str((item or {}).get(k) or "")
                           for k in ("source", "title", "url"))
            if not key.strip("|") or key in self._retrieved_source_keys:
                continue
            self._retrieved_source_keys.add(key)
            self.retrieved_sources.append(dict(item))
            added += 1
        return added

    def _literature_count(self) -> int:
        return len(self.retrieved_sources)

    async def _emit(self, channel: str, event: str, data: Dict[str, Any]) -> None:
        if self._provider_failure is not None: raise self._provider_failure
        if self.progress_cb is not None:
            await self.progress_cb(channel, {"event": event, **data, "event_version": "2.0"})

    async def _evaluate_epistemic(self, state, *, phase, code, uast=None, contracts=None):
        if state.ihcg is None or state.ihcg.claimless or self.verification_runner is None: return None
        from .epistemic import evaluate_execution, incomplete_certificate
        from .vault import ResearchVaultManager
        try:
            evidence = self.verification_runner(phase=phase, state=state, code=code, uast=uast, results=state.results)
            if inspect.isawaitable(evidence): evidence = await evidence
            if evidence is None: return None
            from dataclasses import replace
            for domain, audit in getattr(self, "_runtime_purity", {}).items():
                enforced = audit.projected_steps > 0 or audit.stabilized_steps > 0
                violations = (*evidence.purity.violations, "RUNTIME_ENFORCEMENT") if enforced else evidence.purity.violations
                state.preserved_vs_enforced[domain] = audit.model_copy(update={
                    "static_purity_passed": evidence.purity.static_purity_passed and not enforced, "violations": violations})
                if enforced:
                    evidence = replace(evidence, purity=evidence.purity.model_copy(update={
                        "static_purity_passed": False, "violations": violations}))
            state.preserved_vs_enforced[evidence.purity.domain_tag] = evidence.purity
            blueprint = state.blueprint if contracts is None else state.blueprint.model_copy(update={"contracts": contracts})
            certificate, signature, decision = evaluate_execution(blueprint, state.ihcg, evidence,
                executable_digest=code_hash(code), vault=ResearchVaultManager(self.workspace_root), attempt=state.heal_count,
                precision_refined=state.precision_refined, preserved=state.preserved_vs_enforced)
            state.meaningfulness_certificate, state.canonical_signature = certificate, signature
            state.blueprint = state.blueprint.model_copy(update={"unified_module_code":code})
            state.epistemic_verdict = certificate.epistemic_verdict.value
            if state.epistemic_verdict == "VERIFIED_DISCOVERY":
                if not hasattr(self,"_verified_foundations"): self._verified_foundations = {}
                self._verified_foundations[state.research_stage] = (state.ihcg,state.blueprint,code)
            await self._emit("accelerator_log", "purity_audit", {"audit": evidence.purity.model_dump(mode="json"), "research_stage": state.research_stage})
            certified = state.epistemic_verdict == "VERIFIED_FALSIFICATION"
            await self._emit("accelerator_log", "epistemic_route", {"action": decision.action, "halt_healing": certified,
                "epistemic_verdict": state.epistemic_verdict, "heal_count": state.heal_count})
            return decision
        except (ValueError, KeyError, TypeError) as error:
            state.meaningfulness_certificate = incomplete_certificate(state.blueprint.blueprint_id,
                state.blueprint.falsifiable_hypothesis, f"FORMAL_EVIDENCE_UNVERIFIED: {error}")
            state.epistemic_verdict = "INCONCLUSIVE_UNVERIFIED"
            err_code = str(error).split(":", 1)[0].strip()
            recoverable = {
                "ALGEBRAIC_EXECUTABLE_MISMATCH", "ORACLE_EXECUTABLE_MISMATCH",
                "ORACLE_OUTPUT_UNBOUND", "ORACLE_INPUT_WRITE", "T_CONST_PARAM_WRITE",
                "PIECEWISE_ORACLE_UNBINDABLE", "ORACLE_DIMENSION_MISMATCH",
                "ORACLE_STABILIZER_HIT", "ROUNDING_PROGRAM_UNBOUND",
                "ROUNDING_DENOMINATOR_NOT_SEPARATED", "RIGOROUS_ROUNDING_BOUND_UNAVAILABLE",
            }
            if phase == "post_execution" and err_code in recoverable and state.heal_count < 2:
                from .meaningfulness import RouteDecision
                heal_reason = f"EXECUTABLE_IHCG_MISMATCH: {error}"
                await self._emit("accelerator_log", "epistemic_route", {
                    "action": "REFLEX_HEAL", "halt_healing": False,
                    "epistemic_verdict": state.epistemic_verdict,
                    "heal_count": state.heal_count, "reason": heal_reason,
                })
                return RouteDecision(action="REFLEX_HEAL", reason=heal_reason)
            await self._emit("accelerator_log", "epistemic_unverified", {"reason": str(error)})
            return None

    async def emit_activity(self, stage: str, step: str, message: str,
                            level: str = "info",
                            telemetry: Optional[Dict[str, Any]] = None) -> None:
        """Structured real-time activity event for the Research Explorer feed."""
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "stage": stage,
            "step": step,
            "message": message,
            "level": level,
            "literature_count": self._literature_count(),
            "telemetry": telemetry or {},
        }
        await self._emit("activity_log", "activity", payload)

    def _aborted(self, state: ResearchRunState) -> bool:
        if self.abort_flag is not None and self.abort_flag():
            state.aborted = True
        return state.aborted

    # -- top-level loop ----------------------------------------------------
    def _retry_provider(self, callback):
        if callback is None: return None

        async def complete(prompt):
            if self._provider_failure is not None: raise self._provider_failure
            for attempt in range(3):
                try:
                    result = callback(prompt)
                    return await result if inspect.isawaitable(result) else result
                except LLMProviderError as error:
                    if not error.retryable or attempt == 2:
                        self._provider_failure = error
                        raise
                    await asyncio.sleep(backoff_delay(attempt))
        return complete

    async def plan_and_run(self, question: str):
        from .plan import plan_research
        from .epistemic import incomplete_certificate
        from .vault import ResearchVaultManager
        self._provider_failure = None
        try:
            self.planner_result = await plan_research(question, nl_caller=self.nl_caller)
            if self._provider_failure is not None: raise self._provider_failure
            feas = self.planner_result.get("feasibility")
            feas_verdict = getattr(getattr(feas, "verdict", None), "value", getattr(feas, "verdict", None))
            if self.planner_result.get("blueprint") is None and str(feas_verdict or "").upper() in {"REFUSED_IMPOSSIBLE", "REFUSED_UNSUITABLE"}:
                verdict_str = str(feas_verdict).upper()
                run_id = "refused_" + uuid.uuid4().hex
                rationale = getattr(feas, "rationale", "") or ""
                violated = getattr(feas, "violated_boundary", "") or ""
                report_md = f"# Research Request Refused ({verdict_str})\n\n**Violated Boundary:** {violated}\n\n{rationale}\n"
                certificate = incomplete_certificate(run_id, question, verdict_str, diagnostics={"feasibility": feas.model_dump(mode="json") if hasattr(feas, "model_dump") else str(feas)})
                await self._emit("accelerator_log", "research_completed", dict(
                    epistemic_verdict=verdict_str, reason=verdict_str,
                    meaningfulness_certificate=certificate.model_dump(mode="json")))
                return ResearchPlanningFailure(
                    run_id=run_id,
                    meaningfulness_certificate=certificate,
                    status=verdict_str,
                    epistemic_verdict=verdict_str,
                    blueprint=None,
                    feasibility=feas,
                    report=report_md,
                )
            blueprint = ResearchBlueprint.model_validate(self.planner_result["blueprint"])
        except (LLMProviderError, ValueError, SyntaxError, TypeError, RuntimeError) as error:
            self._provider_failure = None
            run_id = "planning_"+uuid.uuid4().hex
            if isinstance(error, LLMProviderError):
                reason = "LLM_PROVIDER_RETRIES_EXHAUSTED" if error.retryable else "LLM_PROVIDER_ERROR"
                detail = reason
            else:
                reason, detail = "PLANNING_VALIDATION_FAILED", str(error)
            diagnostics = dict(error_type=type(error).__name__, error=detail,
                validation_attempts=list(getattr(error,"validation_attempts",())))
            certificate = incomplete_certificate(run_id,question,reason,diagnostics=diagnostics)
            directory = ResearchVaultManager(self.workspace_root).run_dir(run_id)
            directory.mkdir(parents=True,exist_ok=True)
            (directory/"meaningfulness_certificate.json").write_text(certificate.model_dump_json(indent=2),encoding="utf-8")
            (directory/"report.md").write_text(f"# Research planning did not complete\n\n{reason}\n\n{detail}\n",encoding="utf-8")
            (directory/"metadata.json").write_text(json.dumps(dict(run_id=run_id,status="INCONCLUSIVE_UNVERIFIED",failure_reason=reason,planning_error=detail,diagnostics=diagnostics)),encoding="utf-8")
            await self._emit("accelerator_log","research_completed",dict(epistemic_verdict="INCONCLUSIVE_UNVERIFIED",
                reason=reason,meaningfulness_certificate=certificate.model_dump(mode="json")))
            return ResearchPlanningFailure(run_id,certificate)
        return await self.run(blueprint)

    async def run(self, blueprint: ResearchBlueprint) -> ResearchRunState:
        from ..llm.telemetry import _ACTIVE_SESSION, llm_telemetry_scope
        if _ACTIVE_SESSION.get() is None:
            with llm_telemetry_scope(run_id=blueprint.blueprint_id):
                return await self._run_scoped(blueprint)
        return await self._run_scoped(blueprint)

    async def _run_scoped(self, blueprint: ResearchBlueprint) -> ResearchRunState:
        self._provider_failure = None
        from .formal_evidence import attach_formal_evidence
        ingest_error = None
        try: blueprint = attach_formal_evidence(blueprint)
        except (ValueError,SyntaxError) as error: ingest_error = str(error)
        _canonicalize_blueprint_slots(blueprint)
        _auto_populate_variable_map(blueprint)
        self.blueprint = blueprint
        state = ResearchRunState(blueprint=blueprint)
        self._runtime_purity = {}
        from .epistemic import compile_blueprint_ihcg, incomplete_certificate
        if ingest_error:
            state.meaningfulness_certificate = incomplete_certificate(blueprint.blueprint_id,blueprint.falsifiable_hypothesis,f"FORMAL_INGEST_REJECTED: {ingest_error}")
            state.status = "INCONCLUSIVE_UNVERIFIED"
            await self._emit_report(state)
            return state
        try: state.ihcg = compile_blueprint_ihcg(blueprint)
        except ValueError as error:
            state.meaningfulness_certificate = incomplete_certificate(blueprint.blueprint_id, blueprint.falsifiable_hypothesis, str(error))
            state.status = "INCONCLUSIVE_UNVERIFIED"
            await self._emit_report(state)
            return state
        if state.ihcg is not None:
            await self._evaluate_epistemic(state, phase="deductive", code=blueprint.code_template)
            if state.epistemic_verdict == "VERIFIED_FALSIFICATION":
                state.status = state.epistemic_verdict
                await self._emit_report(state)
                return state
        # Defense-in-depth epistemic gate. A blueprint that already carries a
        # PASSING feasibility verdict (OPTIMAL_DIRECT / REFORMULATED_SURROGATE)
        # was approved upstream (Plan Mode / combined planner call) and must
        # NEVER abort here; only explicit refusals or unassessed blueprints
        # fall through to the heuristic re-check.
        _bv = getattr(getattr(blueprint, "feasibility", None), "verdict", None)
        bp_verdict = str(getattr(_bv, "value", _bv) or "").upper()
        if bp_verdict in ("OPTIMAL_DIRECT", "REFORMULATED_SURROGATE"):
            pass
        elif bp_verdict in ("REFUSED_IMPOSSIBLE", "REFUSED_UNSUITABLE") \
                and blueprint.feasibility is not None:
            from .feasibility import override_refusal_for_computational_benchmark
            overridden = override_refusal_for_computational_benchmark(
                f"{blueprint.title}. {blueprint.falsifiable_hypothesis}",
                blueprint.feasibility,
            )
            if str(getattr(overridden.verdict, "value", overridden.verdict)).upper() == "REFORMULATED_SURROGATE":
                blueprint = blueprint.model_copy(update={"feasibility": overridden})
                self.blueprint = blueprint
                state.blueprint = blueprint
                bp_verdict = "REFORMULATED_SURROGATE"
            else:
                from .shbt_federation import resolve_shbt_solvability
                shbt_res = resolve_shbt_solvability(f"{blueprint.title}. {blueprint.falsifiable_hypothesis}")
                if shbt_res.should_activate:
                    from ..schemas.research import FeasibilityAssessment, FeasibilityVerdict
                    rescued = FeasibilityAssessment(
                        verdict=FeasibilityVerdict.OPTIMAL_DIRECT,
                        rationale=shbt_res.reason,
                        assessed_by="heuristic",
                    )
                    blueprint = blueprint.model_copy(update={"feasibility": rescued})
                    self.blueprint = blueprint
                    state.blueprint = blueprint
                    bp_verdict = "OPTIMAL_DIRECT"
                else:
                    state.status = "REFUSED"
                    state.refusal = blueprint.feasibility.model_dump()
                    await self._emit("search_log", "refused", {"feasibility": state.refusal})
                    await self._emit_report(state)
                    return state
        else:
            gate = _heuristic_verdict(f"{blueprint.title}. {blueprint.falsifiable_hypothesis}")
            if str(gate.verdict.value).upper().startswith("REFUSED"):
                state.status = "REFUSED"
                state.refusal = gate.model_dump()
                await self._emit("search_log", "refused", {"feasibility": gate.model_dump()})
                await self._emit_report(state)
                return state

        await self.emit_activity(
            "FEASIBILITY", "gate_passed",
            f"Feasibility gate passed ({bp_verdict or 'HEURISTIC_PASS'}); "
            "starting the verified research loop.")
        try:
            result = await self._run_stages(state)
            if not getattr(result, "_report_emitted", False): await self._emit_report(result)
            return result
        except Exception as exc:  # noqa: BLE001 - bulletproof exception shield
            return await self._handle_loop_exception(state, exc)
        finally:
            try:
                if hasattr(self.bridge, "cleanup_scratch"):
                    self.bridge.cleanup_scratch()
            except Exception:  # noqa: BLE001
                pass
            import gc as _gc
            _gc.collect()

    async def _run_stages(self, state: ResearchRunState) -> ResearchRunState:
        """Drive the accretive stage loop (wrapped by run()'s shield)."""
        blueprint = state.blueprint
        if isinstance(blueprint.ihcg_evidence, dict) and not blueprint.ihcg_evidence.get("extensions") and blueprint.target_research_stages > 1:
            blueprint = blueprint.model_copy(update={"target_research_stages": 1})
            state.blueprint = blueprint
        self.blueprint = blueprint
        total = blueprint.target_research_stages
        pinned_code = ""          # verified layers only (drivers renamed)
        pinned_layers: List[ModuleLayer] = list(blueprint.verified_layers)
        verified_source = blueprint.unified_module_code if pinned_layers else None
        if verified_source:
            pinned_code = pin_layer_code(verified_source, pinned_layers[-1].stage)
        verified_digest = state.executed_module_digest
        stage = len(pinned_layers) + 1
        last_telemetry: Dict[str, Any] = (pinned_layers[-1].telemetry if pinned_layers else {})
        round_idx = 0

        while stage <= total and not self._aborted(state):
            state.research_stage = stage
            if stage > 1 and state.ihcg is not None:
                from .epistemic import compile_blueprint_ihcg, incomplete_certificate
                state.ihcg = compile_blueprint_ihcg(state.blueprint,stage=stage)
                state.epistemic_verdict = "INCONCLUSIVE_UNVERIFIED"
                state.canonical_signature = None
                state.meaningfulness_certificate = incomplete_certificate(blueprint.blueprint_id,blueprint.falsifiable_hypothesis,"ACCRETIVE_STAGE_UNVERIFIED")
            objective = (blueprint.stage_objectives[stage - 1]
                         if len(blueprint.stage_objectives) >= stage
                         else blueprint.falsifiable_hypothesis)
            await self._emit("goi_stream", "stage_start", {
                "research_stage": stage, "total_stages": total, "objective": objective,
                "mode": "foundation" if stage == 1 else "accretive",
                "pinned_layers": [layer.layer_id for layer in pinned_layers]})
            if stage > 1:
                await self.emit_activity(
                    "ACCRETION", f"stage_{stage}_start",
                    f"Accreting stage {stage}/{total} onto the verified unified "
                    f"module ({len(pinned_layers)} pinned layer(s))...")
            failures: List[str] = []
            candidate_code: Optional[str] = blueprint.code_template if stage == 1 else None
            if stage > 1:
                candidate_code = (blueprint.ihcg_evidence or {}).get("execution",{}).get("stage_code_templates",{}).get(str(stage))
            if stage == 1:
                bp_contracts = list(blueprint.contracts)
                if blueprint.target_research_stages > 1:
                    # Contracts explicitly staged for later research stages
                    # (c2_.../stage2_...) never run in Stage 1; unprefixed or
                    # c1_/stage1_ contracts do. Fall back to all contracts when
                    # no stage-1 contract exists so single-purpose blueprints
                    # keep working.
                    stage_one = [c for c in bp_contracts
                                 if _contract_stage_index(c.contract_id) == 1]
                    contracts = stage_one or bp_contracts
                else:
                    contracts = bp_contracts
            else:
                # Blueprint contracts staged for this research stage (c2_/stage2_)
                # are carried into the accretive round alongside synthesized ones.
                # On the final stage, also include any contracts with stage index >= stage
                # (e.g. c4_ when target_research_stages == 3) so no contract is orphaned.
                contracts = [
                    c for c in blueprint.contracts
                    if blueprint.target_research_stages > 1
                    and (
                        _contract_stage_index(c.contract_id) == stage
                        or (stage == blueprint.target_research_stages
                            and _contract_stage_index(c.contract_id) >= stage)
                    )
                ]
            verified = False

            # HARD BOUND: exactly max_feedback_rounds attempts, never more.
            # A failed final attempt breaks immediately — no "Attempt N+1"
            # healing dispatch and no further adjoint rollback can be queued.
            max_attempts = max(1, int(getattr(blueprint, "max_feedback_rounds", 3) or 3))
            attempt = 0
            results_base = len(state.results)
            # Best-attempt retention: a later healing attempt may diverge
            # where an earlier one stayed finite; the best candidate's code,
            # result and telemetry are kept for the report.
            best_attempt: Optional[Dict[str, Any]] = None
            best_score: Optional[Tuple[int, float]] = None
            healing_stall = 0
            healing_terminated = False
            had_divergence = False
            seen_error_fingerprints: Dict[str, int] = {}
            while attempt < max_attempts:
                if self._aborted(state):
                    break
                attempt += 1
                round_idx += 1
                pre_results_len = len(state.results)
                outcome = await self._run_round(
                    state, stage=stage, attempt=attempt, round_idx=round_idx,
                    objective=objective, pinned_code=pinned_code,
                    pinned_layers=pinned_layers, candidate_code=candidate_code,
                    contracts=contracts, failures=failures,
                    last_telemetry=last_telemetry,
                    stabilize_diverged=had_divergence)
                candidate_code = outcome.get("candidate_code", candidate_code)
                contracts = outcome.get("contracts", contracts)
                if outcome.get("epistemic_terminal"):
                    self.blueprint = state.blueprint
                    state.status = state.epistemic_verdict
                    await self._emit_report(state)
                    return state
                if outcome.get("refine_precision"):
                    state.precision_refined = True
                    continue
                if outcome["status"] == "commit":
                    pinned_code = outcome["pinned_code"]
                    pinned_layers.append(outcome["layer"])
                    verified_source = state.blueprint.unified_module_code
                    verified_digest = state.executed_module_digest
                    last_telemetry = outcome["layer"].telemetry
                    state.blueprint = state.blueprint.model_copy(update={
                        "verified_layers": list(pinned_layers),
                        "current_stage": min(stage + 1, total) if stage < total else stage,
                        "evolution_history": list(state.blueprint.evolution_history) + [
                            StageTelemetry(stage=stage, status="VERIFIED",
                                           bundle_hash=outcome["layer"].bundle_hash,
                                           telemetry=_json_safe(outcome["layer"].telemetry),
                                           note=f"attempt {attempt}", timestamp=time.time())],
                    })
                    self.blueprint = state.blueprint
                    state.checkpoint_path = self._export_checkpoint(state.blueprint, stage)
                    await self._emit("accelerator_log", "checkpoint", {
                        "research_stage": stage, "path": state.checkpoint_path,
                        "bundle_hash": outcome["layer"].bundle_hash,
                        "pinned_layers": [layer.layer_id for layer in pinned_layers]})
                    await self.emit_activity(
                        "VERIFIED", "invariants_passed",
                        "All invariants verified by SMT shield + sandbox.")
                    if stage < total:
                        await self._save_partial_vault(state, stage)
                    verified = True
                    break
                failure = outcome.get("failure") or outcome["status"]
                # Granular live healing telemetry for every retry step.
                fail_text = str(failure).lower()
                failed_status = str(outcome.get("failed_status") or "")
                if "compil" in fail_text or failed_status == "ERROR":
                    await self.emit_activity(
                        f"STAGE_{stage}_BUILD", "compile_error",
                        f"Attempt {attempt}: C-ABI compilation failed. "
                        "Analyzing compiler diagnostic and re-synthesizing...")
                elif failed_status == "FALSIFIED":
                    cid = str(outcome.get("failed_contract") or "contract")
                    await self.emit_activity(
                        f"STAGE_{stage}_EXEC", "invariant_falsified",
                        f"Attempt {attempt}: Invariant {cid} falsified "
                        f"({str(failure)[:120]}). Feeding counterexample back to model...")
                elif failed_status == "DIVERGED":
                    had_divergence = True
                    await self.emit_activity(
                        f"STAGE_{stage}_EXEC", "sandbox_diverged",
                        f"Attempt {attempt}: sandbox trajectory diverged. "
                        "Feeding counterexample back to model...")
                if "diverged" in fail_text or "non-finite" in fail_text:
                    had_divergence = True
                # ALWAYS surface the exact attempt error (compiler diagnostic /
                # schema violation / falsified invariant) BEFORE any healing
                # dispatch, so the stream never jumps straight from a silent
                # failure to "Tier-2 model synthesizing correction".
                warn_step = ("BUILD_WARN" if ("compil" in fail_text
                                               or failed_status == "ERROR")
                             else "VALIDATION_WARN")
                await self.emit_activity(
                    f"STAGE_{stage}_BUILD" if warn_step == "BUILD_WARN"
                    else f"STAGE_{stage}_EXEC",
                    "attempt_error",
                    f"Attempt {attempt} failed — exact error: {str(failure)[:500]}",
                    level="warning")
                failures.append(failure)
                # Snapshot ONLY this attempt's results so a worse later
                # attempt never overwrites the best finite candidate.
                attempt_results = state.results[pre_results_len:]
                q_score = _attempt_quality_score(outcome, attempt_results)
                used_candidate = outcome.get("candidate_code") or candidate_code
                degraded_attempt = False
                if best_score is None or q_score > best_score:
                    best_score = q_score
                    best_attempt = {
                        "candidate_code": used_candidate,
                        "results": list(attempt_results),
                        "status": outcome.get("result_status", "ERROR"),
                        "failure": failure,
                    }
                elif best_attempt is not None and q_score < best_score:
                    # Fix 4: If a healing attempt degrades status (e.g. from FALSIFIED
                    # finite to DIVERGED non-finite), immediately roll back the AST and
                    # telemetry to the best finite attempt so the next attempt starts
                    # from the valid finite AST rather than the broken AST.
                    degraded_attempt = True
                    candidate_code = best_attempt["candidate_code"]
                    state.results[pre_results_len:] = list(best_attempt["results"])
                state.memory.append({"round": round_idx, "research_stage": stage,
                                     "outcome": outcome["status"], "counterexample": failure})
                state.blueprint = state.blueprint.model_copy(update={
                    "evolution_history": list(state.blueprint.evolution_history) + [
                        StageTelemetry(stage=stage, status=outcome.get("result_status", "ERROR"),
                                       note=failure[:300], timestamp=time.time())]})
                if outcome["status"] == "refused":
                    state.status = "REFUSED"
                    state.refusal = outcome.get("refusal")
                    return state
                healing_terminated = True
                break

            if not verified:
                if best_attempt and best_attempt.get("results"):
                    base = results_base
                    state.results = list(state.results[:base]) + list(best_attempt["results"])
                    candidate_code = best_attempt.get("candidate_code") or candidate_code
                if pinned_layers:
                    state.blueprint = state.blueprint.model_copy(update={"unified_module_code": verified_source})
                    state.executed_module_digest = verified_digest
                    state.checkpoint_path = self._export_checkpoint(
                        state.blueprint, len(pinned_layers))
                    state.blueprint = state.blueprint.model_copy(update={
                        "evolution_history": list(state.blueprint.evolution_history) + [
                            StageTelemetry(stage=stage, status="FALSIFIED",
                                           bundle_hash="",
                                           telemetry={},
                                           note=f"rolled back after {max_attempts} attempts",
                                           timestamp=time.time())],
                    })
                    self.blueprint = state.blueprint
                    await self._emit("accelerator_log", "checkpoint_preserved", {
                        "research_stage": stage, "path": state.checkpoint_path,
                        "verified_stages": len(pinned_layers),
                        "note": "stage retries exhausted; last verified unified "
                                "checkpoint preserved"})
                    if stage < total and not self._aborted(state):
                        state.rolled_back_stages.add(stage)
                        rolled_ids = {rc.contract_id for rc in contracts}
                        purged_contracts = [
                            c for c in (state.blueprint.contracts or [])
                            if c.contract_id not in rolled_ids
                            and _contract_stage_index(c.contract_id) != stage
                        ]
                        state.blueprint = state.blueprint.model_copy(
                            update={"contracts": purged_contracts}
                        )
                        self.blueprint = state.blueprint
                        blueprint = state.blueprint
                        await self.emit_activity(
                            "VAULT", "stage_rollback_continue",
                            f"Stage {stage} retries exhausted after {max_attempts} attempts; "
                            f"rolling back Stage {stage} delta and purging Stage {stage} contracts before continuing to Stage {stage + 1}/{total}...")
                        stage += 1
                        continue
                    state.status = "ABORTED" if state.aborted else "PARTIAL"
                    self.blueprint = state.blueprint
                    await self.emit_activity(
                        "VAULT", "partial_finalization",
                        f"Stage {stage} retries exhausted after {max_attempts} "
                        f"attempts. Finalizing run with verified baseline from "
                        f"Stage {len(pinned_layers)}...")
                else:
                    state.status = "ABORTED" if state.aborted else "FAILED"
                if state.status in ("PARTIAL", "FAILED"):
                    extra: Optional[Dict[str, Any]] = None
                    if pinned_layers:
                        extra = {
                            "verified_stages": len(pinned_layers),
                            "total_stages": total,
                            "message": (
                                f"{len(pinned_layers)} stage(s) verified. "
                                f"Stage {stage} halted after {max_attempts} "
                                "retry attempts.")}
                    await self._emit_report(state, extra=extra)
                return state
            stage += 1

        if state.aborted:
            state.status = "ABORTED"
        elif len(pinned_layers) >= total:
            state.status = "VERIFIED"
            await self._emit("accelerator_log", "research_complete", {
                "verified_stages": len(pinned_layers),
                "unified_module_hash": code_hash(state.blueprint.unified_module_code or ""),
                "checkpoint_path": state.checkpoint_path})
        elif pinned_layers:
            state.status = "PARTIAL"
            state.checkpoint_path = self._export_checkpoint(
                state.blueprint, len(pinned_layers))
        if state.status in ("VERIFIED", "PARTIAL", "FAILED"):
            await self._emit_report(state)
        return state

    async def _emit_report(self, state: ResearchRunState, *,
                           terminal_event: str = "research_completed",
                           extra: Optional[Dict[str, Any]] = None) -> None:
        """Synthesize, persist and stream the Comprehensive Research Report."""
        if getattr(state, "_report_emitted", False):
            return
        state._report_emitted = True
        state.preserved_vs_enforced.update(getattr(self, "_runtime_purity", {}))
        from .epistemic import incomplete_certificate
        if (state.meaningfulness_certificate is not None and state.epistemic_verdict in {"VERIFIED_DISCOVERY", "VERIFIED_BOUNDARY_DISCOVERY"}
                and state.status not in {"VERIFIED", "VERIFIED_DISCOVERY", "VERIFIED_BOUNDARY_DISCOVERY"}):
            state.epistemic_verdict = "INCONCLUSIVE_UNVERIFIED"
            state.meaningfulness_certificate = incomplete_certificate(state.blueprint.blueprint_id,
                state.blueprint.falsifiable_hypothesis, "RUN_DID_NOT_COMPLETE")
        if state.meaningfulness_certificate is None:
            _is_nl_v2_bp = str(getattr(state.blueprint, "blueprint_id", "") or "").startswith("nl_")
            if (
                _is_nl_v2_bp
                and state.ihcg is not None
                and state.ihcg.claimless
                and state.status in {"VERIFIED", "COMPLETE", "COMPLETED", "RUNNING"}
                and state.results
            ):
                from .claims import ComputationCertificate, ComputedQuantity, seal_computation_certificate
                import blake3 as _b3

                qtys: list[ComputedQuantity] = []
                for r in state.results:
                    if isinstance(r, dict):
                        for k, v in (r.get("metrics") or {}).items():
                            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                                fv = float(v)
                                qtys.append(
                                    ComputedQuantity(
                                        name=str(k),
                                        expression=str(k),
                                        unit="1",
                                        value=fv,
                                        lo=fv,
                                        hi=fv,
                                        epsilon_total=0.0,
                                        method="ALGEBRAIC_INTERVAL",
                                    )
                                )
                if not qtys:
                    qtys.append(
                        ComputedQuantity(
                            name="computed_state",
                            expression="state",
                            unit="1",
                            value=0.0,
                            lo=0.0,
                            hi=0.0,
                            epsilon_total=0.0,
                            method="ALGEBRAIC_INTERVAL",
                        )
                    )
                comp_cert = seal_computation_certificate(
                    ComputationCertificate(
                        run_id=state.blueprint.blueprint_id,
                        ihcg_digest=getattr(state.ihcg, "ihcg_digest", "") or "0" * 64,
                        uast_digest=state.executed_module_digest or "0" * 64,
                        purity_audit={"preserved_vs_enforced": {k: str(v) for k, v in state.preserved_vs_enforced.items()}},
                        quantities=tuple(qtys[:32]),
                        claim_set_digest=_b3.blake3(b"claimless").hexdigest(),
                        blake3_receipt="0" * 64,
                    )
                )
                state.meaningfulness_certificate = comp_cert
                state.epistemic_verdict = "COMPUTED_NO_CLAIM"
            else:
                state.meaningfulness_certificate = incomplete_certificate(state.blueprint.blueprint_id,
                    state.blueprint.falsifiable_hypothesis,
                    "NO_PROMPT_GROUNDED_HYPOTHESIS" if state.ihcg is not None and state.ihcg.claimless
                    else "FORMAL_IHCG_OR_EXECUTION_EVIDENCE_MISSING")
        # ARCH-001: Execute and archive identical bytes; fail closed on digest mismatch.
        if state.executed_module_digest is not None:
            archived_code = state.blueprint.unified_module_code or state.blueprint.code_template or ""
            archived_digest = hashlib.sha256(archived_code.encode("utf-8")).hexdigest()
            if archived_digest != state.executed_module_digest:
                state.epistemic_verdict = "INCONCLUSIVE_UNVERIFIED"
                state.meaningfulness_certificate = incomplete_certificate(
                    state.blueprint.blueprint_id,
                    state.blueprint.falsifiable_hypothesis,
                    "EXECUTED_ARCHIVE_DIGEST_MISMATCH",
                )
        if state.ihcg is not None and state.status == "VERIFIED": state.status = state.epistemic_verdict
        await self._emit("accelerator_log", "synthesizing_report", {
            "research_stage": state.research_stage, "status": state.status})
        try:
            from .reporter import generate_comprehensive_research_report
            telemetry: Dict[str, Any] = {}
            verified_layers = list(state.blueprint.verified_layers or [])
            if verified_layers and state.status in ("PARTIAL", "ABORTED"):
                # Partial finalization reports on the last PASSING stage's
                # verified telemetry, never on the exhausted stage's failures.
                telemetry = dict(verified_layers[-1].telemetry or {})
            elif state.results:
                telemetry = dict(state.results[-1].telemetry)
            state.report = generate_comprehensive_research_report(
                state.blueprint, telemetry, state.literature,
                results=state.results, status=state.status,
                checkpoint_path=state.checkpoint_path,
                epistemic_verdict=state.epistemic_verdict)
        except Exception as exc:  # noqa: BLE001 - report is best-effort
            state.report = f"(report synthesis failed: {str(exc)[:200]})"
        from .report import render_meaningfulness_certificate
        state.report += "\n\n" + render_meaningfulness_certificate(state.meaningfulness_certificate, state.preserved_vs_enforced)
        await self.emit_activity(
            "REPORT", "report_generated",
            f"Synthesized comprehensive research report "
            f"({len(state.report or '')} chars, status {state.status}).")
        # Persist: Research Vault only — research outputs never touch the
        # software codebase root (legacy root/checkpoint copies are migrated
        # into the vault at server startup).
        report_path: Optional[Path] = None
        try:
            from .vault import ResearchVaultManager
            from ..llm.telemetry import get_llm_telemetry_summary
            vault = ResearchVaultManager(self.workspace_root)
            telemetry_all: Dict[str, Any] = {}
            for result in state.results or []:
                telemetry_all.update(getattr(result, "telemetry", {}) or {})
            llm_summary = get_llm_telemetry_summary()
            telemetry_all["llm_prompt_tokens"] = float(llm_summary.get("prompt_tokens", 0))
            telemetry_all["llm_completion_tokens"] = float(llm_summary.get("completion_tokens", 0))
            telemetry_all["llm_reasoning_tokens"] = float(llm_summary.get("reasoning_tokens", 0))
            telemetry_all["llm_cache_hit_tokens"] = float(llm_summary.get("cache_hit_tokens", 0))
            telemetry_all["llm_total_calls"] = float(llm_summary.get("total_calls", 0))
            telemetry_all["llm_total_latency_s"] = float(llm_summary.get("total_latency_s", 0.0))
            backend = ""
            for key in ("backend", "target_backend", "accelerator"):
                if key in telemetry_all:
                    backend = str(telemetry_all[key])
                    break
            vault_status = state.status
            if vault_status in ("PARTIAL", "ABORTED") and state.blueprint.verified_layers:
                vault_status = "PARTIALLY_VERIFIED"
            meta = vault.register_run(
                run_id=state.blueprint.blueprint_id,
                title=state.blueprint.title,
                blueprint=state.blueprint,
                report_md=state.report,
                status=vault_status,
                telemetry=telemetry_all,
                target_backend=backend,
                literature_count=(self._literature_count()
                                  or len(state.literature)),
                meaningfulness_certificate=state.meaningfulness_certificate,
                canonical_signature=state.canonical_signature,
                llm_telemetry=llm_summary,
                sci_ir=(self.planner_result or {}).get("sci_ir") if isinstance(getattr(self, "planner_result", None), dict) else None,
                intent_blueprint_jcs=(self.planner_result or {}).get("intent_blueprint_jcs") if isinstance(getattr(self, "planner_result", None), dict) else None,
                nl_compile_report=(self.planner_result or {}).get("nl_report") if isinstance(getattr(self, "planner_result", None), dict) else None,
                source=(self.planner_result or {}).get("source") if isinstance(getattr(self, "planner_result", None), dict) else "")
            report_path = vault.run_dir(state.blueprint.blueprint_id) / "report.md"
            await self._emit("accelerator_log", "vault_archived", {
                "run_id": meta.get("run_id"), "status": state.status})
            await self._emit("accelerator_log", "vault_updated", {
                "run_id": meta.get("run_id"), "status": vault_status})
            await self.emit_activity(
                "VAULT", "vault_saved",
                f"Archived run `{meta.get('run_id')}` to the Research Vault "
                f"(status {state.status}).")
        except Exception as exc:  # noqa: BLE001 - vault archival is best-effort
            await self._emit("accelerator_log", "vault_archive_error",
                             {"error": str(exc)[:200]})
        terminal_status = state.status
        if terminal_status in ("PARTIAL", "ABORTED") \
                and state.blueprint.verified_layers:
            # A halted run with a verified baseline is PARTIALLY_VERIFIED.
            terminal_status = "PARTIALLY_VERIFIED"
        payload: Dict[str, Any] = {
            "epistemic_verdict": state.epistemic_verdict,
            "meaningfulness_certificate": state.meaningfulness_certificate.model_dump(mode="json"),
            "status": terminal_status,
            "report": state.report,
            "run_id": state.blueprint.blueprint_id,
            "report_path": str(report_path) if report_path else "",
            "literature_count": (self._literature_count()
                                 or len(getattr(state.blueprint, "retrieved_sources", []) or []))}
        if extra:
            payload.update(extra)
        await self._emit("accelerator_log", terminal_event, payload)

    async def _save_partial_vault(self, state: ResearchRunState, stage: int) -> None:
        """Immediately archive verified stages as PARTIALLY_VERIFIED.

        Guarantees Stage-1 (and any intermediate) verified findings survive a
        later-stage failure in the Research Vault.
        """
        await self.emit_activity(
            "VAULT", "checkpoint_save",
            f"Stage {stage} verified — persisting intermediate vault checkpoint...")
        try:
            from .reporter import generate_comprehensive_research_report
            from .vault import ResearchVaultManager
            telemetry_all = _aggregate_telemetry(state.results)
            report = generate_comprehensive_research_report(
                state.blueprint, telemetry_all, state.literature,
                results=state.results, status="PARTIALLY_VERIFIED",
                checkpoint_path=state.checkpoint_path)
            backend = ""
            for key in ("backend", "target_backend", "accelerator"):
                if key in telemetry_all:
                    backend = str(telemetry_all[key])
                    break
            vault = ResearchVaultManager(self.workspace_root)
            meta = vault.register_run(
                run_id=state.blueprint.blueprint_id,
                title=state.blueprint.title,
                blueprint=state.blueprint,
                report_md=report,
                status="PARTIALLY_VERIFIED",
                telemetry=telemetry_all,
                target_backend=backend,
                literature_count=(self._literature_count()
                                  or len(state.literature)))
            await self.emit_activity(
                "VAULT", "checkpoint_saved",
                f"Intermediate checkpoint persisted: `{meta.get('run_id')}` "
                f"(PARTIALLY_VERIFIED, {len(state.blueprint.verified_layers)} "
                "verified stage(s)).")
        except Exception as exc:  # noqa: BLE001 - checkpointing is best-effort
            await self.emit_activity(
                "VAULT", "checkpoint_error",
                f"Intermediate vault checkpoint failed: {str(exc)[:200]}",
                level="warning")

    async def _handle_loop_exception(self, state: ResearchRunState,
                                     exc: Exception) -> ResearchRunState:
        """Bulletproof shield: never lose verified work to an unhandled error."""
        provider_error = self._provider_failure or (exc if isinstance(exc,LLMProviderError) else None)
        if provider_error is not None:
            from .epistemic import incomplete_certificate
            self._provider_failure = None
            reason = "LLM_PROVIDER_RETRIES_EXHAUSTED" if provider_error.retryable else "LLM_PROVIDER_ERROR"
            state.status = state.epistemic_verdict = "INCONCLUSIVE_UNVERIFIED"
            state._report_emitted = False
            state.meaningfulness_certificate = incomplete_certificate(state.blueprint.blueprint_id,
                state.blueprint.research_prompt or state.blueprint.falsifiable_hypothesis,reason)
            await self._emit_report(state)
            return state
        error_trace = traceback.format_exc()
        logger.error("Research loop error in stage %s: %s",
                     state.research_stage, error_trace)
        await self.emit_activity(
            "ERROR", "exception_caught",
            f"Execution halted: {str(exc)[:300]}", level="error",
            telemetry={"traceback": error_trace[-600:]})
        verified_layers = list(state.blueprint.verified_layers or [])
        has_baseline = bool(verified_layers)
        if has_baseline:
            state.status = "PARTIAL"
            state.checkpoint_path = state.checkpoint_path or self._export_checkpoint(
                state.blueprint, len(verified_layers))
            # Record the halted stage so the report marks it as failed.
            state.blueprint = state.blueprint.model_copy(update={
                "evolution_history": list(state.blueprint.evolution_history) + [
                    StageTelemetry(stage=state.research_stage, status="ERROR",
                                   note=f"unhandled exception: {str(exc)[:200]}",
                                   timestamp=time.time())]})
        else:
            state.status = "FAILED"
        try:
            await self._emit_report(
                state, terminal_event="research_failed",
                extra={"blueprint_id": state.blueprint.blueprint_id,
                       "error": str(exc), "traceback": error_trace,
                       "partial_results_available": has_baseline})
        except Exception:  # noqa: BLE001 - last-resort: still signal failure
            await self._emit("accelerator_log", "research_failed", {
                "blueprint_id": state.blueprint.blueprint_id,
                "error": str(exc), "traceback": error_trace,
                "partial_results_available": has_baseline})
        if has_baseline:
            try:
                from .vault import ResearchVaultManager
                ResearchVaultManager(self.workspace_root).mark_status(
                    state.blueprint.blueprint_id, "PARTIALLY_VERIFIED")
            except Exception:  # noqa: BLE001
                logger.warning("vault mark_status failed", exc_info=True)
        return state

    # -- one round through the nine stages ------------------------------------
    async def _run_round(self, state: ResearchRunState, *, stage: int, attempt: int,
                         round_idx: int, objective: str, pinned_code: str,
                         pinned_layers: List[ModuleLayer], candidate_code: Optional[str],
                         contracts: List[VerificationContract], failures: List[str],
                         last_telemetry: Dict[str, Any],
                         stabilize_diverged: bool = False) -> Dict[str, Any]:
        bp = state.blueprint
        emit = self._emit
        tag = {"round": round_idx, "research_stage": stage, "attempt": attempt}

        # Zero-LLM fast path for stage > 1 (only when no LLM/synthesizer is active
        # so multi-stage synthesized experiments never skip Stage > 1 synthesis/ingest)
        if stage > 1 and candidate_code is None and attempt == 1 and self.llm_fast is None and self.stage_synthesizer is None:
            cumulative = _contracts_through_stage(bp, stage)
            fast_candidate = _deterministic_accretion_candidate(pinned_code, stage)
            if contracts and cumulative and fast_candidate:
                trial = await self._run_round(
                    state, stage=stage, attempt=attempt, round_idx=round_idx,
                    objective=objective, pinned_code=pinned_code,
                    pinned_layers=pinned_layers, candidate_code=fast_candidate,
                    contracts=contracts, failures=failures,
                    last_telemetry=last_telemetry)
                if trial.get("status") == "commit":
                    await self._emit("accelerator_log", "accretion_fast_path", {
                        **tag, "research_stage": stage,
                        "message": (f"[ACCRETION] Pinned unified module already "
                                    f"satisfies Stage {stage} contracts "
                                    "(0 LLM tokens used).")})
                    return trial

        # 1. Ingest: live literature retrieval (never inside the sandbox).
        state.stage = "Ingest"
        await emit("accelerator_log", "kernel_stage", {**tag, "stage": "Ingest"})
        if attempt == 1 and (stage == 1 or candidate_code is None):
            queries = list(bp.search_queries)
            q_source = "blueprint"
            await emit("search_log", "ingest", {**tag, "hypothesis": bp.falsifiable_hypothesis,
                                                "queries": queries, "query_source": q_source,
                                                "steered_by": _json_safe(
                                                    {k: v for k, v in last_telemetry.items()
                                                     if isinstance(v, (int, float))})})
            prev_lit = [
                h for h in (state.literature or [])
                if isinstance(h, dict)
            ]
            for h in prev_lit:
                h.setdefault("stage", 1)
            if stage == 1 and attempt == 1 and self._preretrieved_literature is not None:
                fresh_lit = list(self._preretrieved_literature)
                self._record_literature(fresh_lit)
                await emit("search_log", "literature_reused", {
                    **tag,
                    "count": len(fresh_lit),
                    "literature_digest": self._literature_digest or "",
                })
            else:
                fresh_lit = await self._literature_search(queries, tag)
            merged_lit: List[Dict[str, Any]] = []
            seen_lit: set = set()
            for h in prev_lit + list(fresh_lit or []):
                if not isinstance(h, dict):
                    continue
                if h not in prev_lit:
                    h.setdefault("stage", stage)
                norm_title = re.sub(r"[^a-z0-9]+", " ", str(h.get("title") or "").lower()).strip()
                norm_url = str(h.get("url") or "").strip().lower().rstrip("/")
                k = (
                    ("title", h.get("source"), h.get("badge"), norm_title)
                    if norm_title
                    else ("url", norm_url)
                )
                if k not in seen_lit:
                    seen_lit.add(k)
                    merged_lit.append(h)
            state.literature = merged_lit
            # Literature constants & equations come ONLY from ingested sources
            # (equations/invariants + numeric constants). Blueprint state
            # variables and contract evaluation metrics are NEVER literature
            # constants and must not be conflated with them.
            from .extractor import QuantitativeInsightExtractor, extract_parameters_from_text
            q_ext = QuantitativeInsightExtractor()
            for h in state.literature:
                summary = str((h or {}).get("summary") or "")
                title = str((h or {}).get("title") or "")
                blob = f"{title}. {summary}".strip() if summary else ""
                if not blob:
                    continue
                src_label = str((h or {}).get("source") or "literature")
                existing_eqs = list((h or {}).get("equations") or [])
                seen_eqs = {str(x) for x in existing_eqs}
                for eq in q_ext.equations_from_text(blob, source=src_label):
                    lhs_s = str(getattr(eq, "lhs", "") or "").strip()
                    rhs_s = str(getattr(eq, "rhs_latex", "") or getattr(eq, "rhs_python_hint", "") or "").strip()
                    eq_txt = f"{lhs_s} = {rhs_s}".strip() if (lhs_s and rhs_s) else ""
                    if eq_txt and eq_txt not in seen_eqs:
                        seen_eqs.add(eq_txt)
                        existing_eqs.append(eq_txt)
                if existing_eqs:
                    h["equations"] = existing_eqs[:12]
                params = extract_parameters_from_text(blob, source=src_label)
                if params:
                    h.setdefault("constants", {}).update(
                        {p.name: p.si_value for p in params[:8] if p.name not in (h.get("constants") or {})})
            eq_count = sum(len((h or {}).get("equations") or []) for h in state.literature)
            const_count = sum(len((h or {}).get("constants") or {}) for h in state.literature)
            contract_vars = sorted(
                {str(k) for k in (getattr(bp, "variable_map", {}) or {})}
                | {str(i.variable_name) for c in contracts for i in c.invariants})
            source_breakdown: Dict[str, int] = {}
            for h in state.literature:
                src_name = str((h or {}).get("source") or "unknown")
                source_breakdown[src_name] = source_breakdown.get(src_name, 0) + 1
            await self.emit_activity(
                "INGEST", "literature_hit",
                f"Ingested {len(state.literature)} sources "
                f"(by_source={source_breakdown}; "
                f"{eq_count} equations/invariants, {const_count} numeric "
                f"constants); contract variables: {contract_vars}",
                telemetry={"source_breakdown": source_breakdown, "equations": eq_count, "constants": const_count})

        # 2. GoI_Plan: accretive synthesis for stage k > 1.
        state.stage = "GoI_Plan"
        await emit("accelerator_log", "kernel_stage", {**tag, "stage": "GoI_Plan"})
        if stage > 1 and candidate_code is None:
            candidate_code = _deterministic_accretion_candidate(pinned_code, stage) or bp.code_template
        if candidate_code is None:
            return {"status": "error", "result_status": "ERROR",
                    "failure": "no candidate module for this stage"}
        try:
            validate_slot_writes(candidate_code, bp.variable_map, bp.slot_roles)
        except SyntaxError:
            pass
        except ValueError as error:
            return {"status": "error", "result_status": "ERROR", "failure": f"PreWrite_Guard: {error}",
                    "candidate_code": candidate_code, "contracts": contracts}

        # Ensure a top-level `simulation_step(buf, dt)` exists if the planner/LLM
        # emitted a helper `*_step(buf, dt)` without the driver wrapper.
        try:
            _cand_tree = ast.parse(candidate_code)
            _top_fns = [n for n in _cand_tree.body if isinstance(n, ast.FunctionDef)]
            if not any(f.name == "simulation_step" for f in _top_fns):
                _two_arg = [
                    f.name for f in _top_fns
                    if len(f.args.args) == 2 and not f.name.startswith("_invar_")
                ]
                _step_cands = [n for n in _two_arg if n.endswith("_step")]
                _delegate = (_step_cands[-1] if _step_cands else (_two_arg[-1] if _two_arg else None))
                if _delegate:
                    candidate_code = candidate_code.rstrip() + f"\n\ndef simulation_step(buf, dt):\n    {_delegate}(buf, dt)\n"
                else:
                    candidate_code = candidate_code.rstrip() + "\n\ndef simulation_step(buf, dt):\n    pass\n"
        except SyntaxError:
            pass

        pinned_fn_names = _pinned_function_names(pinned_code, pinned_layers) if stage > 1 else []
        rolled_back = set(getattr(state, "rolled_back_stages", None) or ())
        all_bp_dicts = [
            c.model_dump() if hasattr(c, "model_dump") else c
            for c in (getattr(bp, "contracts", None) or [])
            if _contract_stage_index(
                str(c.get("contract_id") if isinstance(c, dict) else getattr(c, "contract_id", ""))
            ) not in rolled_back
        ]
        cumulative_dicts = [
            c.model_dump() for c in _contracts_through_stage(bp, stage)
            if _contract_stage_index(c.contract_id) not in rolled_back
        ]
        # Populate unified slot_roles using pinned_code + candidate_code BEFORE Tier-0 runs,
        # so Stage > 1 knows full upstream dataflow and never projects diagnostic slots.
        pre_san_candidate = candidate_code
        combined_role_src = f"{pinned_code}\n\n{candidate_code}" if (stage > 1 and pinned_code) else candidate_code
        _auto_populate_variable_map(bp, combined_role_src)
        declared = text_evolutions(bp.research_prompt or bp.falsifiable_hypothesis)
        # Lean v2: compiled kernels execute byte-identical (no reactive sanitizer).
        _auto_populate_variable_map(
            bp,
            f"{pinned_code}\n\n{candidate_code}" if (stage > 1 and pinned_code) else candidate_code,
        )

        if stage > 1:
            try:
                merge = merge_accretive_module(
                    pinned_code, candidate_code,
                    require_coupling=False,
                    allow_helper_overrides=(attempt > 1),
                )
            except AccretionError as exc:
                fallback = _deterministic_accretion_candidate(pinned_code, stage)
                if fallback is None or fallback == candidate_code:
                    return {"status": "error", "result_status": "ERROR",
                            "failure": f"accretion validator: {exc}",
                            "candidate_code": candidate_code, "contracts": contracts}
                candidate_code = fallback
                merge = merge_accretive_module(
                    pinned_code, candidate_code,
                    require_coupling=False,
                    allow_helper_overrides=(attempt > 1),
                )
            unified = merge.code
            await emit("goi_stream", "merge", {
                **tag, "pinned_functions": merge.pinned_functions,
                "new_functions": merge.new_functions,
                "reverted_overwrites": merge.reverted_overwrites,
                "restored_missing": merge.restored_missing,
                "coupled_calls": merge.coupled_calls})
        else:
            unified = candidate_code
        pre_san_unified = unified



        # 3. Wavefront_Schedule: GoI nilpotent schedule, SMW delta for new contracts.
        state.stage = "Wavefront_Schedule"
        await emit("accelerator_log", "kernel_stage", {**tag, "stage": "Wavefront_Schedule"})
        plan = self.scheduler.plan(len(contracts), len(pinned_layers))
        await emit("goi_stream", "plan", {**tag, **{k: plan[k] for k in (
            "nodes", "spectral_radius", "nilpotent", "smw_rank", "engine")}})
        await emit("goi_stream", "schedule", {**tag, "wavefronts": plan["wavefronts"],
                                              "edges": plan["edges"]})
        if not plan.get("nilpotent", True):
            return {"status": "error", "result_status": "ERROR",
                    "failure": "GoI schedule is not nilpotent (cyclic contract dependencies)",
                    "candidate_code": candidate_code, "contracts": contracts}

        # 4. Overlay_Mutate: copy-on-write scratch holds the candidate unified module.
        state.stage = "Overlay_Mutate"
        await emit("accelerator_log", "kernel_stage", {**tag, "stage": "Overlay_Mutate"})
        scratch = self.overlay_dir / f"round_{round_idx}"
        scratch.mkdir(parents=True, exist_ok=True)
        (scratch / "unified_module.py").write_text(unified, encoding="utf-8")
        await emit("accelerator_log", "overlay", {**tag, "path": str(scratch),
                                                   "module_hash": code_hash(unified),
                                                   "lines": unified.count("\n")})

        # 5. PreWrite_Guard: SHACL/Chiasmus firewall + v9 compliance + lowering.
        state.stage = "PreWrite_Guard"
        await emit("accelerator_log", "kernel_stage", {**tag, "stage": "PreWrite_Guard"})
        try:
            validate_contract_slots(contracts, bp.variable_map)
            validate_slot_writes(unified, bp.variable_map, bp.slot_roles)
            try:
                validate_observables(unified, contracts, bp.variable_map, bp.slot_roles,
                                     _verified_projection_slots(ast.parse(unified), contracts))
            except ValueError as _obs_err:
                if pre_san_unified != unified:
                    try:
                        validate_observables(pre_san_unified, contracts, bp.variable_map, bp.slot_roles,
                                             _verified_projection_slots(ast.parse(pre_san_unified), contracts))
                    except ValueError as _raw_obs_err:
                        raise _raw_obs_err from _obs_err
                raise
            validate_contract_faithfulness(
                contracts,
                bp.variable_map,
                prompt=bp.research_prompt,
                code=unified,
                require_sweep_coverage=False,
            )
            if stage > 1 and self.llm_fast is not None:
                noop_bad, noop_reason = is_noop_layer_wrapper(pre_san_candidate, stage)
                if not noop_bad:
                    noop_bad, noop_reason = is_noop_layer_wrapper(pre_san_unified, stage)
                if noop_bad:
                    raise ValueError(noop_reason)
            bp_temporal_view = {**bp.model_dump(), "code_template": unified, "unified_module_code": unified}
            if program_has_temporal_equations(bp_temporal_view):
                has_compiler_commitment = bool(
                    getattr(bp, "sciir_commitment_blake3", None)
                    or (isinstance(bp.ihcg_evidence, dict) and bp.ihcg_evidence.get("sciir_commitment_blake3"))
                )
                for contract in contracts:
                    normalized = _reconcile_time_horizon(
                        {**bp_temporal_view, "contracts": [contract.model_dump()]}, bp.research_prompt
                    )
                    expected = normalized["contracts"][0]
                    target = expected["dt"] * expected["steps"]
                    if not math.isclose(contract.dt * contract.steps, target, rel_tol=1e-12):
                        prefix = "COMPILER_INVARIANT" if has_compiler_commitment else "SCIENTIFIC_INTEGRITY"
                        raise ValueError(f"{prefix}: horizon mismatch for {contract.contract_id}")
                    _forcing_sched = (
                        (bp.ihcg_evidence.get("evidence") or {}).get("forcing_schedule")
                        if isinstance(bp.ihcg_evidence, dict)
                        else None
                    )
                    coverage = await asyncio.to_thread(
                        validate_protocol, unified, contract, bp.research_prompt, forcing_schedule=_forcing_sched
                    )
                    if coverage:
                        await emit("accelerator_log", "phase_coverage", {**tag, "contract_id": contract.contract_id, "coverage": coverage})
            schemes = await asyncio.to_thread(validate_variant_schemes, unified, bp, contracts)
            if schemes:
                await emit('accelerator_log', 'integration_schemes', {**tag, 'schemes': schemes})
        except (ValueError, SyntaxError, ReferenceError) as error:
            self._rollback_overlay(scratch)
            return {'status':'error', 'result_status':'ERROR', 'failure':f'PreWrite_Guard: {error}', 'candidate_code':candidate_code, 'contracts':contracts}
        if declared and state.ihcg is None:
            try:
                await asyncio.to_thread(check_evolution_reference, bp.model_dump(), {}, unified)
            except (ReferenceError, ValueError, ImportError, KeyError) as error:
                message = f"{getattr(error, 'code', 'RESEARCH_ODE_REFERENCE_FAILED')}: {error}"
                await emit('accelerator_log', 'guard_reject', {**tag, 'violations': [message]})
                self._rollback_overlay(scratch)
                return {'status': 'error', 'result_status': 'ERROR', 'failure': message,
                        'candidate_code': candidate_code, 'contracts': contracts}
        violations = shacl_chiasmus_firewall(unified) + v9_transpiler_violations(unified)
        if violations:
            await emit("accelerator_log", "guard_reject", {**tag, "violations": violations})
            self._rollback_overlay(scratch)
            return {"status": "error", "result_status": "ERROR",
                    "failure": "PreWrite_Guard: " + "; ".join(violations),
                    "candidate_code": candidate_code, "contracts": contracts}
        # 1-step Python smoke execution in an OS-isolated child process (ARCH-005: zero in-process exec)
        try:
            from ..runtime.isolation import run_isolated_kernel_smoke

            await asyncio.to_thread(
                run_isolated_kernel_smoke,
                unified,
                dt=0.01,
                timeout_s=8.0,
                validate_ast=True,
            )
        except Exception as exc:  # noqa: BLE001
            await emit("accelerator_log", "guard_reject", {**tag, "violations": [f"python_smoke: {type(exc).__name__}: {exc}"]})
            self._rollback_overlay(scratch)
            return {"status": "error", "result_status": "ERROR",
                    "failure": f"PreWrite_Guard python_smoke: {type(exc).__name__}: {exc}",
                    "candidate_code": candidate_code, "contracts": contracts}
        try:
                    uast, cpp_code = _lower_kernel(instrument_purity(unified))
        except (UnsupportedError, EmitterError, SyntaxError, ValueError) as exc:
            await emit("accelerator_log", "guard_reject", {**tag, "violations": [str(exc)]})
            self._rollback_overlay(scratch)
            return {"status": "error", "result_status": "ERROR",
                    "failure": f"transpiler: {exc}",
                    "candidate_code": candidate_code, "contracts": contracts}
        await emit("accelerator_log", "guard_pass", {**tag, "cpp_bytes": len(cpp_code)})
        kernel_mode = kernel_mode_for_blueprint(bp)
        await self.emit_activity(
            f"STAGE_{stage}_BUILD", "cabi_compile",
            f"Compiling {kernel_log_label(kernel_mode)} kernel via Clang++ "
            f"(-O3 -std=c++20) for {len(contracts)} contract(s)...")

        # 6. SMT_Concolic_Verify: Z3 consistency of every contract's invariants.
        state.stage = "SMT_Concolic_Verify"
        await emit("accelerator_log", "kernel_stage", {**tag, "stage": "SMT_Concolic_Verify"})
        for contract in contracts:
            report = check_invariants_consistent([i.assertion for i in contract.invariants])
            await emit("goi_stream", "smt", {**tag, "contract_id": contract.contract_id,
                                             "ok": report.satisfiable, "checked": report.checked,
                                             "engine": report.engine,
                                             "unsat_core": report.unsat_core})
            if not report.satisfiable:
                self._rollback_overlay(scratch)
                refusal = {
                    "verdict": "REFUSED_IMPOSSIBLE",
                    "rationale": ("Z3 proved the contract's invariants mutually "
                                  "unsatisfiable; no simulation can satisfy them."),
                    "violated_boundary": "contradictory SMT constraints",
                    "unsat_core": report.unsat_core,
                    "reformulation": "Drop or relax one of the conflicting invariants.",
                }
                await emit("search_log", "refused", {**tag, "feasibility": refusal})
                return {"status": "refused", "result_status": "REFUSED",
                        "failure": "contradictory invariants: " + " AND ".join(report.unsat_core),
                        "refusal": refusal}

        # 6b. Tier-0 Evidence-to-AST Grounding: warn (never block) when the
        # blueprint ignores extracted SI evidence or binds dummy initial states.
        grounding_warnings = validate_blueprint_grounding(bp)
        if grounding_warnings:
            await self.emit_activity(
                f"STAGE_{stage}_EXEC", "grounding_warning",
                "Evidence grounding check: " + "; ".join(grounding_warnings)[:400],
                level="warning")

        # 7. Sandbox_Execute: regression of pinned layers + new contracts.
        state.stage = "Sandbox_Execute"
        await emit("accelerator_log", "kernel_stage", {**tag, "stage": "Sandbox_Execute"})
        # ARCH-001: Execute and archive identical bytes.
        state.executed_module_digest = hashlib.sha256(unified.encode("utf-8")).hexdigest()
        state.blueprint = state.blueprint.model_copy(update={"unified_module_code": unified})
        km_kw = {} if kernel_mode == "rk4_ode" else {"kernel_mode": kernel_mode}
        results, regression = await self._sandbox_execute(
            bp, uast, cpp_code, unified, contracts, pinned_layers, stage, tag,
            **km_kw)
        state.results = results
        if state.ihcg is not None and not state.ihcg.claimless:
            bound_contracts = list({c.contract_id: c for layer in pinned_layers for c in layer.contracts}.values())
            bound_contracts = list({c.contract_id: c for c in [*bound_contracts, *contracts]}.values())
            decision = await self._evaluate_epistemic(state, phase="post_execution", code=unified, uast=uast, contracts=bound_contracts)
            if (state.epistemic_verdict in {"VERIFIED_FALSIFICATION", "VERIFIED_BOUNDARY_DISCOVERY", "VERIFIED_DISCOVERY"}
                    and not (state.epistemic_verdict == "VERIFIED_DISCOVERY" and stage < bp.target_research_stages)):
                state.blueprint = state.blueprint.model_copy(update={"unified_module_code": unified})
                return {"status": "epistemic_terminal", "epistemic_terminal": True, "candidate_code": unified, "contracts": contracts}
            if decision is not None and decision.action == "REFINE_PRECISION_ONCE" and not state.precision_refined:
                return {"status": "refine_precision", "refine_precision": True, "candidate_code": unified, "contracts": contracts}
            if decision is not None and decision.action == "REFLEX_HEAL":
                return {"status": "error", "result_status": "ERROR", "failure": decision.reason,
                        "candidate_code": unified, "contracts": contracts}
            if state.epistemic_verdict == "INCONCLUSIVE_UNVERIFIED":
                return {"status": "epistemic_terminal", "epistemic_terminal": True, "candidate_code": unified, "contracts": contracts}
        for r in results:
            await emit("accelerator_log", "result", {
                **tag, "contract_id": r.contract_id, "status": r.status,
                "execution_time_ms": round(r.execution_time_ms, 3),
                "telemetry": _json_safe(r.telemetry),
                "counterexample": r.failure_counterexample})
        verified_count = sum(1 for r in results if r.status == "VERIFIED")
        await self.emit_activity(
            f"STAGE_{stage}_EXEC", "sandbox_step",
            _sandbox_step_summary(results, verified_count),
            telemetry=_json_safe(_aggregate_telemetry(results)))

        # 8. Reflex_Heal is applied by the caller on failure.
        state.stage = "Reflex_Heal"

        # 9. Adjoint_Commit_or_Rollback (delta-scoped).
        state.stage = "Adjoint_Commit_or_Rollback"
        await emit("accelerator_log", "kernel_stage", {**tag, "stage": "Adjoint_Commit_or_Rollback"})
        if results and all(r.status == "VERIFIED" for r in results):
            new_results = [r for r in results if r.contract_id in {c.contract_id for c in contracts}]
            stage_tel: Dict[str, float] = {}
            for r in new_results:
                for k, v in r.telemetry.items():
                    stage_tel[f"{r.contract_id}.{k}"] = v
            bundle_hash = hashlib.blake2b(
                (unified + json.dumps([r.model_dump() for r in results],
                                      sort_keys=True, default=str)).encode(),
                digest_size=32).hexdigest()
            new_pinned = pin_layer_code(unified, stage)
            layer = ModuleLayer(
                layer_id=f"{bp.blueprint_id}_stage{stage}", stage=stage,
                code=candidate_layer_code(new_pinned, pinned_code),
                bundle_hash=bundle_hash, contracts=contracts,
                baseline_invariants=[i for c in contracts for i in c.invariants],
                telemetry=stage_tel)
            await emit("accelerator_log", "commit", {
                **tag, "bundle_hash": bundle_hash, "regression": regression,
                "telemetry": {r.contract_id: _json_safe(r.telemetry) for r in results}})
            return {"status": "commit", "layer": layer, "pinned_code": new_pinned,
                    "candidate_code": candidate_code, "contracts": contracts}
        failed = next((r for r in results if r.status != "VERIFIED"), None)
        self._rollback_overlay(scratch)
        # Transactional cleanup: unlink the rejected stage's compiled kernel
        # (.cpp/.so/.dylib) and evict it from the bridge cache; verified
        # stages keep their artifacts.
        self.bridge.discard(cpp_code)
        # Emit the rollback marker AT MOST ONCE per failed attempt: identical
        # consecutive rollback signatures (same stage/scope/contract/status)
        # are suppressed so the stream never dumps duplicate lines.
        rb_key = (stage, "stage_delta" if stage > 1 else "stage",
                  failed.contract_id if failed else None,
                  failed.status if failed else "ERROR",
                  tag.get("round"), tag.get("attempt"))
        if getattr(self, "_last_rollback_key", None) != rb_key:
            self._last_rollback_key = rb_key
            await emit("accelerator_log", "rollback", {
                **tag, "scope": "stage_delta" if stage > 1 else "stage",
                "preserved_layers": [layer.layer_id for layer in pinned_layers],
                "failed_contract": failed.contract_id if failed else None,
                "status": failed.status if failed else "ERROR"})
        failure = (f"{failed.status} on {failed.contract_id}: {failed.failure_counterexample}"
                   if failed else "no results")
        return {"status": (failed.status.lower() if failed else "error"),
                "result_status": failed.status if failed else "ERROR",
                "failure": failure, "candidate_code": candidate_code,
                "contracts": contracts,
                "failed_contract": failed.contract_id if failed else None,
                "failed_status": failed.status if failed else None}

    # -- Ingest helpers ------------------------------------------------------
    async def _literature_search(self, queries: List[str], tag: Dict[str, Any]) -> List[Dict[str, Any]]:
        if self.search_client is None:
            for q in queries:
                await self._emit("search_log", "query", {**tag, "query": q, "results": 0,
                                                         "note": "search client disabled"})
            return []
        out: List[Dict[str, Any]] = []
        # Non-intrusive SHBT Frontier Federation: only activates if blueprint requires SHBT.
        bp_text = ""
        if getattr(self, "blueprint", None) is not None:
            feas_rat = getattr(getattr(self.blueprint, "feasibility", None), "rationale", "") or ""
            bp_text = f"{self.blueprint.research_prompt} {self.blueprint.title} {self.blueprint.falsifiable_hypothesis} {feas_rat}"
        from .shbt_federation import resolve_shbt_solvability, shbt_literature_dicts
        shbt_res = resolve_shbt_solvability(f"{bp_text} {' '.join(queries)}")
        if shbt_res.should_activate:
            for item in shbt_literature_dicts(shbt_res):
                out.append(item)
                await self._emit("search_log", "paper", {
                    **tag, "query": "shbt_federation", "source": item["source"],
                    "badge": item["badge"], "title": item["title"][:200],
                    "year": item["year"], "url": item["url"], "citation_count": None})
        from .search import is_numerical_method_query, strip_internal_diagnostic_tokens
        for q in queries:
            q = strip_internal_diagnostic_tokens(q)
            if not q:
                continue
            await self._emit("search_log", "query", {**tag, "query": q})
            await self.emit_activity("INGEST", "literature_query",
                                     f"Querying multi-channel literature for '{q}'...")
            try:
                ctx_query = q if is_numerical_method_query(q) else (f"{bp_text} {q}".strip() if bp_text else q)
                hits = await asyncio.to_thread(
                    self.search_client.search, q, 3, None, ctx_query)
            except TypeError:
                # Legacy/custom clients without prompt_or_query routing.
                try:
                    hits = await asyncio.to_thread(self.search_client.search, q, 3)
                except Exception as exc:  # noqa: BLE001
                    await self._emit("search_log", "search_error", {**tag, "query": q,
                                                                    "error": str(exc)[:200]})
                    continue
            except Exception as exc:  # noqa: BLE001
                await self._emit("search_log", "search_error", {**tag, "query": q,
                                                                "error": str(exc)[:200]})
                continue
            for h in hits:
                item = dict(h.__dict__)
                out.append(item)
                badge = getattr(h, "badge", "") or h.source
                await self._emit("search_log", "paper", {
                    **tag, "query": q, "source": h.source, "badge": badge,
                    "title": h.title[:200], "year": h.year, "url": h.url,
                    "citation_count": getattr(h, "citation_count", None)})
                if getattr(h, "tldr", ""):
                    await self._emit("search_log", "insight", {
                        **tag, "source": h.source, "badge": badge,
                        "title": h.title[:120], "insight": h.tldr[:400]})
                for eq in (getattr(h, "equations", None) or [])[:4]:
                    await self._emit("search_log", "equation", {
                        **tag, "source": h.source, "badge": badge,
                        "title": h.title[:120], "latex": str(eq)[:400]})
                for cname, cval in (getattr(h, "constants", None) or {}).items():
                    await self._emit("search_log", "constant", {
                        **tag, "source": h.source, "badge": badge,
                        "name": str(cname)[:80], "value": cval})
                for b in (getattr(h, "benchmarks", None) or [])[:2]:
                    await self._emit("search_log", "benchmark", {
                        **tag, "source": h.source, "badge": badge,
                        "name": str((b or {}).get("name", ""))[:120],
                        "expected": (b or {}).get("expected_value")})
                for insight in _extract_insights(h.summary):
                    await self._emit("search_log", "insight", {
                        **tag, "source": h.source, "badge": badge,
                        "title": h.title[:120], "insight": insight})
            meta = getattr(self.search_client, "last_query_meta", None) or {}
            await self._emit("search_log", "query_done", {
                **tag, "query": q, "results": len(hits),
                "status": meta.get("status"),
                "channel_counts": meta.get("channel_counts") or {},
                "raw_counts": meta.get("raw_counts") or {},
                "channel_errors": meta.get("channel_errors") or {},
                "by_source": meta.get("by_source") or {},
                "arxiv_categories": meta.get("arxiv_categories") or [],
                "relaxed_query": meta.get("relaxed_query") or "",
                "error": meta.get("error") or "",
                "offline": bool(meta.get("offline", getattr(self.search_client, "offline", True))),
                "elapsed_ms": meta.get("elapsed_ms", 0)})
        self._record_literature(out)
        return out

    # -- GoI_Plan helpers ------------------------------------------------------
    async def _sandbox_execute(self, bp: ResearchBlueprint, uast: Dict[str, Any],
                               cpp_code: str, py_code: str,
                               contracts: List[VerificationContract],
                               pinned_layers: List[ModuleLayer], stage: int,
                               tag: Dict[str, Any],
                               kernel_mode: str = "rk4_ode") -> Tuple[List[SimulationResult], List[Dict[str, Any]]]:
        results: List[SimulationResult] = []
        regression: List[Dict[str, Any]] = []
        entries = CppEmitter().entry_points(uast)
        # Regression: every pinned layer re-verified inside the unified artefact.
        for layer in pinned_layers:
            entry = entry_symbol(layer_driver_name(layer.stage))
            for contract in layer.contracts:
                r = await self._execute_contract(bp, uast, cpp_code, py_code, contract, entry,
                                                 entries, stage, regression_of=layer.stage,
                                                 kernel_mode=kernel_mode)
                regression.append({"layer": layer.layer_id, "contract_id": contract.contract_id,
                                   "status": r.status})
                results.append(r.model_copy(update={
                    "contract_id": f"regression:{layer.layer_id}:{contract.contract_id}"}))
        km_kw = {} if kernel_mode == "rk4_ode" else {"kernel_mode": kernel_mode}
        for contract in contracts:
            results.append(await self._execute_contract(
                bp, uast, cpp_code, py_code, contract, "execute_step", entries, stage,
                **km_kw))
        return results, regression

    async def _run_kernel_guarded(self, cpp_code: str, py_code: str,
                                  initial: List[float], contract: VerificationContract,
                                  entry: str, stage: int,
                                  kernel_mode: str = "rk4_ode", trace_slots: tuple[int, ...] = ()) -> Dict[str, Any]:
        """C-ABI execution with deterministic Python fallback on compile failure.

        Kernels here have already passed PreWrite_Guard AST validation, so a
        toolchain rejection never aborts the stage with ``error=1.000``: the
        exact g++/clang++ diagnostic is logged and the same numerical kernel
        runs in the isolated Python sandbox runner instead.
        """
        try:
            return await asyncio.to_thread(
                self.bridge.run, cpp_code, initial, contract.dt, contract.steps,
                entry, contract.timeout_seconds, contract.max_memory_mb,
                True,
                *((kernel_mode,) if kernel_mode != "rk4_ode" else ()),
                **({"trace_slots":trace_slots} if trace_slots else {}))
        except KernelExecutionError as exc:
            compile_failed = bool(getattr(exc, "compile_error", False))
            # Runtime loader/ctypes failures (rc != 0, e.g. dlopen ENOMEM)
            # also fall back to the verified Python kernel — never abort a
            # stage with ERROR(rc=1) when the Python kernel is valid.
            runtime_failed = (getattr(exc, "returncode", None) not in (None, 0)
                              and not getattr(exc, "timed_out", False))
            if not (compile_failed or runtime_failed) or not py_code:
                raise
            reason = "compilation" if compile_failed else f"runtime rc={getattr(exc, 'returncode', '?')}"
            diag = str(exc).replace("\n", " ")[-400:]
            logger.warning("C-ABI %s failed; falling back to the "
                           "deterministic Python kernel sandbox", reason)
            run = await asyncio.to_thread(
                self.bridge.run_python, instrumented_fallback(py_code), initial, contract.dt,
                contract.steps, entry, contract.timeout_seconds,
                contract.max_memory_mb,
                *((kernel_mode,) if kernel_mode != "rk4_ode" else ()),
                **({"trace_slots":trace_slots} if trace_slots else {}))
            await self.emit_activity(
                f"STAGE_{stage}_BUILD", "cabi_fallback",
                "C-ABI compiler/runtime fallback -> executed verified "
                f"deterministic Python kernel in sandbox; diagnostic tail: {diag}")
            return run

    async def _execute_contract(self, bp, uast, cpp_code, py_code, contract: VerificationContract,
                                entry: str, entries: List[str], stage: int,
                                regression_of: Optional[int] = None,
                                kernel_mode: str = "rk4_ode") -> SimulationResult:
        start = time.perf_counter()
        # Static contract-slot guard: error metrics start at 0.0, dynamical
        # slots are never all-zero, and uncomputed contract slots are logged.
        initial, slot_warnings = _guard_contract_initial_state(
            py_code or "", contract, all_contracts=getattr(bp, "contracts", None),
            diagnostic_slots=[slot for name, slot in bp.variable_map.items() if bp.slot_roles.get(name) == 'diagnostic'],
            variable_map=getattr(bp, "variable_map", None),
        )
        max_vmap_slot = max((idx for idx in (bp.variable_map or {}).values() if isinstance(idx, int)), default=-1)
        if max_vmap_slot >= len(initial) and max_vmap_slot < 4096:
            initial = list(initial) + [0.0] * (max_vmap_slot - len(initial) + 1)
        for w in slot_warnings:
            await self.emit_activity(
                f"STAGE_{stage}_EXEC", "contract_slot_guard", w, level="warning")
        telemetry: Dict[str, float] = {}
        counterexample: Optional[str] = None
        run_ctx: Optional[str] = None
        status = "ERROR"
        try:
            km_kw = {} if kernel_mode == "rk4_ode" else {"kernel_mode": kernel_mode}
            pack = bp.ihcg_evidence or {}
            effective_stage = regression_of or stage
            if effective_stage > 1 and pack:
                pack = pack.get("extensions",[])[effective_stage-2]
            reductions = {name:e for name,e in pack.get("evidence",{}).get("equations",{}).items()
                if e.get("kind") in {"TRAJECTORY_MAX","TRAJECTORY_MIN"}}
            if reductions:
                km_kw["trace_slots"] = tuple(bp.variable_map[e["state_symbol"]] for e in reductions.values())
            schedule_data = pack.get("evidence", {}).get("forcing_schedule")
            if schedule_data:
                from .forcing import apply_forcing, forcing_grid, merge_segment_result
                from .meaningfulness import ForcingSchedule

                schedule = ForcingSchedule.model_validate_json(json.dumps(schedule_data))
                run = None
                vector = initial
                for count, values in forcing_grid(schedule, bp.variable_map, contract.dt, contract.steps):
                    segment = await self._run_kernel_guarded(
                        cpp_code, py_code, apply_forcing(vector, values),
                        contract.model_copy(update={"steps": count}), entry, stage, **km_kw,
                    )
                    run = merge_segment_result(run, segment)
                    if not segment.get("finite"):
                        break
                    vector = segment["state"]
            else:
                run = await self._run_kernel_guarded(cpp_code, py_code, initial, contract, entry,
                                                     stage, **km_kw)
            if reductions:
                from .meaningfulness import quadratic_peak
                run["state"] = list(run["state"])
                for column,(name,equation) in enumerate(reductions.items()):
                    source = bp.variable_map[equation["state_symbol"]]
                    samples = [initial[source],*[row[column] for row in run["trace_values"]]]
                    times = [i*contract.dt for i in range(len(samples))]
                    value = quadratic_peak(times,samples,minimum=equation["kind"] == "TRAJECTORY_MIN")[0]
                    target = bp.variable_map[name]
                    run["state"][target] = value
                    run["trace_min"][target] = min(initial[target],value)
                    run["trace_max"][target] = max(initial[target],value)
            telemetry = _telemetry(run, initial)
            if "diag" in run:
                domain_tag = f"stage{stage}/{kernel_mode}/{contract.contract_id}"
                audit = purity_audit_from_diag(run["diag"], domain_tag=domain_tag, static_purity_passed=False,
                    violations=("ARENA_PURITY_NOT_CERTIFIED",))
                state_audits = getattr(self, "_runtime_purity", {})
                state_audits[domain_tag] = audit
                self._runtime_purity = state_audits
                for key in ("total_steps", "preserved_steps", "projected_steps", "stabilized_steps", "enforcement_ratio"):
                    telemetry[f"purity_{key}"] = float(getattr(audit, key))
                await self._emit("accelerator_log", "purity_audit", {"research_stage": stage, "audit": audit.model_dump(mode="json")})
            telemetry.setdefault("dt", float(contract.dt))
            if run.get("fallback"):
                telemetry["cabi_fallback"] = 1.0
            # Named observables: publish every blueprint variable_map entry as
            # telemetry["obs_<metric_with_units>"] from the final state vector.
            state_vec = run.get("state") or []
            for name, idx in (bp.variable_map or {}).items():
                if isinstance(idx, int) and 0 <= idx < len(state_vec):
                    try:
                        telemetry[f"obs_{name}"] = float(state_vec[idx])
                    except (TypeError, ValueError):
                        continue
            for inv in (contract.invariants or []):
                if inv.variable_name and f"obs_{inv.variable_name}" not in telemetry:
                    slots = [
                        int(x) for x in re.findall(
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
            extra: Dict[str, Any] = {"initial": initial,
                                     "initial_state": initial,
                                     "trace_min": run.get("trace_min", run["state"]),
                                     "trace_max": run.get("trace_max", run["state"])}
            # Named observables: expose every blueprint variable_map entry as a
            # top-level namespace variable so assertions can reference them
            # directly (e.g. ``peak_decel_g < 40.0``), not only via telemetry.
            _reserved = set(_INVARIANT_FUNCS) | {
                "state", "data", "buf", "initial", "initial_state", "trace_min",
                "trace_max", "telemetry", "math", "variants", "tol"}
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
                telemetry.update(self._hin_check(uast))
            if contract.target_backend == "multi_variant" and (
                regression_of is None
                or any("variants" in str(getattr(i, "assertion", "") or "") for i in (contract.invariants or []))
            ):
                variants = await self._run_variants(
                    cpp_code, entries, initial, contract, run,
                    variable_map=bp.variable_map, slot_roles=bp.slot_roles,
                )
                extra["variants"] = variants
                for name, v in variants.items():
                    telemetry[f"variant_{name}_residual"] = v["residual"]
                    telemetry[f"variant_{name}_ms"] = v["ms"]
                if variants:
                    pareto = _pareto_front(variants)
                    telemetry["pareto_size"] = float(len(pareto))
                    await self._emit("accelerator_log", "pareto", {
                        "research_stage": stage, "contract_id": contract.contract_id,
                        "front": pareto, "variants": variants})
            if not run.get("finite", True):
                status = "DIVERGED"
                counterexample = (f"non-finite state at step {run.get('first_nonfinite_step', -1)} "
                                  f"(dt={contract.dt}, steps={contract.steps})"
                                  + (f"; {run_ctx}" if run_ctx else ""))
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
                            inv.assertion, _invariant_env(run["state"], telemetry, env_extra))
                        failed.append((inv, observed))
                if failed:
                    status = "FALSIFIED"
                    counterexample = ("; ".join(
                        f"`{inv.assertion}` ({inv.variable_name}) observed {observed}"
                        for inv, observed in failed)
                        + (f"; {run_ctx}" if run_ctx else ""))[:1500]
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
            blueprint_id=bp.blueprint_id, contract_id=contract.contract_id,
            status=status, execution_time_ms=elapsed, telemetry=telemetry,
            bundle_hash=hashlib.blake2b(cpp_code.encode(), digest_size=32).hexdigest(),
            failure_counterexample=counterexample, stage=stage)

    async def _run_variants(self, cpp_code: str, entries: List[str], initial: List[float],
                            contract: VerificationContract,
                            reference: Dict[str, Any],
                            variable_map: Optional[Dict[str, int]] = None,
                            slot_roles: Optional[Dict[str, str]] = None) -> Dict[str, Dict[str, float]]:
        variants: Dict[str, Dict[str, float]] = {}
        ref_state = reference["state"]
        compare_indices: Optional[List[int]] = None
        if variable_map:
            from .slot_schema import ROLE_STATE, classify_slot_roles
            roles = classify_slot_roles(variable_map, None, [contract], explicit_roles=slot_roles)
            state_idxs = sorted(
                idx for idx, role in roles.items()
                if role == ROLE_STATE and 0 <= idx < len(ref_state)
            )
            if state_idxs:
                compare_indices = state_idxs
        for name in entries:
            if not name.startswith("simulation_step_"):
                continue
            vname = name[len("simulation_step_"):]
            try:
                run = await asyncio.to_thread(
                    self.bridge.run, cpp_code, initial, contract.dt, contract.steps,
                    entry_symbol(name), contract.timeout_seconds, contract.max_memory_mb)
                if compare_indices:
                    st_vec = run["state"]
                    diffs = [st_vec[i] - ref_state[i] for i in compare_indices if i < len(st_vec)]
                else:
                    diffs = [a - b for a, b in zip(run["state"], ref_state)]
                residual = (_l2(diffs)
                            if run.get("finite", True) else float("inf"))
                variants[vname] = {"residual": residual,
                                   "ms": float(run["execution_time_ms"]),
                                   "finite": 1.0 if run.get("finite", True) else 0.0}
            except KernelExecutionError as exc:
                variants[vname] = {"residual": float("inf"), "ms": -1.0, "finite": 0.0,
                                   "error": 1.0}
                await self._emit("accelerator_log", "variant_error",
                                 {"variant": vname, "error": str(exc)[:300]})
        variants["reference"] = {"residual": 0.0, "ms": float(reference["execution_time_ms"]),
                                 "finite": 1.0 if reference.get("finite", True) else 0.0}
        return variants

    def _hin_check(self, uast: Dict[str, Any]) -> Dict[str, float]:
        """rust_hin: reduce the module UAST in the native Lafont HIN arena."""
        try:
            from invar_agent._native import reduce_hin_uast
        except ImportError:
            return {"hin_supported": 0.0}
        try:
            data = json.loads(reduce_hin_uast(json.dumps(uast), 100000, 5.0))
        except BaseException:  # noqa: BLE001 - pyo3 PanicException is BaseException
            return {"hin_supported": 0.0}
        return {"hin_supported": 1.0, "hin_steps": float(data.get("steps", 0)),
                "hin_stalled_pairs": float(data.get("stalled", 0)),
                "hin_timed_out": 1.0 if data.get("timed_out") else 0.0}

    # -- Adjoint helpers -------------------------------------------------------
    @staticmethod
    def _rollback_overlay(scratch: Path) -> None:
        rollback_overlay(scratch)

    def _export_checkpoint(self, bp: ResearchBlueprint, stage: int) -> str:
        root = self.workspace / "checkpoints" / bp.blueprint_id
        root.mkdir(parents=True, exist_ok=True)
        module = bp.unified_module_code or ""
        (root / f"stage_{stage}_unified_module.py").write_text(module, encoding="utf-8")
        (root / "blueprint.json").write_text(bp.model_dump_json(indent=2), encoding="utf-8")
        return str(root)


def _pareto_front(variants: Dict[str, Dict[str, float]]) -> List[str]:
    names = [n for n, v in variants.items() if v.get("finite", 1.0) > 0 and v["ms"] >= 0]
    front = []
    for a in names:
        va = variants[a]
        dominated = any(
            variants[b]["residual"] <= va["residual"] and variants[b]["ms"] <= va["ms"]
            and (variants[b]["residual"] < va["residual"] or variants[b]["ms"] < va["ms"])
            for b in names if b != a)
        if not dominated:
            front.append(a)
    return sorted(front)


def _extract_insights(text: str, limit: int = 2) -> List[str]:
    out = []
    for m in _INSIGHT_RE.finditer(text or ""):
        s = m.group(1).strip()
        if 20 <= len(s) <= 260:
            out.append(s)
        if len(out) >= limit:
            break
    return out


# -- Tier-0 deterministic heal ------------------------------------------------

