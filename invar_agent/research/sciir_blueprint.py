"""Deterministic lowering of SealedSciIR into a ResearchBlueprint payload (layer 4)."""
from __future__ import annotations

import ast
from fractions import Fraction
import re
from typing import Any

from invar_agent.ir.forcing import aligned_steps
from invar_agent.ir.ihcg_bridge import SealedSciIR
from invar_agent.ir.lower_uast import (
    _render_expr_to_python,
    compile_time_forcing_schedule,
    emit_python_kernel_from_sciir,
    trajectory_reduction_diagnostics,
)
from invar_agent.ir.schema import (
    SlotRole,
)

def sciir_temporal_scope_diagnostics(ir, user_prompt: str, question_kind: str):
    from invar_agent.research.claims import check_bound_temporal_scope
    from invar_agent.research.formal_evidence import bind_obligation_provenance

    names = {s.name for s in ir.symbols}
    obligations = []
    for ob in ir.obligations:
        lhs = _render_expr_to_python(ob.lhs_expr, names, for_ihcg=True)
        rhs = _render_expr_to_python(ob.rhs_expr, names, for_ihcg=True)
        obligations.append(bind_obligation_provenance(user_prompt, {
            "id": ob.id,
            "expression": f"{lhs} {ob.comparator} {rhs}",
            "provenance": ob.provenance.model_dump(mode="json") if ob.provenance else None,
        }, question_kind=question_kind))
    reductions = {obs.target: obs.reduction for obs in ir.observables if obs.reduction}
    reductions |= {q.output: f"TRAJECTORY_{q.op.upper()}" for q in ir.queries}
    return check_bound_temporal_scope(user_prompt, obligations, reductions)


def sciir_to_research_blueprint(
    sealed: SealedSciIR,
    *,
    user_prompt: str,
    title: str = "",
    question_kind: str = "MIXED",
    horizon_override: tuple[float, float] | None = None,
    min_steps: int | None = None,
) -> dict[str, Any]:
    """ARCH-001: Deterministically derive a ResearchBlueprint dict from a SealedSciIR.

    Contracts, slot indices, initial_state, variable_map, ihcg_evidence, and kernel code
    are ALL compiler-derived — the LLM never authors raw `state[i]` expressions.
    """
    import re as _re
    from invar_agent.research.claim_ledger import extract_claim_ledger, reconcile_question_kind, reconcile_si_horizon
    from invar_agent.research.formal_evidence import bind_obligation_provenance, reconcile_boundary_obligations

    ir = sealed.ir
    question_kind = reconcile_question_kind(user_prompt, question_kind)
    if diagnostics := trajectory_reduction_diagnostics(ir):
        from invar_agent.ir.diagnostics import LoweringError
        raise LoweringError(diagnostics)
    temporal = sciir_temporal_scope_diagnostics(ir, user_prompt, question_kind)
    if temporal:
        from invar_agent.ir.diagnostics import Diagnostic, LoweringError
        raise LoweringError([
            Diagnostic(code=d["code"], field="obligations", symbol=d["claim_id"], message=d["message"])
            for d in temporal
        ])
    symbols_sorted = sorted(ir.symbols, key=lambda x: (x.slot_index, x.name))
    sym_names = {s.name for s in symbols_sorted}
    slot_map = {s.name: idx for idx, s in enumerate(symbols_sorted)}

    # Build IHCG-compatible slots, domain, equations, and obligations directly from SciIR
    role_map = {
        SlotRole.STATE: "DYNAMIC_STATE",
        SlotRole.CONTROL_PARAM: "CONTROL_PARAM",
        SlotRole.CONSTANT: "CONTROL_PARAM",
        SlotRole.DERIVED_OBSERVABLE: "DERIVED_OBSERVABLE",
        SlotRole.INDEPENDENT_VAR: "CONTROL_PARAM",
    }
    ihcg_slots: list[dict[str, Any]] = []
    domain: dict[str, list[float]] = {}
    initial_state: list[float] = []
    mechanism_params: list[str] = []
    control_values: dict[str, float] = {}

    ledger = extract_claim_ledger(user_prompt, symbols_sorted)
    from invar_agent.research.claim_ledger import user_locked_constants

    control_names = {s.name for s in symbols_sorted if s.role in (SlotRole.CONSTANT, SlotRole.CONTROL_PARAM)}
    locked = user_locked_constants(ledger, control_names)
    claim_bounds = {name: list(bounds) for name, bounds in ledger.intervals.items() if name in sym_names}
    claim_bounds |= {name: list(bounds) for name, bounds in ledger.ranges.items() if name in control_names}
    if ir.archetype.value == "ODE_PDE":  # a clock range that leaves out the start is a window inside the run
        for s in symbols_sorted:
            if s.role == SlotRole.INDEPENDENT_VAR and s.name in claim_bounds:
                if not claim_bounds[s.name][0] <= s.initial_or_default <= claim_bounds[s.name][1]:
                    del claim_bounds[s.name]

    for idx, s in enumerate(symbols_sorted):
        si_dim = [
            (int(n // d) if (d != 0 and n % d == 0) else (n / d if d != 0 else 0))
            for n, d in s.dimension.exponents
        ]
        ihcg_role = role_map.get(s.role, "CONTROL_PARAM")
        if s.name in locked or s.role == SlotRole.CONSTANT:
            init_v = locked[s.name] if s.name in locked else float(s.initial_or_default)
            domain[s.name] = [init_v, init_v]
            control_values[s.name] = init_v
            if s.name in locked:
                claim_bounds[s.name] = [init_v, init_v]
        elif s.name in claim_bounds:
            lo, hi = claim_bounds[s.name]
            domain[s.name] = [lo, hi]
            init_v = float(s.initial_or_default)
            if not lo <= init_v <= hi:
                init_v = 0.5 * (lo + hi)
        elif s.domain is not None:
            lo, hi = float(s.domain.lo), float(s.domain.hi)
            if lo > hi:
                lo, hi = hi, lo
            domain[s.name] = [lo, hi]
            init_v = float(s.initial_or_default if s.initial_or_default is not None else 0.5 * (lo + hi))
            if init_v < lo or init_v > hi:
                init_v = 0.5 * (lo + hi)
        else:
            init_v = float(s.initial_or_default or 0.0)
            if s.role == SlotRole.CONTROL_PARAM:
                domain[s.name] = [init_v, init_v]
        initial_state.append(init_v)
        if (
            s.role == SlotRole.CONTROL_PARAM
            and s.name in domain
            and domain[s.name][1] > domain[s.name][0]
            and s.name not in locked
            and not s.name.startswith("mc_")
        ):
            mechanism_params.append(s.name)
        stochastic_role = {
            "mc_uniform": "UNIFORM",
            "mc_seed": "SEED",
            "mc_counter": "COUNTER",
            "mc_channel": "CHANNEL",
        }.get(s.name)
        slot_obj = {
            "slot_idx": idx,
            "symbol": s.name,
            "si_dim": si_dim,
            "role": ihcg_role,
            "semantic_tag": 0,
        }
        if stochastic_role:
            slot_obj["stochastic_role"] = stochastic_role
        ihcg_slots.append(slot_obj)

    # Inline let-bindings into IHCG formula expressions so IHCG sees only declared slot symbols
    let_map: dict[str, str] = {}
    for lb in ir.let_bindings:
        rhs_txt = _render_expr_to_python(lb.expr, sym_names, for_ihcg=True)
        for prev_k, prev_v in let_map.items():
            rhs_txt = _re.sub(rf"\b{_re.escape(prev_k)}\b", f"({prev_v})", rhs_txt)
        let_map[lb.name] = rhs_txt

    def _inline_lets(expr_str: str) -> str:
        out = expr_str
        for k, v in reversed(list(let_map.items())):
            out = _re.sub(rf"\b{_re.escape(k)}\b", f"({v})", out)
        return out

    sym_by_name = {s.name: s for s in symbols_sorted}
    derivative_states = {eq.target for eq in ir.dynamics_or_residuals if eq.semantics in (None, "DERIVATIVE")}
    all_dimensionless = all(
        all(n == 0 for n, _d in s.dimension.exponents)
        for s in symbols_sorted if s.role == SlotRole.INDEPENDENT_VAR
        or (s.role == SlotRole.STATE and s.name in derivative_states)
    )
    if (all_dimensionless and not any(s.role == SlotRole.INDEPENDENT_VAR for s in symbols_sorted)
            and all(eq.semantics is None for eq in ir.dynamics_or_residuals)):
        # Legacy sealed bodies may have supplied rates without explicit derivative semantics.
        rhs_names = {
            node.id for eq in ir.dynamics_or_residuals
            for node in ast.walk(ast.parse(
                _inline_lets(_render_expr_to_python(eq.expr, sym_names, for_ihcg=True)), mode="eval"
            ))
            if isinstance(node, ast.Name)
        }
        all_dimensionless = not any(
            s.name in rhs_names and s.role in (SlotRole.CONSTANT, SlotRole.CONTROL_PARAM)
            and tuple(s.dimension.exponents) == ((0, 1), (0, 1), (-1, 1), (0, 1), (0, 1), (0, 1), (0, 1))
            for s in symbols_sorted
        )
    ihcg_equations: dict[str, dict[str, Any]] = {}
    for eq in ir.dynamics_or_residuals:
        s_obj = sym_by_name.get(eq.target)
        s_dim = [
            (int(n // d) if (d != 0 and n % d == 0) else (n / d if d != 0 else 0))
            for n, d in s_obj.dimension.exponents
        ] if s_obj else [0] * 7
        rhs_ihcg = _inline_lets(_render_expr_to_python(eq.expr, sym_names, for_ihcg=True))
        if (ir.archetype.value == "ODE_PDE" and s_obj and s_obj.role == SlotRole.STATE
                and eq.semantics in (None, "DERIVATIVE")):
            eq_dim = list(s_dim)
            if not all_dimensionless:
                eq_dim[2] = eq_dim[2] - 1  # d/dt has T^-1 for dimensional systems
            ihcg_equations[f"d_{eq.target}_dt"] = {
                "expression": rhs_ihcg,
                "si_dim": eq_dim,
                "kind": "ODE_RHS",
                "state_symbol": eq.target,
            }
        elif ir.archetype.value == "FIXED_POINT" and s_obj and s_obj.role == SlotRole.STATE:
            ihcg_equations[f"res_{eq.target}"] = {
                "expression": rhs_ihcg,
                "si_dim": s_dim,
                "kind": "FIXED_POINT_MAP" if eq.semantics == "MAP" else "FIXED_POINT_RESIDUAL",
                "state_symbol": eq.target,
            }
        else:
            if ir.archetype.value == "MONTE_CARLO" and getattr(eq.semantics, "value", eq.semantics) != "MAP":
                # Direct population estimands use the strict single-uniform MC protocol.
                ihcg_equations[eq.target] = {
                    "expression": eq.target,
                    "si_dim": s_dim,
                    "kind": "MC_SAMPLE",
                    "state_symbol": eq.target,
                }
            elif ir.archetype.value == "MONTE_CARLO":
                # Euler-Maruyama recurrences are executable stochastic dynamics, not
                # algebraic population samples.  The ensemble verifier certifies the
                # compiled CRN macro-replications directly.
                ihcg_equations[eq.target] = {
                    "expression": eq.target,
                    "si_dim": s_dim,
                    "kind": "ALGEBRAIC",
                }
            else:
                ihcg_equations[eq.target] = {
                    "expression": rhs_ihcg,
                    "si_dim": s_dim,
                    "kind": "ALGEBRAIC",
                }

    # Detect boolean-indicator observables (`1.0 if (lhs op rhs) else 0.0`) so we can
    # unwrap obligations directly onto `lhs op rhs` instead of emitting Python ternaries into IHCG.
    cond_ops_map = {"lt": "<", "le": "<=", "gt": ">", "ge": ">=", "eq": "=="}
    indicator_predicates: dict[str, str] = {}
    for obs in ir.observables:
        reduction = str(getattr(obs, "reduction", "") or "").upper()
        if reduction in {"TRAJECTORY_MAX", "TRAJECTORY_MIN"}:
            obs_expr_kind = getattr(obs.expr, "kind", None)
            if obs_expr_kind != "sym":
                raise ValueError(
                    f"TRAJECTORY_EXPRESSION_UNSUPPORTED: observable {obs.target!r} with {reduction} "
                    f"requires a direct STATE symbol expression, got kind={obs_expr_kind!r}"
                )
            state_name = str(getattr(obs.expr, "name", ""))
            state_obj = sym_by_name.get(state_name)
            if state_obj is None or state_obj.role != SlotRole.STATE:
                raise ValueError(
                    f"TRAJECTORY_EXPRESSION_UNSUPPORTED: observable {obs.target!r} with {reduction} "
                    f"must reference a STATE symbol, got {state_name!r}"
                )
            state_dim = [
                (int(n // d) if (d != 0 and n % d == 0) else (n / d if d != 0 else 0))
                for n, d in state_obj.dimension.exponents
            ]
            ihcg_equations[obs.target] = {
                "expression": state_name,
                "si_dim": state_dim,
                "kind": reduction,
                "state_symbol": state_name,
            }
            obs_slot_idx = slot_map.get(obs.target)
            state_slot_idx = slot_map.get(state_name)
            if obs_slot_idx is not None:
                ihcg_slots[obs_slot_idx]["semantic_tag"] = 252 if reduction == "TRAJECTORY_MAX" else 251
                if state_slot_idx is not None:
                    initial_state[obs_slot_idx] = initial_state[state_slot_idx]
            if state_name in domain:
                domain[obs.target] = list(domain[state_name])
            continue

        if getattr(obs.expr, "kind", None) == "if_then_else":
            e_dict = obs.expr.model_dump(mode="json") if hasattr(obs.expr, "model_dump") else obs.expr
            if isinstance(e_dict, dict) and "cond_op" in e_dict:
                cop = cond_ops_map.get(str(e_dict["cond_op"]), "<=")
                l_s = _inline_lets(_render_expr_to_python(e_dict["lhs"], sym_names, for_ihcg=True))
                r_s = _inline_lets(_render_expr_to_python(e_dict["rhs"], sym_names, for_ihcg=True))
                indicator_predicates[obs.target] = f"{l_s} {cop} {r_s}"
            continue
        s_obj = sym_by_name.get(obs.target)
        s_dim = [
            (int(n // d) if (d != 0 and n % d == 0) else (n / d if d != 0 else 0))
            for n, d in s_obj.dimension.exponents
        ] if s_obj else [0] * 7
        rhs_ihcg = _inline_lets(_render_expr_to_python(obs.expr, sym_names, for_ihcg=True))
        ihcg_equations[obs.target] = {
            "expression": rhs_ihcg,
            "si_dim": s_dim,
            "kind": "ALGEBRAIC",
        }

    # Final invariant (HOTFIX-A / NF-01): every MAX/MIN trajectory observable must appear in IHCG with same kind
    for obs in ir.observables:
        red = str(getattr(obs, "reduction", "") or "").upper()
        if red in {"TRAJECTORY_MAX", "TRAJECTORY_MIN"}:
            eq_entry = ihcg_equations.get(obs.target)
            if not isinstance(eq_entry, dict) or eq_entry.get("kind") != red:
                raise ValueError(
                    f"COMPILER_INVARIANT: observable {obs.target!r} reduction {red} was not preserved in IHCG"
                )

    def _to_state_expr(expr_text: str) -> str:
        out = expr_text
        for name in sorted(slot_map, key=len, reverse=True):
            out = _re.sub(rf"\b{_re.escape(name)}\b", f"state[{slot_map[name]}]", out)
        return out

    ihcg_obligations: list[dict[str, Any]] = []
    invariants: list[dict[str, Any]] = []
    q_mode = "FORALL"
    claim_queries: dict[str, Any] = {}
    for ob in ir.obligations:
        lhs_txt = _inline_lets(_render_expr_to_python(ob.lhs_expr, sym_names, for_ihcg=True))
        rhs_txt = _inline_lets(_render_expr_to_python(ob.rhs_expr, sym_names, for_ihcg=True))
        if lhs_txt.strip() in indicator_predicates:
            expr_t = indicator_predicates[lhs_txt.strip()]
        else:
            threshold = sym_by_name.get(rhs_txt)
            if threshold and threshold.role == SlotRole.CONSTANT and not any(n for n, _ in threshold.dimension.exponents):
                value = control_values[rhs_txt]
                candidate = f"{lhs_txt} {ob.comparator} {value}"
                if bind_obligation_provenance(user_prompt, {
                    "expression": candidate,
                    "provenance": ob.provenance.model_dump(mode="json") if ob.provenance else None,
                }, question_kind=question_kind)["obligation_class"] == "HYPOTHESIS_TARGET":
                    rhs_txt = str(value)
            expr_t = f"{lhs_txt} {ob.comparator} {rhs_txt}"
        grounded = bind_obligation_provenance(user_prompt, {
            "id": ob.id,
            "expression": expr_t,
            "provenance": ob.provenance.model_dump(mode="json") if ob.provenance else None,
        }, question_kind=question_kind)
        ihcg_obligations.append(grounded)
        if grounded["obligation_class"] != "HYPOTHESIS_TARGET":
            continue
        read = set(_re.findall(r"[A-Za-z_]\w*", expr_t))
        claim_queries |= {q.output: q for q in ir.queries if q.output in read}
        if ob.quantifier.upper() in {"EXISTS", "BOUNDARY", "FORALL"}:
            q_mode = ob.quantifier.upper()
        invariants.append({
            "variable_name": ob.id,
            "assertion": _to_state_expr(expr_t),
            "tolerance": float(getattr(ob, "tolerance", 1e-6) or 1e-6),
        })
    if reconcile_boundary_obligations(user_prompt, ihcg_obligations):
        q_mode = "BOUNDARY"
    if not invariants:
        invariants.append({"variable_name": "finite", "assertion": "telemetry['finite'] == 1.0", "tolerance": 0.0})

    dt = 0.05
    steps = int(getattr(ir.config, "replicates", 200) or 200) if ir.archetype.value == "MONTE_CARLO" else 200
    if ir.archetype.value == "ODE_PDE" and hasattr(ir.config, "t_span"):
        t0, t1 = ir.config.t_span
        span = max(1e-6, float(t1) - float(t0))
        # ARCH-006: If no explicit user duration, ensure horizon >= 10x slowest SI timescale
        if ledger.duration_si_s is None:
            rate_values: list[float] = []
            for s in symbols_sorted:
                exps = [
                    (int(n // d) if (d != 0 and n % d == 0) else (n / d if d != 0 else 0))
                    for n, d in s.dimension.exponents
                ]
                if exps == [0, 0, -1, 0, 0, 0, 0]:
                    val = float(s.initial_or_default or 0.0)
                    if 1e-7 < abs(val) < 1e6:
                        rate_values.append(abs(val))
            if rate_values:
                slowest_tau = 1.0 / min(rate_values)
                min_horizon = min(1e7, 10.0 * slowest_tau)
                if span < min_horizon:
                    span = min_horizon
        steps = max(20, min(4000, int(getattr(ir.config, "sample_points", 200) or 200)))
        dt = span / steps

    if ir.archetype.value == "FIXED_POINT":
        steps = 1  # the kernel evaluates residuals once; iterating them as a map has no meaning

    if horizon_override is not None and ir.archetype.value == "ODE_PDE":
        span = max(1e-6, float(horizon_override[1]) - float(horizon_override[0]))
        steps = max(20, min(4096, int(min_steps or steps)))
        dt = span / steps
    elif min_steps is not None and ir.archetype.value == "ODE_PDE":
        steps = max(steps, min(4096, int(min_steps)))
        dt = span / steps

    # Reconcile horizon from user prompt ledger in the model's declared time unit (NL-F04)
    from invar_agent.ir.units import parse_unit as _parse_unit

    _time_scale_frac = Fraction(1)
    _clocks_for_unit = [s for s in symbols_sorted if s.role == SlotRole.INDEPENDENT_VAR]
    if len(_clocks_for_unit) == 1 and _clocks_for_unit[0].dimension.unit_label:
        try:
            _up = _parse_unit(_clocks_for_unit[0].dimension.unit_label)
            if _up.dim[2] == 1 and all(_up.dim[i] == 0 for i in (0, 1, 3, 4, 5, 6)):
                _time_scale_frac = (
                    _up.scale
                    if isinstance(_up.scale, Fraction)
                    else Fraction(str(_up.scale))
                )
        except Exception:
            _time_scale_frac = Fraction(1)

    _has_horizon_override = (
        horizon_override is not None
        and len(horizon_override) == 2
        and float(horizon_override[1]) > float(horizon_override[0])
    )
    if not _has_horizon_override and ledger.duration_si_s is not None and ir.archetype.value == "ODE_PDE":
        dt, steps = reconcile_si_horizon(
            ledger, dt, steps, time_unit_scale_s=float(_time_scale_frac)
        )

    forcing_schedule = None
    forcing_rhs: dict[str, str] = {}
    forcing_notes: list[str] = []
    if ir.archetype.value == "ODE_PDE":
        ode_items = [(name, eq) for name, eq in ihcg_equations.items() if eq["kind"] == "ODE_RHS"]
        discontinuous = [(name, eq) for name, eq in ode_items
                         if any(isinstance(n, ast.IfExp) for n in ast.walk(ast.parse(eq["expression"], mode="eval")))]
        if discontinuous:
            clocks = [s for s in symbols_sorted if s.role == SlotRole.INDEPENDENT_VAR]
            if len(clocks) != 1:
                raise ValueError("PIECEWISE_TIME_CLOCK_UNBOUND: time forcing requires one independent variable")
            clock = clocks[0]
            start = Fraction(str(initial_state[slot_map[clock.name]]))
            horizon = (
                Fraction(str(horizon_override[1])) - Fraction(str(horizon_override[0]))
                if _has_horizon_override and horizon_override is not None
                else (
                    Fraction(str(ledger.duration_si_s)) / _time_scale_frac
                    if ledger.duration_si_s is not None
                    else Fraction(str(span))
                )
            )
            raw = "(" + ", ".join(f"({eq['expression']})" for _, eq in discontinuous) + ",)"
            prefix = "u__forcing_"
            while any(name.startswith(prefix) for name in (*sym_names, *let_map)):
                prefix += "_"
            _fixed_vals = {
                name: domain[name][0] for name in control_names
                if name in domain and domain[name][0] == domain[name][1]
            }
            _used_selectors = False
            try:
                rewritten, forcing_schedule, forcing_domains = compile_time_forcing_schedule(
                    raw, clock.name, start, start + horizon, state_symbols=derivative_states,
                    param_prefix=prefix, fixed_values=_fixed_vals, selectors=False,
                )
            except ValueError:
                _used_selectors = True
                rewritten, forcing_schedule, forcing_domains = compile_time_forcing_schedule(
                    raw, clock.name, start, start + horizon, state_symbols=derivative_states,
                    param_prefix=prefix, fixed_values=_fixed_vals, selectors=True,
                )
            # Match constant-branch forcing slots to dimensioned let-bindings so dimensional analysis stays homogeneous.
            _forcing_dims: dict[str, list[int | float]] = {}
            if not _used_selectors:
                def _exp_to_num(e: Any) -> int | float:
                    if isinstance(e, (tuple, list)) and len(e) == 2:
                        num, den = int(e[0]), int(e[1])
                        return num // den if num % den == 0 else num / den
                    return int(e) if float(e).is_integer() else float(e)

                _let_if_dims: list[list[int | float]] = [
                    [_exp_to_num(e) for e in lt.dimension.exponents]
                    for lt in ir.let_bindings
                    if lt.expr.kind == "if_then_else" and any(_exp_to_num(e) != 0 for e in lt.dimension.exponents)
                ]
                for idx_f, fname in enumerate(forcing_schedule.symbols):
                    if idx_f < len(_let_if_dims):
                        _forcing_dims[fname] = _let_if_dims[idx_f]
                    elif len(_let_if_dims) == 1:
                        _forcing_dims[fname] = _let_if_dims[0]
            steps = aligned_steps(forcing_schedule, steps, budget=4096)
            dt = float(horizon / steps)
            for (name, eq), rhs_node in zip(discontinuous, ast.parse(rewritten, mode="eval").body.elts):
                lowered_rhs = ast.unparse(rhs_node)
                forcing_notes.append(f"{name}: {eq['expression']} lowered to {lowered_rhs}")
                eq["expression"] = forcing_rhs[eq["state_symbol"]] = lowered_rhs
            for name in forcing_schedule.symbols:
                idx = slot_map[name] = len(initial_state)
                ihcg_slots.append({"slot_idx": idx, "symbol": name, "si_dim": _forcing_dims.get(name, [0] * 7),
                                   "role": "CONTROL_PARAM", "semantic_tag": 0})
                domain[name] = list(forcing_domains[name])
                initial_state.append(float(Fraction(forcing_schedule.segments[0].values[name])))

    for s in symbols_sorted:
        if s.role == SlotRole.INDEPENDENT_VAR and s.name not in domain:
            t0 = float(s.initial_or_default)
            domain[s.name] = [t0, t0 + dt * steps]
    kernel_code = emit_python_kernel_from_sciir(
        ir, forcing_rhs=forcing_rhs, forcing_slots=forcing_schedule.symbols if forcing_schedule else (),
    )
    missing_states = {s.name for s in symbols_sorted if s.role == SlotRole.STATE and s.name not in domain}
    pilot_ledger = []
    # A claimless ODE run with declared state boxes still needs a resolved step; claim runs keep their sealed one.
    claimless = not any(o["obligation_class"] == "HYPOTHESIS_TARGET" for o in ihcg_obligations)
    if missing_states or (claimless and ir.archetype.value == "ODE_PDE"):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace

        from invar_agent.research.pilot_domain import PilotDomainError, propose_domains
        from invar_agent.runtime.cabi_bridge import DynamicCABIBridge

        pilot_boxes = {name: tuple(b) for name, b in domain.items()}
        if not missing_states:  # resolution only: a claimless run is evaluated at the nominal parameters
            pilot_boxes |= {s.name: (float(s.initial_or_default),) * 2 for s in symbols_sorted if s.role == SlotRole.CONTROL_PARAM}
        try:
            with TemporaryDirectory(prefix="invar-pilot-") as pilot_dir:
                pilot = propose_domains(
                    kernel_code, ir, SimpleNamespace(initial_state=initial_state, dt=dt, steps=steps),
                    DynamicCABIBridge(Path(pilot_dir)), user_domains=pilot_boxes,
                    mechanism_parameters=mechanism_params[:2],
                    forcing_schedule=forcing_schedule,
                    forcing_slots=slot_map,
                    forcing_rhs=forcing_rhs,
                    assume_root_box=claimless,
                )
        except PilotDomainError:
            if missing_states:
                raise
        else:
            domain.update({name: list(pilot.omega[name]) for name in missing_states})
            for name, eq in ihcg_equations.items():
                if eq["kind"] in {"TRAJECTORY_MAX", "TRAJECTORY_MIN"} and name not in domain:
                    domain[name] = list(domain[eq["state_symbol"]])
            pilot_ledger = [entry for entry in pilot.ledger_entries if entry["symbol"] in missing_states]
            dt, steps = pilot.dt, pilot.steps

    if ir.archetype.value == "MONTE_CARLO" and not mechanism_params and not claimless:  # a claimless run sweeps nothing
        dynamic_rhs_text = " ".join(
            _render_expr_to_python(eq.expr, sym_names, for_ihcg=True)
            for eq in ir.dynamics_or_residuals
        )
        causal = [
            s.name for s in symbols_sorted
            if s.role in (SlotRole.CONTROL_PARAM, SlotRole.CONSTANT)
            and not s.name.startswith("mc_")
            and re.search(rf"\b{re.escape(s.name)}\b", dynamic_rhs_text)
        ]
        mechanism_params.extend(causal[:1])

    sealed_queries = None
    if claim_queries:  # after every other domain is final: a query's range follows from them
        from invar_agent.research.enclosure import seal_claim_queries

        clock = next((s for s in symbols_sorted if s.role == SlotRole.INDEPENDENT_VAR), None)
        try:
            if ir.archetype.value != "ODE_PDE":
                raise ValueError("only a deterministic time-dependent model has trajectory queries")
            horizon = (clock.name if clock else "", float(clock.initial_or_default) if clock else 0.0, dt * steps)
            sealed_queries = seal_claim_queries(claim_queries.values(), ihcg_equations, domain, *horizon)
        except (ValueError, KeyError, ArithmeticError) as exc:
            from invar_agent.ir.diagnostics import Diagnostic, LoweringError
            raise LoweringError([Diagnostic(code="QUERY_CLAIM_NOT_CERTIFIABLE", field="obligations", symbol=min(claim_queries),
                                            message=f"Claims on {sorted(claim_queries)} cannot be certified: {exc}")]) from exc
        for query in (q for q in claim_queries.values() if q.op not in ("first_time", "period")):  # may never happen
            try:  # what follows from ranges the question states bounds the claim; a model-declared range does not
                seal_claim_queries([query], ihcg_equations, stated := dict(claim_bounds), *horizon)
                claim_bounds[query.output] = stated[query.output]
            except (ValueError, KeyError, ArithmeticError):
                continue

    arch_map = {
        "ODE_PDE": "ODE_PDE",
        "MONTE_CARLO": "MONTE_CARLO",
        "FIXED_POINT": "FIXED_POINT",
        "PARAM_SWEEP": "PARAM_SWEEP",
        "ALGEBRAIC_CLOSURE": "PARAM_SWEEP",
    }
    ihcg_archetype = arch_map.get(ir.archetype.value, "ODE_PDE")
    ihcg_evidence = {
        "archetype": ihcg_archetype,
        "domain": domain,
        "evidence": {
            "slots": ihcg_slots,
            "equations": ihcg_equations,
            "environmental_assumptions": [
                f"{name} >= {lo!r} and {name} <= {hi!r}"
                for name, (lo, hi) in ledger.intervals.items()
                if name in mechanism_params and domain[name] == [lo, hi]
            ],
            "quantifier_mode": q_mode,
            "mechanism_parameters": mechanism_params[:2],
            "control_values": control_values,
            "claim_bounds": claim_bounds,
            "obligations": ihcg_obligations,
            "claimless": not any(ob["obligation_class"] == "HYPOTHESIS_TARGET" for ob in ihcg_obligations),
        },
    }
    if ir.archetype.value == "MONTE_CARLO" and not any(
        e.get("kind") == "MC_SAMPLE" for e in ihcg_equations.values()
    ):
        dyn_bounds = [
            domain[s.name] for s in symbols_sorted
            if s.role == SlotRole.STATE and s.name in domain
        ]
        widths = [float(hi) - float(lo) for lo, hi in dyn_bounds if hi > lo]
        if widths:
            width = 4.0 * max(widths) + 1e-12
            ihcg_evidence["evidence"]["mc_difference_bounds"] = [-width, width]

    if sealed_queries:
        ihcg_evidence["evidence"]["queries"] = sealed_queries
    if ir.level_set is not None:
        from invar_agent.research.enclosure import sealed_search

        ihcg_evidence["evidence"]["search"] = sealed_search(ir.model_dump(mode="json"))

    if forcing_schedule is not None:
        ihcg_evidence["evidence"]["forcing_schedule"] = forcing_schedule.model_dump(mode="json")
        ihcg_evidence["notes"] = forcing_notes

    prompt_tokens = [
        tok for tok in _re.findall(r"[A-Za-z][A-Za-z0-9_-]{3,}", user_prompt or "")
        if tok.lower() not in {"verify", "whether", "check", "compute", "model", "with", "that", "from", "this", "using", "given", "show", "prove"}
    ]
    derived_query = " ".join(prompt_tokens[:8]) or (title or getattr(ir, "title", None) or ir.ir_id)
    return {
        "blueprint_id": ir.ir_id[:32],
        "title": title or getattr(ir, "title", None) or ir.ir_id,
        "research_prompt": user_prompt,
        "falsifiable_hypothesis": " and ".join(
            ob["expression"] for ob in ihcg_obligations if ob["obligation_class"] == "HYPOTHESIS_TARGET"
        ) or user_prompt[:200],
        "search_queries": [derived_query],
        "variable_map": slot_map,
        "code_template": kernel_code,
        "assumptions_ledger": [
            {"kind": "OPERATING_DOMAIN", "symbol_or_field": entry["symbol"], "bounds": entry["box"],
             "source": "COMPILER_PILOT"} for entry in pilot_ledger
        ],
        "contracts": [
            {
                "contract_id": "c1_sciir_derived",
                "target_backend": "cpp",
                "initial_state": initial_state,
                "dt": dt,
                "steps": steps,
                "invariants": invariants,
            }
        ],
        "ihcg_evidence": ihcg_evidence,
        "sciir_commitment_blake3": sealed.sciir_commitment_blake3,
    }
