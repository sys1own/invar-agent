"""3-axis composable query algebra: Axis A spatial probes, Axis B temporal reducers, Axis C MC ensemble."""
from __future__ import annotations

import ast
from dataclasses import dataclass
from fractions import Fraction
import itertools
import math
from typing import Any, Callable, Mapping, Sequence

_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs, "fabs": math.fabs, "sqrt": math.sqrt, "exp": math.exp, "log": math.log,
    "log10": math.log10, "sin": math.sin, "cos": math.cos, "tan": math.tan, "tanh": math.tanh,
    "min": min, "max": max, "pow": math.pow, "floor": math.floor, "ceil": math.ceil,
}
_SAFE_CONSTS = {"pi": math.pi, "e": math.e}
_CMPS = {ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b, ast.Eq: lambda a, b: a == b}


class QueryEvaluationError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


def _compile_eval(expr_text: str) -> Callable[[Mapping[str, float]], float | bool]:
    node = ast.parse(expr_text.replace("^", "**"), mode="eval").body

    def _ev(n: ast.AST, env: Mapping[str, float]) -> Any:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float, bool)):
            return bool(n.value) if isinstance(n.value, bool) else float(n.value)
        if isinstance(n, ast.Name):
            if n.id in env:
                return float(env[n.id])
            if n.id in _SAFE_CONSTS:
                return _SAFE_CONSTS[n.id]
            raise ValueError(f"Unknown symbol {n.id!r}")
        if isinstance(n, ast.UnaryOp):
            v = _ev(n.operand, env)
            return -v if isinstance(n.op, ast.USub) else (+v if isinstance(n.op, ast.UAdd) else (not v))
        if isinstance(n, ast.BinOp):
            l, r = float(_ev(n.left, env)), float(_ev(n.right, env))
            if isinstance(n.op, ast.Add): return l + r
            if isinstance(n.op, ast.Sub): return l - r
            if isinstance(n.op, ast.Mult): return l * r
            if isinstance(n.op, ast.Div): return l / r if r != 0.0 else float("nan")
            if isinstance(n.op, ast.Pow): return l ** r
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            return _CMPS[type(n.ops[0])](float(_ev(n.left, env)), float(_ev(n.comparators[0], env)))
        if isinstance(n, ast.BoolOp):
            vals = [_ev(v, env) for v in n.values]
            return all(vals) if isinstance(n.op, ast.And) else any(vals)
        if isinstance(n, ast.IfExp):
            return _ev(n.body, env) if _ev(n.test, env) else _ev(n.orelse, env)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _SAFE_FUNCS:
            return float(_SAFE_FUNCS[n.func.id](*[float(_ev(a, env)) for a in n.args]))
        raise ValueError(f"Unsupported expression node {ast.unparse(n)!r}")

    return lambda env: _ev(node, env)


def _predicate_margin(expr_text: str) -> Callable[[Mapping[str, float]], float]:
    cmp = ast.parse(expr_text.replace("^", "**"), mode="eval").body
    if not (isinstance(cmp, ast.Compare) and len(cmp.ops) == 1):
        raise ValueError(f"Expected single comparison predicate, got {expr_text!r}")
    lhs_fn, rhs_fn, op = _compile_eval(ast.unparse(cmp.left)), _compile_eval(ast.unparse(cmp.comparators[0])), cmp.ops[0]
    if isinstance(op, (ast.Gt, ast.GtE)):
        return lambda env: float(lhs_fn(env)) - float(rhs_fn(env))
    if isinstance(op, (ast.Lt, ast.LtE)):
        return lambda env: float(rhs_fn(env)) - float(lhs_fn(env))
    return lambda env: -abs(float(lhs_fn(env)) - float(rhs_fn(env)))


def _strides(shape: Sequence[int]) -> list[int]:
    st, acc = [1] * len(shape), 1
    for d in range(len(shape) - 1, -1, -1):
        st[d], acc = acc, acc * shape[d]
    return st


def _interp_grid(
    vals: Sequence[float], shape: Sequence[int], lengths: Sequence[float], coords: Sequence[float], periodic: Sequence[bool]
) -> tuple[float, list[tuple[int, int, float, float, float, float]]]:
    axes: list[tuple[int, int, float, float, float, float]] = []
    for d, (N, L, x, per) in enumerate(zip(shape, lengths, coords, periodic)):
        if not (0.0 <= x <= L):
            raise QueryEvaluationError("E_PROBE_OUT_OF_DOMAIN", f"Coordinate {x} outside [0, {L}] on axis {d}")
        h = (L / float(N)) if per else (L / float(max(1, N - 1)))
        if per:
            s = (x / h) % N
            i0, i1, w = int(math.floor(s)) % N, (int(math.floor(s)) + 1) % N, s - math.floor(s)
        elif N <= 1:
            i0 = i1 = 0; w = 0.0
        elif x >= L:
            i0, i1, w = N - 2, N - 1, 1.0
        else:
            s = x / h
            i0 = min(int(math.floor(s)), N - 2)
            i1, w = i0 + 1, s - i0
        axes.append((i0, i1, w, w * h, (1.0 - w) * h, h))
    st, val = _strides(shape), 0.0
    for mask in range(1 << len(shape)):
        wt, idx = 1.0, 0
        for d, (i0, i1, w, _, _, _) in enumerate(axes):
            bit = (mask >> d) & 1
            wt *= w if bit else (1.0 - w)
            idx += (i1 if bit else i0) * st[d]
        val += wt * float(vals[idx])
    return val, axes


def eval_spatial_probe(
    values_flat: Sequence[float], shape: Sequence[int], lengths: Sequence[float], coords: Sequence[float], *,
    periodic: Sequence[bool] | None = None, coarse_values: Sequence[float] | None = None, coarse_shape: Sequence[int] | None = None,
) -> tuple[float, float]:
    """Tensor-product linear probe (Axis A) returning `(value, e_interp + e_disc)`."""
    per = list(periodic) if periodic is not None else [False] * len(shape)
    val, axes = _interp_grid(values_flat, shape, lengths, coords, per)
    st, e_i = _strides(shape), 0.0
    for d, ((i0, i1, _, dx0, dx1, h), N, is_per) in enumerate(zip(axes, shape, per)):
        if N < 3 or dx0 == 0.0 or dx1 == 0.0:
            continue
        other_dims = [j for j in range(len(shape)) if j != d]
        other_slices = [(axes[j][0], axes[j][1]) for j in other_dims]
        d2_max = 0.0
        for corners in (itertools.product(*other_slices) if other_slices else [()]):
            base = sum(corners[p] * st[j] for p, j in enumerate(other_dims))
            for k in (i0 - 1, i0, i1, i1 + 1):
                if is_per or (1 <= k <= N - 2):
                    d2 = abs(float(values_flat[base + ((k - 1) % N) * st[d]]) - 2.0 * float(values_flat[base + (k % N) * st[d]]) + float(values_flat[base + ((k + 1) % N) * st[d]])) / (h * h)
                    if d2 > d2_max:
                        d2_max = d2
        e_i += 2.0 * d2_max * (dx0 * dx1) / 2.0
    e_d = 0.0
    if coarse_values is not None and coarse_shape is not None:
        max_diff = 0.0
        for c_idx, c_val in zip(itertools.product(*(range(nc) for nc in coarse_shape)), coarse_values):
            c_coords = [float(L) * ((ci / float(nc)) if p else (ci / float(max(1, nc - 1)))) for ci, nc, L, p in zip(c_idx, coarse_shape, lengths, per)]
            diff = abs(_interp_grid(values_flat, shape, lengths, c_coords, per)[0] - float(c_val))
            if diff > max_diff:
                max_diff = diff
        r = max(((nf / max(1, nc)) if p else ((nf - 1) / max(1, nc - 1))) for nf, nc, p in zip(shape, coarse_shape, per))
        e_d = 2.0 * max_diff / max(r * r - 1.0, 1e-12)
    return val, e_i + e_d


def run_coarse_spatial_companion(
    sf_meta: Mapping[str, Any], t0: float, t1: float, steps: int, param_env: Mapping[str, float]
) -> tuple[list[float], list[dict[str, float]], dict[str, dict[str, Any]]] | None:
    """Run coarse companion MOL grid (`Nc=(N+1)//2`) in Python RK4 for Axis-A `e_d` over all nodes."""
    spec = sf_meta.get("sf_spec") if isinstance(sf_meta, Mapping) else None
    if not isinstance(spec, Mapping):
        return None
    from invar_agent.ir.state_family import StateFamily, expand_state_family

    sf_orig = StateFamily.model_validate(spec["family"])
    per = list(sf_meta.get("periodic") or [False] * len(sf_orig.shape))
    coarse_shape = [max(3, n // 2) if p else max(2, (n + 1) // 2) for n, p in zip(sf_orig.shape, per)]
    if coarse_shape == list(sf_orig.shape):
        return None
    sf_c = sf_orig.model_copy(update={"shape": coarse_shape})
    l_vals = {**spec.get("length_values", {}), **{k: float(param_env[k]) for k in sf_orig.length_symbols if k in param_env}}
    init_env = {**spec.get("initial_env", {}), **{k: float(v) for k, v in param_env.items()}}
    exp = expand_state_family(sf_c, length_values=l_vals, existing_symbol_count=0, initial_env=init_env)
    eqs = [(eq["target"], _compile_eval(eq["expr_text"])) for eq in exp["equations"]]
    state = dict(init_env)
    for sl in exp["slots"]:
        state[sl["name"]] = float(sl["initial_or_default"])
    n_steps = max(8, min(int(steps), 2048))
    dt = (float(t1) - float(t0)) / n_steps if t1 > t0 else 0.0
    times, rows = [float(t0)], [dict(state)]
    names = [tgt for tgt, _ in eqs]
    for k in range(n_steps):
        if dt <= 0.0 or not eqs:
            times.append(float(t0) + (k + 1) * dt); rows.append(dict(state)); continue
        k1 = {n: float(fn(state)) for n, fn in eqs}
        s2 = {**state, **{n: state[n] + 0.5 * dt * k1[n] for n in names}}
        k2 = {n: float(fn(s2)) for n, fn in eqs}
        s3 = {**state, **{n: state[n] + 0.5 * dt * k2[n] for n in names}}
        k3 = {n: float(fn(s3)) for n, fn in eqs}
        s4 = {**state, **{n: state[n] + dt * k3[n] for n in names}}
        k4 = {n: float(fn(s4)) for n, fn in eqs}
        for n in names:
            state[n] += (dt / 6.0) * (k1[n] + 2.0 * k2[n] + 2.0 * k3[n] + k4[n])
        times.append(float(t0) + (k + 1) * dt); rows.append(dict(state))
    c_meta = {sf_c.name: {"shape": coarse_shape, "lengths": list(sf_meta["lengths"]), "periodic": per, "nodes": [s["name"] for s in exp["slots"]]}}
    return times, rows, c_meta


def _interp_row(times: Sequence[float], rows: Sequence[Mapping[str, float]], t_q: float) -> dict[str, float]:
    if t_q <= times[0]: return dict(rows[0])
    if t_q >= times[-1]: return dict(rows[-1])
    for k in range(len(times) - 1):
        if times[k] <= t_q <= times[k + 1]:
            dt_k = times[k + 1] - times[k]
            w = (t_q - times[k]) / dt_k if dt_k > 0 else 0.0
            return {key: (1.0 - w) * float(rows[k][key]) + w * float(rows[k + 1][key]) for key in rows[k]}
    return dict(rows[-1])


def _slice_rows(times: Sequence[float], rows: Sequence[Mapping[str, float]], t_start: str, t_end: str, op: str) -> tuple[list[float], list[dict[str, float]], list[float], list[dict[str, float]]]:
    if not times:
        raise ValueError("Empty time trace")
    ts = float(Fraction(t_start.strip())) if t_start.strip() else float(times[0])
    te = float(Fraction(t_end.strip())) if t_end.strip() else float(times[-1])
    if ts < float(times[0]) - 1e-12 or te > float(times[-1]) + 1e-12 or ts > te:
        raise QueryEvaluationError("E_PROBE_OUT_OF_DOMAIN", f"Window [{ts}, {te}] outside [{times[0]}, {times[-1]}]")
    if op == "final":
        r = _interp_row(times, rows, te)
        return [te], [r], [te], [r]
    if op == "point":
        k0 = max(1, min(len(times) - 2, next((i for i in range(len(times) - 1) if times[i] <= ts <= times[i + 1]), 1))) if len(times) >= 3 else 0
        lo_i, hi_i = max(0, k0 - 1), min(len(times), k0 + 3)
        r0 = _interp_row(times, rows, ts)
        return [ts], [r0], [float(times[i]) for i in range(lo_i, hi_i)], [dict(rows[i]) for i in range(lo_i, hi_i)]
    out_t, out_r = [ts], [_interp_row(times, rows, ts)]
    tol = 1e-9 * (float(times[-1]) - float(times[0])) / len(times)  # a node equal to a window edge up to rounding
    for t, row in zip(times, rows):
        if ts + tol < t < te - tol:
            out_t.append(float(t)); out_r.append(dict(row))
    if te > out_t[-1] or len(out_t) == 1:
        out_t.append(te); out_r.append(_interp_row(times, rows, te))
    return out_t, out_r, out_t, out_r


def eval_series_reducer(
    op: str, w_times: Sequence[float], w_vals: Sequence[float], *, all_times: Sequence[float] | None = None, all_vals: Sequence[float] | None = None
) -> tuple[float, float]:
    """Evaluate Axis B temporal reducer on `[w_times, w_vals]`, returning `(value, local_method_err)`."""
    from .meaningfulness import quadratic_peak

    if op == "final":
        return float(w_vals[-1]), 0.0
    if op == "point":
        t0, ts_f, vs_f = float(w_times[0]), list(all_times or w_times), list(all_vals or w_vals)
        d2_max, h_loc = 0.0, 0.0
        for j in range(1, len(ts_f) - 1):
            dt_j = 0.5 * (ts_f[j + 1] - ts_f[j - 1])
            if dt_j > 0:
                d2_max = max(d2_max, abs(vs_f[j - 1] - 2.0 * vs_f[j] + vs_f[j + 1]) / (dt_j * dt_j))
                if ts_f[j - 1] <= t0 <= ts_f[j + 1]:
                    h_loc = max(h_loc, ts_f[j + 1] - ts_f[j], ts_f[j] - ts_f[j - 1])
        return float(w_vals[0]), 2.0 * (h_loc * h_loc / 8.0) * d2_max
    if op in ("max", "min"):
        qval = quadratic_peak(tuple(w_times), tuple(w_vals), minimum=(op == "min"))[0]
        samp = max(w_vals) if op == "max" else min(w_vals)
        return float(qval), abs(float(qval) - float(samp))
    if op == "peak_abs":
        qmax = quadratic_peak(tuple(w_times), tuple(w_vals), minimum=False)[0]
        qmin = quadratic_peak(tuple(w_times), tuple(w_vals), minimum=True)[0]
        qval = max(abs(float(qmax)), abs(float(qmin)))
        return qval, abs(qval - max(abs(v) for v in w_vals))
    if op == "integral":
        return float(sum(0.5 * (w_vals[k] + w_vals[k + 1]) * (w_times[k + 1] - w_times[k]) for k in range(len(w_times) - 1))), 0.0
    h = (w_times[-1] - w_times[0]) / max(1, len(w_times) - 1) if len(w_times) > 1 else 0.0
    if op == "period":
        vmin, vmax = min(w_vals), max(w_vals)
        amp = vmax - vmin
        if amp <= 1e-15 or len(w_vals) < 4:
            raise QueryEvaluationError("PERIOD_NOT_ESTABLISHED", "Signal amplitude too small or trace too short")
        mid, hyst, armed, crossings = 0.5 * (vmin + vmax), 0.1 * amp, (w_vals[0] <= 0.5 * (vmin + vmax) - 0.1 * amp), []
        for k in range(len(w_vals) - 1):
            v0, v1 = w_vals[k], w_vals[k + 1]
            if v0 <= mid - hyst: armed = True
            if armed and v0 < mid <= v1 and v1 > v0:
                crossings.append(w_times[k] + ((mid - v0) / (v1 - v0)) * (w_times[k + 1] - w_times[k])); armed = False
        if len(crossings) < 3:
            raise QueryEvaluationError("PERIOD_NOT_ESTABLISHED", f"Only {len(crossings)} upward crossings (< 3)")
        periods = [crossings[j + 1] - crossings[j] for j in range(len(crossings) - 1)]
        mean_T = sum(periods) / len(periods)
        jitter = (max(periods) - min(periods)) / max(mean_T, 1e-15)
        cyc_amps = []
        for j in range(len(periods)):
            seg = [v for t, v in zip(w_times, w_vals) if crossings[j] <= t <= crossings[j + 1]]
            if not seg or (max(seg) - min(seg)) <= 1e-15:
                raise QueryEvaluationError("PERIOD_NOT_ESTABLISHED", "Empty or zero-amplitude cycle segment")
            cyc_amps.append(max(seg) - min(seg))
        amp_drift = (max(cyc_amps) - min(cyc_amps)) / max(cyc_amps)
        if jitter > 0.01 or amp_drift > 0.05:
            raise QueryEvaluationError("PERIOD_NOT_ESTABLISHED", f"jitter={jitter:.4f}, amp_drift={amp_drift:.4f}")
        # The period is that of the settled cycles: start-up cycles are not averaged in, and the bound
        # covers the spread of the later half plus the drift still to come if that half is contracting.
        tail = periods[-max(2, (len(periods) + 1) // 2):]
        value, spread = sum(tail) / len(tail), max(tail) - min(tail)
        last = abs(periods[-1] - periods[-2])
        prior = abs(periods[-2] - periods[-3]) if len(periods) > 2 else 0.0  # unknown rate: assume one more such step
        remainder = last * last / (prior - last) if prior > last else last
        return value, spread + remainder + (h * h) / max(value, 1e-15)
    if op == "first_time":
        if w_vals[0] >= 0.0:
            return float(w_times[0]), 0.0
        for k in range(len(w_vals) - 1):
            if w_vals[k] < 0.0 <= w_vals[k + 1]:
                dm, dt_k = w_vals[k + 1] - w_vals[k], w_times[k + 1] - w_times[k]
                frac = -w_vals[k] / dm if dm > 0 else 0.0
                slope = abs(dm / max(dt_k, 1e-15))
                d2_max = 0.0
                for j in range(max(1, k - 1), min(len(w_vals) - 1, k + 2)):
                    dt_j = 0.5 * (w_times[j + 1] - w_times[j - 1])
                    if dt_j > 0:
                        d2_max = max(d2_max, abs(w_vals[j - 1] - 2.0 * w_vals[j] + w_vals[j + 1]) / (dt_j * dt_j))
                loc = min(dt_k, 2.0 * (dt_k * dt_k / 8.0) * d2_max / slope) if slope > 1e-12 else 0.5 * dt_k
                return float(w_times[k] + frac * dt_k), loc
        raise QueryEvaluationError("EVENT_NOT_REACHED_IN_HORIZON", "Predicate never turned true inside window")
    raise QueryEvaluationError("UNSUPPORTED_QUERY_OP", f"Unknown op {op!r}")


def eval_temporal_query(
    query: Any, times: Sequence[float], rows: Sequence[Mapping[str, float]], *,
    coarse_times: Sequence[float] | None = None, coarse_rows: Sequence[Mapping[str, float]] | None = None,
    families: Mapping[str, Mapping[str, Any]] | None = None,
    spatial_coarse_times: Sequence[float] | None = None, spatial_coarse_rows: Sequence[Mapping[str, float]] | None = None,
    coarse_families: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[float, float]:
    """Evaluate Axis A + Axis B for a `TrajectoryQuery` returning `(value, error_bound)`."""
    get_q = (lambda k, d=None: query.get(k, d)) if isinstance(query, Mapping) else (lambda k, d=None: getattr(query, k, d))
    probes, op, body, ts_s, te_s = list(get_q("probes", []) or []), get_q("op"), get_q("body"), get_q("t_start", ""), get_q("t_end", "")
    eval_fn = _predicate_margin(body) if op == "first_time" else _compile_eval(body)
    sp_t = spatial_coarse_times if spatial_coarse_times is not None else (coarse_times if coarse_families else None)
    sp_r = spatial_coarse_rows if spatial_coarse_rows is not None else (coarse_rows if coarse_families else None)

    def _eval_slice(t_seq: Sequence[float], r_seq: Sequence[Mapping[str, float]], with_sp: bool) -> tuple[list[float], float]:
        out, max_pe = [], 0.0
        for t_cur, row in zip(t_seq, r_seq):
            env = dict(row)
            c_row = _interp_row(sp_t, sp_r, t_cur) if (with_sp and sp_t and sp_r) else None
            for idx_p, pr in enumerate(probes):
                fname = pr["family"] if isinstance(pr, Mapping) else pr.family
                coords = [float(Fraction(str(c).strip())) for c in (pr["coords"] if isinstance(pr, Mapping) else pr.coords)]
                meta = (families or {})[fname]
                fvals = [float(env[nm]) for nm in meta["nodes"]]
                cm = coarse_families.get(fname) if (c_row is not None and coarse_families) else None
                pv, pe = eval_spatial_probe(fvals, meta["shape"], meta["lengths"], coords, periodic=meta.get("periodic"), coarse_values=([float(c_row[nm]) for nm in cm["nodes"]] if cm else None), coarse_shape=(cm["shape"] if cm else None))
                env[f"__probe_{idx_p}"] = pv
                if pe > max_pe: max_pe = pe
            out.append(float(eval_fn(env)))
        return out, max_pe

    wt, wr, at, ar = _slice_rows(times, rows, ts_s, te_s, op)
    wv, probe_err = _eval_slice(wt, wr, with_sp=True)
    av = wv if (at is wt) else _eval_slice(at, ar, with_sp=False)[0]
    val, meth_err = eval_series_reducer(op, wt, wv, all_times=at, all_vals=av)
    if op == "integral" and len(wt) >= 2:
        probe_err *= (wt[-1] - wt[0])
    two_grid = 0.0
    if coarse_times and coarse_rows:
        c_wt, c_wr, c_at, c_ar = _slice_rows(coarse_times, coarse_rows, ts_s, te_s, op)
        c_wv, _ = _eval_slice(c_wt, c_wr, with_sp=False)
        c_av = c_wv if (c_at is c_wt) else _eval_slice(c_at, c_ar, with_sp=False)[0]
        val_c, _ = eval_series_reducer(op, c_wt, c_wv, all_times=c_at, all_vals=c_av)
        two_grid = abs(val - val_c)
    return val, probe_err + two_grid + meth_err


class OnlineWelford:
    def __init__(self, n: int = 0, mean: float = 0.0, m2: float = 0.0) -> None:
        self.n, self.mean, self.m2 = int(n), float(mean), float(m2)

    def update(self, x: float) -> None:
        self.n += 1; d = x - self.mean; self.mean += d / self.n; self.m2 += d * (x - self.mean)

    def variance(self) -> float:
        return self.m2 / (self.n - 1) if self.n > 1 else 0.0

    def merge(self, other: "OnlineWelford") -> "OnlineWelford":
        if other.n == 0: return OnlineWelford(self.n, self.mean, self.m2)
        if self.n == 0: return OnlineWelford(other.n, other.mean, other.m2)
        n = self.n + other.n; d = other.mean - self.mean
        return OnlineWelford(n, self.mean + d * other.n / n, self.m2 + other.m2 + d * d * self.n * other.n / n)


@dataclass(frozen=True)
class EnsembleQueryResult:
    estimate: float; halfwidth: float; epsilon_disc: float; epsilon_total: float
    n_pairs: int; reliable: bool; failure_reason: str | None; variance_ratio: float; max_m2_share: float


def evaluate_ensemble_pairs(
    pairs: Sequence[tuple[float, float]], *, aggregator: str = "MEAN", threshold_fn: Callable[[float], bool] | None = None, alpha: float = 0.05, dt_bias: float = 0.0,
) -> EnsembleQueryResult:
    """Axis C: paired-antithetic Welford/Chan estimator + Chebyshev/Maurer-Pontil bounds + 4 guards."""
    n, agg = len(pairs), aggregator.upper()
    if n == 0:
        return EnsembleQueryResult(0.0, float("inf"), abs(dt_bias), float("inf"), 0, False, "STATISTICAL_ESTIMATOR_UNRELIABLE:insufficient_pairs", float("inf"), 1.0)
    raw_w = OnlineWelford()
    for a, b in pairs: raw_w.update(float(a)); raw_w.update(float(b))
    m_raw = raw_w.mean
    if agg in ("VARIANCE", "STD"):
        corr = (2.0 * n) / max(1.0, 2.0 * n - 1.0)
        z = [0.5 * ((float(a) - m_raw) ** 2 + (float(b) - m_raw) ** 2) * corr for a, b in pairs]
    elif agg == "PROB":
        if threshold_fn is None: raise ValueError("PROB aggregator requires threshold_fn")
        z = [0.5 * ((1.0 if threshold_fn(float(a)) else 0.0) + (1.0 if threshold_fn(float(b)) else 0.0)) for a, b in pairs]
    else:
        z = [0.5 * (float(a) + float(b)) for a, b in pairs]
    mid, w1, w2 = n // 2, OnlineWelford(), OnlineWelford()
    for v in z[:mid]: w1.update(v)
    for v in z[mid:]: w2.update(v)
    wt = w1.merge(w2); est, var_z = wt.mean, wt.variance()
    if agg == "PROB":
        L = math.log(4.0 / max(1e-12, alpha))
        hw = math.sqrt(2.0 * max(0.0, var_z) * L / max(1, n)) + (7.0 * L) / (3.0 * max(1, n - 1))
    else:
        hw = math.sqrt(max(0.0, var_z) / (max(1, n) * max(1e-12, alpha)))
        if agg == "STD":
            s = math.sqrt(max(0.0, est)); est = s
            hw = hw / (s + math.sqrt(max(0.0, s * s - hw))) if s > 0.0 else math.sqrt(hw)
    v1, v2 = w1.variance(), w2.variance()
    se_diff = math.sqrt((v1 / max(1, w1.n)) + (v2 / max(1, w2.n)))
    var_ratio = (max(v1, v2) / max(min(v1, v2), 1e-30)) if max(v1, v2) > 0.0 else 1.0
    m2_share = (max(((v - wt.mean) ** 2 for v in z), default=0.0) / wt.m2) if wt.m2 > 0.0 else 0.0
    reason = (
        "STATISTICAL_ESTIMATOR_UNRELIABLE:insufficient_pairs" if n < 64 else
        "STATISTICAL_ESTIMATOR_UNRELIABLE:split_half_mean_drift" if (se_diff > 0.0 and abs(w1.mean - w2.mean) > 4.0 * se_diff) else
        "STATISTICAL_ESTIMATOR_UNRELIABLE:split_half_variance_ratio" if (agg != "PROB" and var_ratio > 4.0) else
        "STATISTICAL_ESTIMATOR_UNRELIABLE:heavy_tail_dominance" if (agg != "PROB" and m2_share > 0.20) else None
    )
    return EnsembleQueryResult(est, hw, abs(dt_bias), hw + abs(dt_bias), n, reason is None, reason, var_ratio, m2_share)
