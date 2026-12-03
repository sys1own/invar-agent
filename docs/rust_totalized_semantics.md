# Reachability of totalized (clamping) arithmetic in the Rust core

The Python and C++ helpers fail closed: a domain error raises or yields a non-finite value. The
Rust core still defines totalized (clamping) semantics. This note records where they can be reached.

| Definition | Reached from Python through | Effect on user-facing output |
|---|---|---|
| `kernel_compiler.rs` `exp`/`log`/`sqrt` clamps (interpreter and C++ emitter) | `py_compile_sciir_cpp20` only | No caller under `invar_agent/`; exercised by tests. |
| `holographic_hin.rs` `CselExpr::eval` (`safe_div`, `safe_pow`, ...) | `PyAdjointHin.analyze` numeric Jacobian; non-finite entries become `0.0` | **Reached.** `research/pilot_domain.py` uses the spectral radius to choose a step size. `builder/emitters/base.py` `differentiate` calls `analyze` but reads only the symbolic Jacobian. |
| `holographic_hin.rs` interval `safe_div`/`safe_exp`/`safe_log` | `PyHolographicHin.verify_equations` bound propagation | Python reads dimensions, semantic tags and warnings from the report, not the bounds. |

## Open follow-up (blocks release)

`PyAdjointHin.analyze` must stop mapping a non-finite Jacobian entry to `0.0`, and the pilot
step-size heuristic must treat a singular Jacobian as unresolved. A pilot step size cannot by itself
certify a verdict (verification repeats the run on nested grids), but an under-estimated stiffness is
silent today.
