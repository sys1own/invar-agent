# Reachability of totalized (clamping) arithmetic in the Rust core

The Python and C++ helpers fail closed: a domain error raises or yields a non-finite value. The
Rust core still defines totalized (clamping) semantics. This note records where they can be reached.

| Definition | Reached from Python through | Effect on user-facing output |
|---|---|---|
| `kernel_compiler.rs` `exp`/`log`/`sqrt` clamps (interpreter and C++ emitter) | `py_compile_sciir_cpp20` only | No caller under `invar_agent/`; exercised by tests. |
| `holographic_hin.rs` `CselExpr::eval` (`safe_div`, `safe_pow`, ...) | `PyAdjointHin.analyze`, only for special functions without an unclamped rule (for example `hill_eq`, `norm_ppf`) that appear as factors inside a derivative | Elementary operators in the numeric Jacobian are evaluated unclamped. |
| `holographic_hin.rs` interval `safe_div`/`safe_exp`/`safe_log` | `PyHolographicHin.verify_equations` bound propagation | Python reads dimensions, semantic tags and warnings from the report, not the bounds. |

## Jacobian analysis fails closed

`PyAdjointHin.analyze` reports a non-finite Jacobian entry, a missing symbol or an unconverged
spectrum as unresolved: the entry, `spectral_radius` and `stiffness_ratio` serialize as `null`.
`research/pilot_domain.py` ends such a run with `RESOLUTION_UNRESOLVED`. When the adjoint does not
support an expression at all, the pilot skips the stiffness heuristic and relies on its halving check.
