# invar-agent

An **8-Gate Formal Epistemic Meaningfulness, Uniqueness & Justified Falsification Engine**, paired with a deterministic **Builder Studio** and an interactive research workspace.

The Rust/PyO3 core, Python/Z3 substrate, restricted-Python-to-C++20 compiler, and isolated execution bridge connect declared scientific hypotheses to executable evidence. Results carry RFC 8785 JCS + domain-separated BLAKE3 commitments and auditable certificates. **Verification is conditional on the sealed model, domain, numerical reliability, and trust boundary—not a guarantee of physical truth or universal implementation correctness.** Missing evidence and unsupported obligations fail closed.

## Single-Path Architecture (`invar_agent/nl/` → `ir/` → `research/` & `builder/`)

`invar-agent` runs a **single deterministic natural-language compiler path** shared by both **Research Mode** and **Builder Studio** (zero legacy planners, zero engine toggles, zero post-seal LLM repair loops in Research Mode):

```text
User Prompt (Research)                  User Prompt / Files / @research:<run_id> (Builder)
         │                                                      │
         ▼                                                      ▼
   research/plan.py                                 builder/ingestion/pipeline.py
     └─► nl/frontend.py (Stage 1 → Stage 2 → normalize → passes 1-5 → fidelity → bounded repair ≤2)
         │                                                      │
         ▼                                                      ▼
   ir/ihcg_bridge.py (Rust RFC 8785 JCS + BLAKE3)    builder/ingestion/nl_adapter.py
         │                                           (sole Sci [M,L,T,I,Θ,N,J] → Builder [m,kg,s,A,K,mol,cd])
         ▼                                                      │
   research/sciir_blueprint.py + research/sealed_plan.py        │
     (classify_obligations, claim fidelity, Z3 preflight)       │
         │                                                      │
         ▼                                                      │
   research/state_machine.py (Total 6-State FSM)                │
     PLANNED → ADMITTED → EXECUTED (byte-identical kernel)      │
     → CERTIFIED (8 gates) → SEALED (Vault Manifest v2 +        │
       sci_ir.json, intent_blueprint.json, nl_compile_report.json)
         │                                                      │
         └────── @research:<run_id> ──► builder/ingestion/vault_adapter.py
                                          (v2 Manifest + sci_ir.json → CanonicalResearchIR.from_sci_ir)
                                                                ▼
                                        builder/state_machine.py (kernel lock, frozen leaf contracts,
                                        budgeted leaf repair) → builder/export_utils.py (single ZIP scanner)
                                                                ▼
                                                  static/index.html (Research / Builder Studio)
```

### Two-Stage NL Compiler & `invar.intent.v1` Blueprint Contract

1. **Stage 1 (Free-Form Reasoning Derivation)**: Runs on the configured `reasoning` tier (`nl_stage1`) to analyze physics, governing equations, units, assumptions, and refusals in unconstrained markdown.
2. **Stage 2 (Structured Projection to `invar.intent.v1`)**: Projects Stage 1 into a portable, depth-3, zero-union, zero-`$ref` JSON wire schema (`<= 100` properties in Builder, `<= 72` in Research; `builder_overlay` omitted in Research Mode) via `invar_agent/llm/structured.py`'s 4-tier decoding ladder (`Tier A` native constrained decoding → `Tier B` tool/function calling → `Tier C` JSON mode → `Tier D` `ir/json_recovery.py` repair).
3. **Deterministic Compiler Core (`invar_agent/nl/`, zero LLM calls)**:
   - **Line 1 (`normalize.py`)**: NFC normalization, CODATA 2018 constant auto-binding, temporal functional auto-synthesis, conservation-pool completion, and Builder overlay hygiene without mutating user claim literals.
   - **Passes 1–5 (`expressions.py`, `structure.py`, `ir/unit_algebra.py`)**: Strict ASCII `invar.expr.v1` parsing (`ln`/`log10`/`tan`/`sinh`/`cosh`/`heaviside`/`kl_term`), exact rational `Q^7` unit algebra (`[M, L, T, I, Θ, N, J]` in `ir/` & `nl/`, affine `degC`/`degF` vs `delta_degC`/`delta_degF`), Tarjan SCC algebraic DAG check, bipartite matching, piecewise regime tiling, conservation-pool verification, and archetype/`ProgramKind` routing.
   - **Line 2 (`fidelity.py`)**: Prompt-to-model fidelity check (dropped branch / lost literal / predicate drift / ungrounded claim / gamed claim demotion) + domain-separated BLAKE3 Claim Lock (`0x07 || JCS(claims)`).
   - **Line 3 (`repair.py`, `frontend.py`)**: Bounded surgical compile-time repair (`<= 2` attempts, 1-hop def-use diagnostic slice, strict target allow-list, BLAKE3 fingerprint circuit breaker, Claim Lock and vault/upload equation immutability).
   - **Lowering (`lower_sciir.py`, `builder_payload.py`)**: Research Mode computes in the user's declared units (inserting exact rational conversion factors, never rewriting user thresholds) and seals through Rust `scope_check_and_lower` + `seal_sciir_ihcg` with Vault sidecars (`intent_blueprint.json`, `nl_compile_report.json`, `sci_ir.json`). Builder Mode converts dimensions to Builder's `[m, kg, s, A, K, mol, cd]` SI order exclusively in `builder/ingestion/nl_adapter.py` and `CanonicalResearchIR.from_sci_ir`.

### Total 6-State Research FSM (`research/state_machine.py`)

```text
PLANNED ──_admit()──► ADMITTED ──_execute()──► EXECUTED ──_certify()──► CERTIFIED ──_seal()──► SEALED
   │                      │                        │                         │
   └────────────── any failure ────────────────────┴─────────────────────────┴──► TERMINAL_INCONCLUSIVE
```

- **Immutable Sealed Blueprints**: Sealed v2 kernels execute byte-identical after `instrument_purity` only (zero reactive AST patching, zero post-seal LLM repair loops). `ResearchRunState` has no `heal_count` field; Vault metadata records `heal_count: 0` alongside `compile_repair_count` from `nl_compile_report.json`.
- **Single-Stage Lock**: Multi-stage accretion extensions fail closed with `MULTISTAGE_UNSUPPORTED`.
- **No Refusal Elevation**: `REFUSED_IMPOSSIBLE` / `REFUSED_UNSUITABLE` blueprints are never elevated by SHBT or benchmark overrides.
- **IntentBlueprint-Only Plan Edits**: `/api/v1/research/action` (`edit_plan` / `approve_plan`) accepts only `invar.intent.v1` wire JSON and rejects any client-submitted `code_template` / `unified_module_code` with HTTP `422`, recompiling deterministically with zero LLM calls.

## Eight Epistemic Gates & Five Terminal Outcomes

| Gate | Requirement |
|---|---|
| Φ<sub>lock</sub> | Compiled contracts entail the original hypothesis; bounds, strictness, and quantifiers remain sealed. |
| Φ<sub>nonvac</sub> | Reject tautologies, unreachable antecedents, and redundant/vacuous constraints; distinguish a consistent model/environment from a model-incompatible hypothesis. |
| Φ<sub>pure</sub> | Observational purity and immutable controls; projection/stabilization is enforcement, not preservation. |
| Φ<sub>fid</sub> | Formal/executable equivalence, SI/semantic consistency, convergence, physical checks, and applicable statistical reliability. |
| Φ<sub>active</sub> | Mechanism-to-observable coupling via derivative/FD/native-SVD and archetype-specific sensitivity/restoring-force checks. |
| Φ<sub>epistemic</sub> | Certified falsification, boundary evidence, or significance against a baseline—not a convenient sample. |
| Φ<sub>novel</sub> | Canonical/reference/vault comparison rejects duplicates and validates scoped extensions or sharpenings. |
| Φ<sub>nontrivial</sub> | The environment and domain alone must not already imply the claim without the proposed model. |

| Verdict | Meaning |
|---|---|
| `VERIFIED_DISCOVERY` | A supported, significant, nontrivial model-dependent result passes the applicable gates and uniqueness policy in its recorded domain. |
| `VERIFIED_FALSIFICATION` | A sealed hypothesis is refuted within its recorded model/domain by certified deductive or numerical evidence with passed fidelity/reliability guards. |
| `VERIFIED_BOUNDARY_DISCOVERY` | Uncertainty-separated witnesses, a bounded bracket, and a certified valid-domain argument establish a supported boundary. |
| `INCONCLUSIVE_UNVERIFIED` | Missing, unsupported, unreliable, trivial, duplicate, or unresolved evidence; no discovery/refutation is asserted. |
| `COMPUTED_NO_CLAIM` | Certified numerical computation of requested quantities with purity/fidelity audits when no falsifiable hypothesis was asserted (rejected by Builder evidence admission with `COMPUTED_NO_CLAIM_NOT_EVIDENCE`). |

### Structural Invariants (Enforced by Static CI Gates)

- **Strict 7-Layer Import DAG (`tests/test_import_dag.py`)**: Layer 0 (`_native`, `llm`, `schemas`, `config`, `redact`, `algorithms`, `latex_normalizer`) → Layer 1 (`ir`) → Layer 2 (`nl`) → Layer 3 (`runtime`, `transpiler`, `uast`, `compiler`) → Layer 4 (`research`) → Layer 5 (`builder`) → Layer 6 (`server`, `cli`). Zero upward edges and zero imports of deleted legacy paths (including lazy and `importlib.import_module` edges).
- **Static Reachability (`tests/nl/test_wiring.py`)**: Every `invar_agent` module is statically reachable from `{server, cli}`, except the explicitly allow-listed subprocess workers (`runtime._smoke_worker`, `builder._sandbox`) and test-exercised verification oracles (`research.differential_check`, `compiler.hole_verifier`).
- **Single Authorities (`tests/test_no_legacy.py`)**: Single Rust RFC 8785 JCS authority (`his.rs` → `ir/ihcg_bridge.py`; Vault manifest canonical bytes pinned via `_manifest_canonical_bytes`); single SI dimension vector table (`ir/units.py`); single scanned ZIP writer (`builder/export_utils.py`); strict Z3 single-thread actor confinement (`runtime/isolation.py:run_on_z3_thread` + `assert is_on_z3_thread()`).
- **Kernel Byte Identity (`tests/test_v2_kernel_byte_identity.py`)**: Sealed v2 `code_template` bytes pass unmodified (after `instrument_purity` only) to C++/Python execution and match `sciir_commitment_blake3`.
- **v2 Vault Admission (Fail-Closed)**: `builder/ingestion/vault_adapter.py` verifies `manifest.json` (`invar.vault.manifest.v2`), loads `sci_ir.json`, asserts `sealed.sciir_commitment_blake3 == manifest["sciir_commitment_blake3"]`, and admits strictly via `CanonicalResearchIR.from_sci_ir`. Pre-v2 entries fail closed with `VAULT_PRE_V2_UNSUPPORTED`.

### What Is Computed Without a Claim

| Request | Result | Limit |
|---|---|---|
| Peak, minimum, final value, point value, integral, period, first event time of a time-dependent model | `COMPUTED_NO_CLAIM` with an error bound from three nested time grids and, for spatial probes, a coarse spatial companion (`research/query_runner.py`) | A refinement that does not contract, an event that never happens or an unbounded value ends `INCONCLUSIVE_UNVERIFIED` with a typed reason |
| Equilibria of a steady-state system with eigenvalues and stability | Krawczyk-certified roots, listed in the report (`research/equilibrium.py`) | Claims are not yet judged per equilibrium |
| Smallest or largest parameter satisfying a condition on a query | A bracket found by scanning, reported as `INCONCLUSIVE_UNVERIFIED` / `BOUNDARY_BRACKET_NOT_CERTIFIED` | Never certified: a scan cannot prove that no smaller value exists |
| Ensemble statistics (`mean`, `std`, `variance`, `prob`) as queries | `INCONCLUSIVE_UNVERIFIED` / `QUERY_ENSEMBLE_NOT_EXECUTABLE` | Not yet wired to execution |
| A claim about a query result | Refused at planning with `QUERY_CLAIM_NOT_CERTIFIABLE` | Not yet certifiable |

An order to construct something that the stated ranges make unreachable ("choose ...", "design ...") is refused by deterministic SMT with a minimal core; the same condition asked as an existence question is judged as a hypothesis and can be falsified. A model range the user did not state may not place a divisor parameter on zero.

A time model asked for nothing specific reports its final states and derived outputs. A value defined only at the end of the horizon is read as the final value of its expression. A trajectory and a residual equation cannot be solved in one model: the compiler asks for a first-time functional or an equilibrium analysis instead. A number added to a quantity with a unit must be a declared constant, otherwise a run with a claim can end `FORMAL_EVIDENCE_UNVERIFIED`.

`python scripts/canonical_digest.py <vault>/sci_ir.json` prints a digest of the compiled model without prose fields, for comparing repeated runs of one prompt.

## Native Rust Core & Solvers (`invar_agent/_native/`)

- **Scope, Type, DAG & JCS**: Zero-eval Pratt parser (`expr_parser.rs`), 4-scope lexical graph, Kahn/Tarjan SCC cycle detection, bidirectional `Q^7` SI dimensional checking (`scope_check.rs`), self-contained RFC 8785 UTF-16 JCS (`his.rs`), and 1-byte domain-separated BLAKE3 commitments (`0x01`..`0x07`).
- **Native Solver Suite (`solvers/`)**:
  - **ODE (`ode.rs`)**: `RK4`, `DOPRI5`, `MPRK22(1.0)`, `ROS2(γ₊)`, `Rosenbrock23`, `SDIRK2`, and symplectic `ImplicitMidpoint`.
  - **Monte Carlo (`mc.rs`)**: Stateless `SplitMix64` CRN, Welford–CGL parallel merge, Empirical Bernstein CI, Lentz CF Clopper–Pearson, and Vehtari split-`R_hat` / bulk `ESS`.
  - **Fixed-Point & Sweep (`fixed_point.rs`, `sweep.rs`)**: Deuflhard damped Newton, central-FD Jacobian cross-check, Routh–Hurwitz / Gershgorin / continuous Lyapunov stability certification, and Rayon parallel parameter sweeps.
- **GoI, HIN, Adjoint & `egg`**: Acyclic wavefront scheduling with Sherman–Morrison–Woodbury updates, MELL Holographic Interaction Nets, symbolic/interval adjoint derivatives, Buckingham–Π reduction, and audited proof-set `egg` rewrites.

## Builder Studio & Research-to-Software Bridge

- **Supported Program Kinds**: `AlgebraicMap`, `ODE`, `RootFind` (implicit Colebrook-White / fixed-point solvers in Python/C++20/Rust via `builder/solvers_ext.py`), and `DiscreteTimeSystem` (IIR/FIR recurrence filters in Python/C++20/Rust).
- **Profiles**: `hybrid_compute_library`, `interactive_workbench`, `executable_paper_audit`, and `calibration_inverse_design`.
- **Leaf Contracts & Kernel Lock**: LLM leaf extensions are bounded by frozen typed contracts (`builder/leaf_contracts.py`, `builder/leaf_policy.py`, `builder/circuit_breaker.py`) and a BLAKE3 kernel immutability lock (`KERNEL_IMMUTABILITY_VIOLATION`).
- **Falsification & Anti-Laundering**: `VERIFIED_FALSIFICATION` imports strictly as `NEGATIVE_CONSTRAINT_ONLY`; `COMPUTED_NO_CLAIM` fails closed with `COMPUTED_NO_CLAIM_NOT_EVIDENCE`; out-of-domain constant overrides irreversibly downgrade to `USER_MODIFIED_UNVERIFIED`.
- **Single Export Scanner**: All HTTP and CLI `.zip` exports pass through `builder/export_utils.py`, excluding `__pycache__`/`.invar/`/`diagnostics/leaf_responses` and failing closed on host paths or secret patterns.

## HTTP APIs & CLI

### Research, Vault & Workspace Endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v1/research/plan` | Plan Mode: two-stage NL planning returning `intent_blueprint` + `blueprint`. |
| POST | `/api/v1/research/run` | Direct Mode: scoped plan + execute + certify + seal. |
| POST / GET | `/api/v1/research/action` / `/api/v1/research/status` | IntentBlueprint edit/approve/abort & run status. |
| GET | `/api/v1/research/stream` | SSE v2.0 research stream (`Last-Event-ID` replay, 15 s heartbeat). |
| GET | `/api/research/literature/health` | Literature connector health. |
| GET / DELETE | `/api/v1/research/vault` / `/vault/{run_id}` | List, search, inspect, delete, upload, import, and export Vault runs. |
| GET / POST | `/api/v1/workspace/export-zip` / `/import-zip` / `/clear` | Scanned workspace archive transfer and reset. |

### Builder Endpoints (`/api/v1/builder`)

| Method | Path | Purpose |
|---|---|---|
| POST | `/ingest` | Prose (`spec_text`), file upload, `@research:<run_id>` v2 Vault, or hybrid ingestion. |
| GET / PATCH | `/ir/{ir_id}` / `/ir/{ir_id}/override` | Inspect or override IR (with provenance-safe override ledger). |
| POST | `/plan`, `/execute`, `/rebuild/{build_id}` | Plan, execute, and HIS-gated incremental rebuild. |
| GET | `/status/{build_id}`, `/stream`, `/export/{build_id}.zip` | Status, SSE v2.0 stream, and scanned ZIP export. |
| POST / GET / DELETE | `/instrument/{build_id}/launch` / `/instrument/{build_id}` | Launch, inspect, and stop interactive workbench. |

### CLI (`invar-agent`)

```bash
invar-agent serve --workspace-dir /path/to/workspace
invar-agent builder ingest --prompt "..."
invar-agent builder override ...
invar-agent builder approve ...
invar-agent builder plan ...
invar-agent builder execute ...
invar-agent builder export ...
```

## Build, Run & Test

Requires Python 3.12+, Rust, and a C++20 compiler on `PATH`:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install maturin
python -m pip install -e ".[dev,ingest,scientific]"
maturin develop --release

invar-agent serve --workspace-dir /path/to/workspace
```

Configure `DEEPSEEK_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `OPENROUTER_API_KEY` in the environment or console (never commit credentials). Optional NL stage env vars:
- `INVAR_NL_MAX_TOKENS_<STAGE>` (`NL_STAGE1`, `NL_STAGE2`, `NL_STAGE2_REASK`, `NL_REPAIR_1`, `NL_REPAIR_2`)
- `INVAR_NL_STAGE1_THINKING` (`0`/`1` override for Stage 1 thinking mode)
- `INVAR_ACCEL_CACHE=0` (disable lossless C-ABI/symbol caches while preserving bit-identical receipts)

```bash
# Full offline release gates + two-lane partitioned test suite
python scripts/run_offline_tests.py --gates --verify-partition

# Two-lane offline suite only
python scripts/run_offline_tests.py --verify-partition

# Native Rust workspace tests
cargo test --workspace

# Static structural gates
pytest -q -n 0 tests/test_import_dag.py tests/nl/test_wiring.py tests/test_no_legacy.py tests/test_v2_kernel_byte_identity.py tests/nl/test_contracts_wire.py

# Opt-in live acceptance suite (requires configured provider key)
pytest -v -m live
```

## Repository Map

```text
invar-agent/
├── Cargo.toml                       # Rust workspace
├── pyproject.toml                   # Dependencies, CLI, maturin configuration
├── README.md
├── invar_agent/
│   ├── _native/                     # Rust/PyO3 core: SciIR, Pratt parser, scope/SI checker, RFC 8785 JCS, solvers, GoI, HIN, adjoint, egg, HIS, Π
│   ├── algorithms/                  # Stateless SplitMix64 PRNG intrinsics
│   ├── ir/                          # SciIR v2 schema, units, unit_algebra, forcing, provenance, constants, JSON recovery, IHCG/JCS bridge, UAST lowering, total_fsm
│   ├── nl/                          # Unified NL compiler (contracts, normalize, expressions, structure, fidelity, repair, lower_sciir, builder_payload, frontend, prompts)
│   ├── compiler/                    # hole_verifier.py (<= 50 KB AST safety, static loop bounds, MELL purity)
│   ├── research/                    # Total 6-state FSM, kernel_exec, kernel_purity, plan, nl_plan, sciir_blueprint, sealed_plan, blueprint_parse, epistemic, meaningfulness, falsification, default_verification, stochastic_equilibrium, uniqueness, shbt_federation, vault, broadcaster
│   ├── builder/                     # Builder Studio API, ingestion (v2 vault_adapter, nl_adapter, equation_lowerer, pipeline), state_machine, leaf_contracts/policy, circuit_breaker, emitters, export_utils
│   ├── uast/                        # UAST schemas & totalized math
│   ├── transpiler/                  # Restricted Python frontend and C++20/HIN emitters
│   ├── runtime/                     # C-ABI bridge, OS process/Z3 actor isolation, research_reference
│   ├── llm/                         # Multi-tier providers, structured decoding ladder, capabilities, routing, telemetry
│   ├── schemas/                     # Shared Pydantic models
│   ├── static/                      # Research & Builder Studio single-page web UI (offline KaTeX)
│   ├── cli.py                       # Lean CLI (serve + builder subcommands)
│   └── server.py                    # FastAPI & SSE v2.0 server
├── scripts/
└── tests/                           # Structural gates, NL compiler, fuzz, differential, traps/controls, Builder Studio, Playwright UI, opt-in live
```
