"""Sprint 3 Builder Studio tests: Traces 3a/3b, RootFind, DiscreteTimeSystem,
proposal review, NO_EQUATIONS_FOUND, NL-F12 injection defense, kernel immutability lock,
and leaf runtime contract wrapper (C24).
"""
from __future__ import annotations

import json
from pathlib import Path
import zipfile

import pytest

from invar_agent.builder.emitters.base import infer_program_kind
from invar_agent.builder.error_taxonomy import BuildFault
from invar_agent.builder.ingestion.equation_lowerer import FormalGateError
from invar_agent.builder.ingestion.nl_adapter import builder_payload_to_canonical_ir
from invar_agent.builder.ingestion.pipeline import (
    CanonicalResearchIngestionPipeline,
    apply_ir_override,
)
from invar_agent.builder.ingestion.schemas import (
    DisambiguationTriggerKind,
    EquationRole,
    IRReviewOverride,
    IngestionRequest,
    ProposalDecision,
)
from invar_agent.builder.planner import BuilderPlanner
from invar_agent.builder.solvers_ext import (
    emit_root_find_cpp,
    emit_root_find_python,
    emit_root_find_rust,
)
from invar_agent.builder.state_machine import (
    BuildRequest,
    BuilderStateMachine,
    _assert_kernel_immutable,
    _snapshot_kernel_digests,
    wrap_leaf_with_runtime_contract,
)
from invar_agent.builder.uast_models import BuilderProfile, ProgramKind
from invar_agent.llm.structured import StructuredResult
from invar_agent.nl import compile_blueprint
from tests.fixtures.nl.golden_blueprints import (
    TRACE3A,
    TRACE3A_PROMPT,
    TRACE3B,
    TRACE3B_PROMPT,
)


def test_solvers_ext_rejects_code_injection_nl_f12() -> None:
    with pytest.raises(ValueError, match="INVALID_IDENTIFIER"):
        emit_root_find_python("bad; import os", "x - 1", "1", "x", [])
    with pytest.raises(ValueError):
        emit_root_find_cpp("solve_f", "x - 1; system(\"echo pwn\")", "1", "x", [])
    with pytest.raises(ValueError):
        emit_root_find_rust("solve_f", "x - 1", "1; std::process::exit(1)", "x", [])
    with pytest.raises(ValueError, match="UNDECLARED_SYMBOL_IN_EMITTER"):
        emit_root_find_python("solve_f", "x - secret_var", "1", "x", [])

    # Valid AST renders cleanly in Python, C++20, and Rust
    py_src = emit_root_find_python("solve_f", "x**2 - a", "2*x", "x", ["a"])
    cpp_src = emit_root_find_cpp("solve_f", "x**2 - a", "2*x", "x", ["a"])
    rs_src = emit_root_find_rust("solve_f", "x**2 - a", "2*x", "x", ["a"])
    assert "def solve_f(a: float, lo: float, hi: float" in py_src
    assert "double solve_f(double a, double lo, double hi" in cpp_src
    assert "pub fn solve_f(a: f64, lo: f64, hi: f64" in rs_src


def test_proposal_review_accept_reject_and_no_equations_found_refusal() -> None:
    cr = compile_blueprint(TRACE3A, user_prompt=TRACE3A_PROMPT, mode="builder")
    assert cr.ok and cr.builder_payload is not None
    ir = builder_payload_to_canonical_ir(cr.builder_payload)
    assert ir.source_mode == "prose"
    assert ir.user_approved is False
    assert ir.epistemic_verdict is None
    assert ir.research_import_role == "LEGACY_UNVERIFIED"
    assert infer_program_kind(ir) == ProgramKind.ROOT_FIND

    # Mark equation as model-derived proposal to exercise EQUATION_PROPOSAL_REVIEW
    payload_prop = cr.builder_payload.model_copy(
        update={
            "equations": [
                eq.model_copy(update={"is_model_proposal": True}) for eq in cr.builder_payload.equations
            ]
        }
    )
    ir_prop = builder_payload_to_canonical_ir(payload_prop)
    prop_flags = [f for f in ir_prop.disambiguation_flags if f.trigger == DisambiguationTriggerKind.EQUATION_PROPOSAL_REVIEW]
    assert len(prop_flags) == len(ir_prop.equations)

    # Rejecting all proposals leaves 0 equations -> NO_EQUATIONS_FOUND on approve=True
    with pytest.raises(FormalGateError) as exc_info:
        apply_ir_override(
            ir_prop,
            IRReviewOverride(
                approve=True,
                proposal_decisions=[ProposalDecision(flag_id=f.flag_id, accept=False) for f in prop_flags],
            ),
        )
    assert exc_info.value.code == "NO_EQUATIONS_FOUND"

    # Accepting all proposals approves cleanly
    approved = apply_ir_override(
        ir_prop,
        IRReviewOverride(
            approve=True,
            proposal_decisions=[ProposalDecision(flag_id=f.flag_id, accept=True) for f in prop_flags],
        ),
    )
    assert approved.user_approved is True
    assert all(f.resolved for f in approved.disambiguation_flags)


@pytest.mark.asyncio
async def test_trace3a_colebrook_root_find_builds_and_exports_cleanly(tmp_path: Path) -> None:
    async def _caller(stage: str, messages: list[dict[str, str]], schema):
        if stage == "nl_stage1":
            return StructuredResult(ok=True, raw_text="derivation")
        return StructuredResult(ok=True, raw_text=json.dumps(TRACE3A), parsed=TRACE3A)

    pipe = CanonicalResearchIngestionPipeline(tmp_path, nl_caller=_caller)
    ir = pipe.ingest(IngestionRequest(spec_text=TRACE3A_PROMPT, title="Colebrook Pipe Friction"))
    assert infer_program_kind(ir) == ProgramKind.ROOT_FIND
    prop_flags = [f for f in ir.disambiguation_flags if not f.resolved]
    approved = apply_ir_override(
        ir,
        IRReviewOverride(
            approve=True,
            proposal_decisions=[ProposalDecision(flag_id=f.flag_id, accept=True) for f in prop_flags],
        ),
    )
    planner = BuilderPlanner()
    uast, _wave, _spec = planner.plan(approved, build_goal=TRACE3A_PROMPT, profiles=[BuilderProfile.HYBRID_COMPUTE_LIBRARY])
    sm = BuilderStateMachine(tmp_path)
    state = await sm.run(BuildRequest(ir=approved, uast=uast))
    assert state.status.startswith("COMPLETED"), f"status={state.status} error={state.error}"
    assert state.pytest_exit_code == 0
    assert state.pytest_passed >= 1

    # Verify zero host paths in exported workspace files
    host_str = str(tmp_path.resolve())
    for p in sm.workspace.rglob("*"):
        if p.is_file() and p.suffix in {".py", ".cpp", ".h", ".rs", ".json", ".toml", ".md"}:
            assert host_str not in p.read_text(encoding="utf-8", errors="ignore"), f"Host path leaked in {p}"


@pytest.mark.asyncio
async def test_trace3b_butterworth_discrete_builds_with_stable_iir(tmp_path: Path) -> None:
    async def _caller(stage: str, messages: list[dict[str, str]], schema):
        if stage == "nl_stage1":
            return StructuredResult(ok=True, raw_text="derivation")
        return StructuredResult(ok=True, raw_text=json.dumps(TRACE3B), parsed=TRACE3B)

    pipe = CanonicalResearchIngestionPipeline(tmp_path, nl_caller=_caller)
    ir = pipe.ingest(IngestionRequest(spec_text=TRACE3B_PROMPT, title="Butterworth IIR"))
    assert infer_program_kind(ir) == ProgramKind.DISCRETE_TIME_SYSTEM
    assert any(eq.role == EquationRole.DIFFERENCE_LAW for eq in ir.equations)
    prop_flags = [f for f in ir.disambiguation_flags if not f.resolved]
    approved = apply_ir_override(
        ir,
        IRReviewOverride(
            approve=True,
            proposal_decisions=[ProposalDecision(flag_id=f.flag_id, accept=True) for f in prop_flags],
        ),
    )
    planner = BuilderPlanner()
    uast, _wave, _spec = planner.plan(approved, build_goal=TRACE3B_PROMPT, profiles=[BuilderProfile.HYBRID_COMPUTE_LIBRARY])
    sm = BuilderStateMachine(tmp_path)
    state = await sm.run(BuildRequest(ir=approved, uast=uast))
    assert state.status.startswith("COMPLETED"), f"status={state.status} error={state.error}"
    assert state.pytest_exit_code == 0


def test_kernel_immutability_lock_and_leaf_runtime_contract_wrapper(tmp_path: Path) -> None:
    # Kernel BLAKE3 lock catches tampering
    kfile = tmp_path / "src" / "pkg" / "kernel_py.py"
    kfile.parent.mkdir(parents=True)
    kfile.write_text("def step(s, p, dt, t=0.0): return s\n", encoding="utf-8")
    before = _snapshot_kernel_digests(tmp_path)
    _assert_kernel_immutable(tmp_path, before)  # clean
    kfile.write_text("def step(s, p, dt, t=0.0): return [999.0]\n", encoding="utf-8")
    with pytest.raises(BuildFault) as exc_info:
        _assert_kernel_immutable(tmp_path, before)
    assert exc_info.value.code == "KERNEL_IMMUTABILITY_VIOLATION"

    # Leaf runtime contract wrapper returns degraded_fallback=True on precondition violation or malformed output (C24)
    leaf_src = "def score(x):\n    if x == 42:\n        return {'wrong_key': 1}\n    return {'y': x * 2.0}\n"
    wrapped = wrap_leaf_with_runtime_contract(
        leaf_src,
        port_name="score",
        input_bounds={"x": (0.0, 100.0)},
        required_outputs=["y"],
        fallback_output={"y": 0.0},
    )
    ns: dict = {}
    exec(wrapped, ns)
    assert ns["score"](x=5.0) == {"y": 10.0}
    out_oob = ns["score"](x=-5.0)
    assert out_oob["degraded_fallback"] is True and out_oob["y"] == 0.0
    out_bad = ns["score"](x=42.0)
    assert out_bad["degraded_fallback"] is True and out_bad["y"] == 0.0


def test_bare_recurrence_lhs_and_nonreferential_assumptions_are_normalized():
    import copy
    from invar_agent.nl import compile_blueprint
    from tests.fixtures.nl.golden_blueprints import TRACE3B, TRACE3B_PROMPT

    bp = copy.deepcopy(TRACE3B)
    for e in bp["equations"]:
        if e["form"] == "discrete_recurrence" and "[" in e["lhs"]:
            e["lhs"] = e["lhs"].split("[", 1)[0]
    bp["assumptions_ledger"].append(
        {"id": "asm_topology", "symbol_or_eq_ref": "direct_form_ii_t", "assumption_text": "topology note", "justification": "standard digital filter realization"}
    )
    res = compile_blueprint(bp, user_prompt=TRACE3B_PROMPT, mode="builder")
    assert res.ok, [d.model_dump() for d in res.diagnostics]
    assert any(
        row.symbol_or_eq_ref == "root" for row in res.blueprint.assumptions_ledger if row.id == "asm_topology"
    )
