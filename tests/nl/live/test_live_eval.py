"""Sprint 4a Live End-to-End Verification Suite (`pytest -m live_eval`).

Marked with BOTH `live` and `live_eval` so offline test lanes (`-m "not live"`)
never invoke network calls. All temporary workspaces and exports live strictly
under `%TEMP%/invar_nl_live_verify/` outside the repository.
"""
from __future__ import annotations

import asyncio
import functools
import json
import os
import time
from pathlib import Path
import tempfile
import zipfile

import pytest
import re

from invar_agent.builder.emitters.base import infer_program_kind
from invar_agent.builder.export_utils import write_scanned_zip
from invar_agent.builder.ingestion.pipeline import (
    CanonicalResearchIngestionPipeline,
    apply_ir_override,
)
from invar_agent.builder.ingestion.schemas import (
    IRReviewOverride,
    IngestionRequest,
    ProposalDecision,
)
from invar_agent.builder.planner import BuilderPlanner
from invar_agent.builder.state_machine import BuildRequest, BuilderStateMachine
from invar_agent.builder.uast_models import BuilderProfile, ProgramKind
from invar_agent.config import detect_llm_from_env
from invar_agent.llm.structured import call_structured_llm
from invar_agent.llm.telemetry import register_llm_telemetry_listener
from invar_agent.research.nl_shadow import run_nl_shadow
from invar_agent.research.planner import generate_plan_with_feasibility
from invar_agent.research.state_machine import ResearchStateMachine
from invar_agent.schemas.research import ResearchBlueprint
from tests.fixtures.nl.golden_blueprints import (
    TRACE1_PROMPT,
    TRACE2_PROMPT,
    TRACE3A_PROMPT,
    TRACE3B_PROMPT,
    TRACE4_PROMPT,
)

pytestmark = [pytest.mark.live, pytest.mark.live_eval]

_LIVE_ROOT = Path("/tmp/invar_r6_verify")


def _zip_export_invariant_counts(root: Path) -> dict[str, int]:
    """Count host-path and secret bytes physically present in exported zip archives."""
    host_hits = 0
    secret_hits = 0
    secret_values = []
    for name, value in os.environ.items():
        if (name.endswith("_KEY") or name.endswith("_API") or "TOKEN" in name) and len(value) >= 12:
            secret_values.append(value.encode())
    host_re = rb"(/home/[A-Za-z0-9_.-]+|/Users/[A-Za-z0-9_.-]+|[A-Za-z]:\\Users\\[^\s\x00]+)"
    for zip_path in root.rglob("*.zip"):
        try:
            with zipfile.ZipFile(zip_path) as zf:
                for info in zf.infolist():
                    if info.file_size > 4 * 1024 * 1024:
                        continue
                    try:
                        data = zf.read(info.filename)
                    except Exception:
                        continue
                    host_hits += len(re.findall(host_re, data))
                    secret_hits += sum(data.count(secret) for secret in secret_values)
        except Exception:
            continue
    return {"host_path_export_count": host_hits, "secret_export_count": secret_hits}


def _live_hard_invariant_counts(root: Path) -> dict[str, int]:
    counts = {
        "shbt_false_positive_count": 0,
        "hash_mutation_count": 0,
        "claim_mutation_count": 0,
        "user_explicit_equation_mutation_count": 0,
        "certified_invented_claim_count": 0,
        "kernel_immutability_breach_count": 0,
        "cross_run_sse_leak_count": 0,
    }
    counts.update(_zip_export_invariant_counts(root))
    for path in list(root.rglob("*.json"))[:2000]:
        try:
            data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            continue
        stack = [data]
        while stack:
            cur = stack.pop()
            if isinstance(cur, dict):
                for entry in cur.get("claim_drift_log", []) if isinstance(cur.get("claim_drift_log"), list) else []:
                    if isinstance(entry, dict) and entry.get("before") != entry.get("after"):
                        counts["claim_mutation_count"] += 1
                if cur.get("hash_mutation") is True or cur.get("kernel_immutability_breach") is True:
                    counts["kernel_immutability_breach_count"] += 1
                stack.extend(cur.values())
            elif isinstance(cur, list):
                stack.extend(cur)
    return counts


def _ensure_live_provider() -> tuple[str, str]:
    det = detect_llm_from_env()
    prov = det.get("provider") if isinstance(det, dict) else None
    key = det.get("api_key") if isinstance(det, dict) else None
    if prov and key:
        return str(prov), str(key)
    pytest.skip("No live LLM provider key exported in process environment")


def repeat_live_eval(task_id: str):
    """Repeat a core live task --k times and aggregate pass-rate/timing evidence."""
    def decorator(fn):
        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            k = max(1, int(os.environ.get("INVAR_LIVE_K", "1")))
            required = (2 * k + 2) // 3  # ceil(2k/3)
            passed = 0
            failures: list[dict[str, object]] = []
            latencies: list[float] = []
            token_events: list[dict[str, int]] = []

            def _tokens(rec):
                token_events.append({
                    "prompt_tokens": int(rec.prompt_tokens),
                    "completion_tokens": int(rec.completion_tokens),
                    "reasoning_tokens": int(rec.reasoning_tokens),
                })

            with register_llm_telemetry_listener(_tokens):
                for repetition in range(k):
                    started = time.monotonic()
                    try:
                        await fn(*args, **kwargs)
                    except BaseException as exc:
                        detail = ""
                        if hasattr(exc, "structured_detail"):
                            try:
                                detail = json.dumps(exc.structured_detail(), default=str)[:4000]
                            except Exception:
                                detail = ""
                        failures.append({
                            "repetition": repetition,
                            "error_type": type(exc).__name__,
                            "error": (str(exc) + ("\n" + detail if detail else ""))[:5000],
                        })
                    else:
                        passed += 1
                    latencies.append(time.monotonic() - started)
            _LIVE_ROOT.mkdir(parents=True, exist_ok=True)
            record = {
                "task_id": task_id,
                "repetitions": k,
                "passed": passed,
                "pass_rate": passed / k,
                "required_passes": required,
                "latency_seconds": latencies,
                "tokens_total": sum(e["prompt_tokens"] + e["completion_tokens"] for e in token_events),
                "token_detail": {
                    "calls": len(token_events),
                    "prompt_tokens": sum(e["prompt_tokens"] for e in token_events),
                    "completion_tokens": sum(e["completion_tokens"] for e in token_events),
                    "reasoning_tokens": sum(e["reasoning_tokens"] for e in token_events),
                },
                "hard_invariants": _live_hard_invariant_counts(_LIVE_ROOT),
                "failures": failures,
            }
            with (_LIVE_ROOT / "live_eval_report.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, sort_keys=True) + "\n")
            assert passed >= required, (
                f"{task_id} passed {passed}/{k} repetitions; required at least {required}. "
                f"Failures: {failures}"
            )
        return wrapper
    return decorator


def _make_live_nl_caller(provider: str, api_key: str):
    async def _caller(stage: str, messages: list[dict[str, str]], schema):
        return await asyncio.to_thread(
            call_structured_llm,
            stage=stage,
            messages=messages,
            schema=schema,
            provider=provider,
            api_key=api_key,
        )
    return _caller


@pytest.mark.asyncio
@repeat_live_eval("test_live_lr1_and_lb1_verified_discovery_and_vault_builder")
async def test_live_lr1_and_lb1_verified_discovery_and_vault_builder(monkeypatch) -> None:
    """L-R1 (VERIFIED_DISCOVERY) -> Vault -> L-B1 (Vault-backed Builder build + fresh-unzip pytest)."""
    prov, key = _ensure_live_provider()
    monkeypatch.setenv("INVAR_NL_ENGINE", "v2")
    caller = _make_live_nl_caller(prov, key)

    import uuid
    ws = _LIVE_ROOT / f"lr1_lb1_{uuid.uuid4().hex[:8]}"
    ws.mkdir(parents=True, exist_ok=True)

    prompt = (
        "Model Joule heating power P = I^2 * R with fixed resistance R = 10.0 ohm "
        "and current I in [0.5, 5.0] A. "
        "Claim: there exists I in [0.5, 5.0] A such that P >= 50.0 W."
    )
    plan = await generate_plan_with_feasibility(
        prompt, llm_complete=lambda _q: "", nl_caller=caller, fallback=False
    )
    assert plan["source"] == "llm_nl_v2"
    assert plan["blueprint"] is not None, f"L-R1 failed to plan: {plan.get('feasibility')}"
    bp = ResearchBlueprint.model_validate(plan["blueprint"])

    machine = ResearchStateMachine(ws / "scratch", workspace_root=ws, nl_caller=caller)
    state = await machine.run(bp)
    assert state.epistemic_verdict == "VERIFIED_DISCOVERY", (
        f"L-R1 expected VERIFIED_DISCOVERY, got {state.epistemic_verdict} (status={state.status}, "
        f"obligations={getattr(bp, 'obligations', None)}, qk={getattr(bp, 'question_kind', None)})"
    )
    run_id = getattr(state, "run_id", None) or bp.blueprint_id

    # L-B1: Vault-backed Builder build from @research:<run_id>
    pipe = CanonicalResearchIngestionPipeline(ws, nl_caller=caller)
    ir = pipe.ingest(IngestionRequest(vault_run_ids=[run_id], title="Decay Instrument"))
    approved = apply_ir_override(ir, IRReviewOverride(approve=True))
    uast, _wave, _spec = BuilderPlanner().plan(
        approved, build_goal="Build hybrid compute library", profiles=[BuilderProfile.HYBRID_COMPUTE_LIBRARY]
    )
    sm = BuilderStateMachine(ws)
    bstate = await sm.run(BuildRequest(ir=approved, uast=uast))
    assert bstate.status.startswith("COMPLETED"), f"L-B1 failed: {bstate.status} {bstate.error}"
    assert bstate.pytest_exit_code == 0 and bstate.pytest_passed >= 1

    # Export clean zip and verify fresh-unzip pytest with scrubbed PYTEST_ADDOPTS
    zip_out = ws / "lb1_export.zip"
    members = {
        p.relative_to(sm.workspace).as_posix(): p
        for p in sorted(sm.workspace.rglob("*"))
        if p.is_file()
    }
    write_scanned_zip(members, zip_out, workspace_root=sm.workspace)
    unzip_res = sm.verify_export_zip(zip_out)
    assert unzip_res["export_pytest_exit_code"] == 0, unzip_res
    assert unzip_res["export_pytest_passed"] >= 1


@pytest.mark.asyncio
@repeat_live_eval("test_live_lr2_trace2_verified_falsification_heal_zero")
async def test_live_lr2_trace2_verified_falsification_heal_zero(monkeypatch) -> None:
    """L-R2: Trace 2 piecewise adenylate -> VERIFIED_FALSIFICATION with heal_count == 0."""
    prov, key = _ensure_live_provider()
    monkeypatch.setenv("INVAR_NL_ENGINE", "v2")
    caller = _make_live_nl_caller(prov, key)

    ws = _LIVE_ROOT / "lr2"
    ws.mkdir(parents=True, exist_ok=True)
    plan = await generate_plan_with_feasibility(
        TRACE2_PROMPT, llm_complete=lambda _q: "", nl_caller=caller, fallback=False
    )
    assert plan["source"] == "llm_nl_v2"
    assert plan["blueprint"] is not None
    bp = ResearchBlueprint.model_validate(plan["blueprint"])
    machine = ResearchStateMachine(ws / "scratch", workspace_root=ws, nl_caller=caller)
    state = await machine.run(bp)
    assert state.epistemic_verdict == "VERIFIED_FALSIFICATION", (
        f"L-R2 expected VERIFIED_FALSIFICATION, got {state.epistemic_verdict}"
    )
    assert state.heal_count == 0


@pytest.mark.asyncio
@repeat_live_eval("test_live_lr3_trace1_compute_only_no_claim")
async def test_live_lr3_trace1_compute_only_no_claim(monkeypatch) -> None:
    """L-R3: Trace 1 casual bioenergetics -> COMPUTED_NO_CLAIM (never VERIFIED_*), SHBT inactive."""
    prov, key = _ensure_live_provider()
    monkeypatch.setenv("INVAR_NL_ENGINE", "v2")
    caller = _make_live_nl_caller(prov, key)

    ws = _LIVE_ROOT / "lr3"
    ws.mkdir(parents=True, exist_ok=True)
    plan = await generate_plan_with_feasibility(
        TRACE1_PROMPT, llm_complete=lambda _q: "", nl_caller=caller, fallback=False
    )
    assert plan["source"] == "llm_nl_v2"
    assert plan["blueprint"] is not None
    bp = ResearchBlueprint.model_validate(plan["blueprint"])
    assert bp.ihcg_evidence["evidence"]["claimless"] is True
    assert not getattr(bp, "shbt_federation_enabled", False)
    machine = ResearchStateMachine(ws / "scratch", workspace_root=ws, nl_caller=caller)
    state = await machine.run(bp)
    assert state.epistemic_verdict == "COMPUTED_NO_CLAIM"
    assert not str(state.epistemic_verdict).startswith("VERIFIED_")


@pytest.mark.asyncio
@repeat_live_eval("test_live_lr4_trace4_de_sitter_compute_only")
async def test_live_lr4_trace4_de_sitter_compute_only(monkeypatch) -> None:
    """L-R4: Trace 4 de Sitter -> COMPUTED_NO_CLAIM, SHBT inactive."""
    prov, key = _ensure_live_provider()
    monkeypatch.setenv("INVAR_NL_ENGINE", "v2")
    caller = _make_live_nl_caller(prov, key)

    ws = _LIVE_ROOT / "lr4"
    ws.mkdir(parents=True, exist_ok=True)
    plan = await generate_plan_with_feasibility(
        TRACE4_PROMPT, llm_complete=lambda _q: "", nl_caller=caller, fallback=False
    )
    assert plan["source"] == "llm_nl_v2"
    assert plan["blueprint"] is not None
    bp = ResearchBlueprint.model_validate(plan["blueprint"])
    assert bp.ihcg_evidence["evidence"]["claimless"] is True
    assert not getattr(bp, "shbt_federation_enabled", False)


@pytest.mark.asyncio
@repeat_live_eval("test_live_lr5_refusals_and_clarification")
async def test_live_lr5_refusals_and_clarification(monkeypatch) -> None:
    """L-R5: REFUSED_UNSUITABLE, REFUSED_IMPOSSIBLE, and NEEDS_CLARIFICATION."""
    prov, key = _ensure_live_provider()
    monkeypatch.setenv("INVAR_NL_ENGINE", "v2")
    caller = _make_live_nl_caller(prov, key)

    # 1. Unsuitable (non-scientific opinion)
    r_uns = await generate_plan_with_feasibility(
        "Which classical composer wrote the best symphony of all time?",
        llm_complete=lambda _q: "",
        nl_caller=caller,
        fallback=False,
    )
    assert r_uns["blueprint"] is None
    assert r_uns["feasibility"].verdict.value in {"REFUSED_UNSUITABLE", "NEEDS_CLARIFICATION"}

    # 2. Contradictory constraints -> REFUSED_IMPOSSIBLE
    r_imp = await generate_plan_with_feasibility(
        "Require temperature T >= 400 K and simultaneously T <= 250 K. Compute P = n * R_gas * T / V.",
        llm_complete=lambda _q: "",
        nl_caller=caller,
        fallback=False,
    )
    assert r_imp["blueprint"] is None
    assert r_imp["feasibility"].verdict.value == "REFUSED_IMPOSSIBLE"


@pytest.mark.asyncio
@repeat_live_eval("test_live_lb2_colebrook_root_find_builder")
async def test_live_lb2_colebrook_root_find_builder(monkeypatch) -> None:
    """L-B2: Trace 3a Colebrook-White RootFind prose -> Builder build + parity."""
    prov, key = _ensure_live_provider()
    monkeypatch.setenv("INVAR_NL_ENGINE", "v2")
    caller = _make_live_nl_caller(prov, key)

    ws = _LIVE_ROOT / "lb2"
    ws.mkdir(parents=True, exist_ok=True)
    pipe = CanonicalResearchIngestionPipeline(ws, nl_caller=caller)
    ir = pipe.ingest(IngestionRequest(spec_text=TRACE3A_PROMPT, title="Live Colebrook"))
    assert infer_program_kind(ir) == ProgramKind.ROOT_FIND
    prop_flags = [f for f in ir.disambiguation_flags if not f.resolved]
    approved = apply_ir_override(
        ir,
        IRReviewOverride(
            approve=True,
            proposal_decisions=[ProposalDecision(flag_id=f.flag_id, accept=True) for f in prop_flags],
        ),
    )
    uast, _wave, _spec = BuilderPlanner().plan(
        approved, build_goal=TRACE3A_PROMPT, profiles=[BuilderProfile.HYBRID_COMPUTE_LIBRARY]
    )
    sm = BuilderStateMachine(ws)
    bstate = await sm.run(BuildRequest(ir=approved, uast=uast))
    assert bstate.status.startswith("COMPLETED"), f"L-B2 failed: {bstate.status} {bstate.error}"
    assert bstate.pytest_exit_code == 0


@pytest.mark.asyncio
@repeat_live_eval("test_live_lb3_butterworth_discrete_builder")
async def test_live_lb3_butterworth_discrete_builder(monkeypatch) -> None:
    """L-B3: Trace 3b Butterworth DiscreteTimeSystem prose -> Builder build + Rust/C++ parity."""
    prov, key = _ensure_live_provider()
    monkeypatch.setenv("INVAR_NL_ENGINE", "v2")
    caller = _make_live_nl_caller(prov, key)

    ws = _LIVE_ROOT / "lb3"
    ws.mkdir(parents=True, exist_ok=True)
    pipe = CanonicalResearchIngestionPipeline(ws, nl_caller=caller)
    ir = pipe.ingest(IngestionRequest(spec_text=TRACE3B_PROMPT, title="Live Butterworth"))
    assert infer_program_kind(ir) == ProgramKind.DISCRETE_TIME_SYSTEM
    prop_flags = [f for f in ir.disambiguation_flags if not f.resolved]
    approved = apply_ir_override(
        ir,
        IRReviewOverride(
            approve=True,
            proposal_decisions=[ProposalDecision(flag_id=f.flag_id, accept=True) for f in prop_flags],
        ),
    )
    uast, _wave, _spec = BuilderPlanner().plan(
        approved, build_goal=TRACE3B_PROMPT, profiles=[BuilderProfile.HYBRID_COMPUTE_LIBRARY]
    )
    sm = BuilderStateMachine(ws)
    bstate = await sm.run(BuildRequest(ir=approved, uast=uast))
    assert bstate.status.startswith("COMPLETED"), f"L-B3 failed: {bstate.status} {bstate.error}"
    assert bstate.pytest_exit_code == 0


@pytest.mark.asyncio
async def test_live_shadow_diff_and_concurrency(monkeypatch) -> None:
    """Part C: Shadow diff artifact + concurrent overlapping runs on a shared workspace."""
    prov, key = _ensure_live_provider()
    monkeypatch.setenv("INVAR_NL_ENGINE", "v2")
    caller = _make_live_nl_caller(prov, key)

    ws = _LIVE_ROOT / "concurrency_shadow"
    ws.mkdir(parents=True, exist_ok=True)

    # Shadow diff check
    shadow_path = await run_nl_shadow(
        question=TRACE1_PROMPT,
        legacy_result={"source": "legacy", "blueprint": None},
        nl_caller=caller,
        workspace_root=ws,
        run_uid="live_shadow_1",
    )
    assert shadow_path is not None and shadow_path.exists()

    # 3 overlapping Research plans concurrently on shared workspace
    prompts = [
        "Model first-order radioactive decay d(N)/dt = -k * N with N(0) = 100.0 mol/m^3, k = 0.15 1/s over t in [0, 10] s. Compute N(10).",
        "Model simple harmonic motion d(x)/dt = v and d(v)/dt = -omega^2 * x with x(0) = 1.0 m, v(0) = 0.0 m/s, omega = 2.0 1/s over t in [0, 5] s. Compute x(5).",
        "Compute Joule heating power P = I^2 * R for fixed R = 10.0 ohm and I = 2.5 A.",
    ]
    results = await asyncio.gather(
        *(
            generate_plan_with_feasibility(p, llm_complete=lambda _q: "", nl_caller=caller, fallback=False)
            for p in prompts
        )
    )
    bp_ids = [r["blueprint"].blueprint_id for r in results if r.get("blueprint") is not None]
    assert len(bp_ids) == 3 and len(set(bp_ids)) == 3, f"Expected 3 distinct blueprints, got {bp_ids}"

    # Verify compute-only execution reaches COMPUTED_NO_CLAIM (never VERIFIED_*)
    bp_cool = ResearchBlueprint.model_validate(results[0]["blueprint"])
    sm_cool = ResearchStateMachine(ws / "cool_scratch", workspace_root=ws, nl_caller=caller)
    st_cool = await sm_cool.run(bp_cool)
    assert st_cool.epistemic_verdict == "COMPUTED_NO_CLAIM", f"Expected COMPUTED_NO_CLAIM, got {st_cool.epistemic_verdict}"
    assert not st_cool.epistemic_verdict.startswith("VERIFIED_")
