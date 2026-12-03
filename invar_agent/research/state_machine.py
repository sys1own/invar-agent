"""Total 6-state Research FSM (PLANNED -> ADMITTED -> EXECUTED -> CERTIFIED -> SEALED | TERMINAL_INCONCLUSIVE).

Single-path v2 execution: zero post-seal LLM repair loops, zero reactive AST
mutators, immutable sealed blueprints, and guaranteed Vault + SSE sealing.
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import logging
import math
import os
import traceback
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Literal, Mapping, Optional

from ..ir.total_fsm import classify_exception_to_reason
from ..runtime.cabi_bridge import DynamicCABIBridge
from ..schemas.research import ResearchBlueprint, SimulationResult, StageTelemetry
from .accretion import code_hash
from .feasibility import _heuristic_verdict
from .kernel_exec import execute_contracts, lower_kernel, v9_transpiler_violations
from .scientific_integrity import validate_observables
from .search import LiteratureSearchClient
from .slot_schema import classify_slot_roles, validate_contract_slots, validate_slot_writes
from .smt import check_invariants_consistent

logger = logging.getLogger(__name__)

Phase = Literal["PLANNED", "ADMITTED", "EXECUTED", "CERTIFIED", "SEALED", "TERMINAL_INCONCLUSIVE"]
ProgressFn = Callable[[str, Dict[str, Any]], Awaitable[None]]


@dataclass
class ResearchRunState:
    """Immutable-contract research run state (no post-seal repair counter)."""

    blueprint: ResearchBlueprint
    run_uid: str = ""
    phase: Phase = "PLANNED"
    stage: str = "PLANNED"
    results: List[SimulationResult] = field(default_factory=list)
    aborted: bool = False
    status: str = "PENDING"
    research_stage: int = 1
    literature: List[Dict[str, Any]] = field(default_factory=list)
    checkpoint_path: Optional[str] = None
    refusal: Optional[Dict[str, Any]] = None
    report: Optional[str] = None
    ihcg: Any = None
    meaningfulness_certificate: Any = None
    canonical_signature: Any = None
    epistemic_verdict: str = "INCONCLUSIVE_UNVERIFIED"
    preserved_vs_enforced: Dict[str, Any] = field(default_factory=dict)
    precision_refined: bool = False
    executed_module_digest: Optional[str] = None
    reason_code: str = ""
    compile_repair_count: int = 0
    last_error: Optional[str] = None

    @property
    def certificate(self) -> Any:
        return self.meaningfulness_certificate

    def set_phase(self, phase: Phase) -> None:
        self.phase = phase
        self.stage = phase

    def snapshot(self) -> Dict[str, Any]:
        bp, cert = self.blueprint, self.meaningfulness_certificate
        return {
            "run_uid": self.run_uid, "blueprint_id": bp.blueprint_id, "title": bp.title,
            "phase": self.phase, "stage": self.stage, "status": self.status,
            "research_stage": self.research_stage, "target_research_stages": bp.target_research_stages,
            "verified_layers": [layer.layer_id for layer in bp.verified_layers],
            "evolution_history": [h.model_dump() for h in bp.evolution_history],
            "round": 1 if self.results else 0, "aborted": self.aborted,
            "checkpoint_path": self.checkpoint_path, "refusal": self.refusal, "report": self.report,
            "epistemic_verdict": self.epistemic_verdict, "reason_code": self.reason_code,
            "compile_repair_count": self.compile_repair_count,
            "meaningfulness_certificate": cert.model_dump(mode="json") if cert else None,
            "results": [r.model_dump() for r in self.results],
        }


class ResearchStateMachine:
    """Total 6-state FSM driving a sealed ResearchBlueprint to a Vault-archived verdict."""

    def __init__(
        self, workspace: Path, progress_cb: Optional[ProgressFn] = None, *,
        search_client: Optional[LiteratureSearchClient] = None, bridge: Optional[DynamicCABIBridge] = None,
        abort_flag: Optional[Callable[[], bool]] = None, workspace_root: Optional[Path] = None,
        verification_runner: Optional[Callable[..., Any]] = None,
        preretrieved_literature: Optional[List[Dict[str, Any]]] = None,
        literature_digest: Optional[str] = None, planner_result: Optional[Mapping[str, Any]] = None,
        **_ignored: Any,
    ) -> None:
        self.workspace = Path(workspace)
        self.progress_cb = progress_cb
        self.abort_flag = abort_flag
        self.planner_result: Dict[str, Any] = dict(planner_result) if isinstance(planner_result, Mapping) else {}
        self._preretrieved_literature: List[Dict[str, Any]] = list(preretrieved_literature or ())
        self._literature_digest = literature_digest
        if search_client is None:
            offline = os.environ.get("INVAR_OFFLINE") == "1" or (
                "PYTEST_CURRENT_TEST" in os.environ and os.environ.get("INVAR_RESEARCH_SEARCH_LIVE") != "1"
            )
            search_client = LiteratureSearchClient(offline=offline)
        self.search_client = search_client
        root = Path(workspace_root) if workspace_root else (
            self.workspace.parent if self.workspace.name == "research" else self.workspace
        )
        self.workspace_root = root
        self.bridge = bridge if bridge is not None else DynamicCABIBridge(root / ".invar" / "scratch" / "cabi")
        self.retrieved_sources: List[Dict[str, Any]] = []
        self._retrieved_source_keys: set[str] = set()
        self.blueprint: Optional[ResearchBlueprint] = None
        self._runtime_purity: Dict[str, Any] = {}
        self._verified_foundations: Dict[int, Any] = {}
        if verification_runner is None:
            from .default_verification import DefaultVerificationRunner
            verification_runner = DefaultVerificationRunner(self)
        self.verification_runner = verification_runner

    def _record_literature(self, items: Iterable[Dict[str, Any]]) -> int:
        added = 0
        for item in items or ():
            key = "|".join(str((item or {}).get(k) or "") for k in ("source", "title", "url"))
            if not key.strip("|") or key in self._retrieved_source_keys:
                continue
            self._retrieved_source_keys.add(key)
            self.retrieved_sources.append(dict(item))
            added += 1
        return added

    def _literature_count(self) -> int:
        return len(self.retrieved_sources)

    def _aborted(self, state: ResearchRunState) -> bool:
        if self.abort_flag is not None and self.abort_flag():
            state.aborted = True
        return state.aborted

    async def _emit(self, channel: str, event: str, data: Dict[str, Any]) -> None:
        if self.progress_cb is not None:
            await self.progress_cb(channel, {"event": event, **data, "event_version": "2.0"})

    async def emit_activity(self, stage: str, step: str, message: str, level: str = "info", telemetry: Optional[Dict[str, Any]] = None) -> None:
        await self._emit("activity_log", "activity", {
            "timestamp": datetime.now(timezone.utc).isoformat(), "stage": stage, "step": step,
            "message": message, "level": level, "literature_count": self._literature_count(), "telemetry": telemetry or {},
        })

    async def run(self, blueprint: ResearchBlueprint, *, run_uid: Optional[str] = None, planner_result: Optional[Mapping[str, Any]] = None) -> ResearchRunState:
        """Execute a sealed ResearchBlueprint through the 6-state Total FSM."""
        from ..llm.telemetry import _ACTIVE_SESSION, llm_telemetry_scope, run_context_scope

        uid = run_uid or blueprint.blueprint_id or uuid.uuid4().hex[:12]
        pr = dict(planner_result) if isinstance(planner_result, Mapping) else dict(self.planner_result)
        self.planner_result = pr
        if _ACTIVE_SESSION.get() is None:
            with llm_telemetry_scope(run_id=uid), run_context_scope(uid):
                return await self._run_scoped(blueprint, uid, pr)
        with run_context_scope(uid):
            return await self._run_scoped(blueprint, uid, pr)

    async def _run_scoped(self, blueprint: ResearchBlueprint, run_uid: str, pr: Dict[str, Any]) -> ResearchRunState:
        self._runtime_purity = {}
        repair_count = int(pr.get("compile_repair_count") or 0)
        if not repair_count and isinstance(pr.get("nl_report"), dict):
            repair_count = int(pr["nl_report"].get("repair_rounds") or 0)
        state = ResearchRunState(blueprint=blueprint, run_uid=run_uid, compile_repair_count=repair_count)
        if self._preretrieved_literature:
            self._record_literature(self._preretrieved_literature)
            state.literature = list(self.retrieved_sources)
        elif getattr(blueprint, "retrieved_sources", None):
            self._record_literature(blueprint.retrieved_sources)
            state.literature = list(self.retrieved_sources)
        self.blueprint = blueprint
        try:
            await self._admit(state, pr)
            if state.phase == "ADMITTED":
                await self._execute(state)
            if state.phase == "EXECUTED":
                await self._certify(state)
        except Exception as exc:  # noqa: BLE001 - Total FSM boundary
            _, reason = classify_exception_to_reason(exc)
            state.reason_code = reason.value
            state.last_error = f"{type(exc).__name__}: {exc}"
            state.status = state.epistemic_verdict = "INCONCLUSIVE_UNVERIFIED"
            state.set_phase("TERMINAL_INCONCLUSIVE")
            logger.error("Research FSM caught exception [%s]: %s", reason.value, traceback.format_exc())
        finally:
            await self._seal(state, pr)
            try:
                if hasattr(self.bridge, "cleanup_scratch"):
                    self.bridge.cleanup_scratch()
            except Exception:  # noqa: BLE001
                pass
            gc.collect()
        return state

    def _fail_inconclusive(self, state: ResearchRunState, reason_code: str, detail: str = "") -> None:
        from .epistemic import incomplete_certificate

        state.reason_code = reason_code
        state.last_error = detail or reason_code
        state.status = state.epistemic_verdict = "INCONCLUSIVE_UNVERIFIED"
        state.meaningfulness_certificate = incomplete_certificate(
            state.blueprint.blueprint_id,
            state.blueprint.falsifiable_hypothesis,
            f"{reason_code}: {detail}" if detail else reason_code,
        )
        state.set_phase("TERMINAL_INCONCLUSIVE")

    async def _admit(self, state: ResearchRunState, pr: Dict[str, Any]) -> None:
        """PLANNED -> ADMITTED (or CERTIFIED on deductive falsification, or TERMINAL_INCONCLUSIVE)."""
        if self._aborted(state):
            state.status = state.reason_code = "ABORTED"
            state.set_phase("TERMINAL_INCONCLUSIVE")
            return
        bp = state.blueprint
        feas = getattr(bp, "feasibility", None)
        raw_v = getattr(getattr(feas, "verdict", None), "value", getattr(feas, "verdict", None))
        bp_verdict = str(raw_v or "").upper()
        if bp_verdict not in ("OPTIMAL_DIRECT", "REFORMULATED_SURROGATE"):
            ref_obj = feas if (bp_verdict.startswith("REFUSED") and feas is not None) else _heuristic_verdict(f"{bp.title}. {bp.falsifiable_hypothesis}")
            ref_v = bp_verdict if (bp_verdict.startswith("REFUSED") and feas is not None) else str(ref_obj.verdict.value).upper()
            if ref_v.startswith("REFUSED"):
                state.status, state.epistemic_verdict, state.reason_code = "REFUSED", ref_v, ref_v
                state.refusal = ref_obj.model_dump() if hasattr(ref_obj, "model_dump") else dict(ref_obj)
                state.set_phase("TERMINAL_INCONCLUSIVE")
                await self._emit("search_log", "refused", {"feasibility": state.refusal})
                return

        if isinstance(bp.ihcg_evidence, dict) and bp.ihcg_evidence.get("extensions"):
            self._fail_inconclusive(state, "MULTISTAGE_UNSUPPORTED", "Single-stage v2 FSM only.")
            return
        if bp.target_research_stages > 1:
            bp = bp.model_copy(update={"target_research_stages": 1})
            state.blueprint = self.blueprint = bp

        bp_commit = str(getattr(bp, "sciir_commitment_blake3", "") or "")
        sci_dict = pr.get("sci_ir") if isinstance(pr.get("sci_ir"), dict) else {}
        pr_commit = str(
            pr.get("sciir_commitment_blake3")
            or getattr(pr.get("sealed_sciir"), "sciir_commitment_blake3", "")
            or sci_dict.get("commitment", "")
            or ""
        )
        if bp_commit and pr_commit and bp_commit != pr_commit:
            self._fail_inconclusive(state, "SCIIR_COMMITMENT_MISMATCH", f"{bp_commit[:16]} != {pr_commit[:16]}")
            return

        from .epistemic import compile_blueprint_ihcg
        from .formal_evidence import attach_formal_evidence

        try:
            bp = attach_formal_evidence(bp)
            state.blueprint = self.blueprint = bp
        except (ValueError, SyntaxError) as exc:
            self._fail_inconclusive(state, "FORMAL_INGEST_REJECTED", str(exc))
            return
        try:
            state.ihcg = compile_blueprint_ihcg(bp)
        except ValueError as exc:
            self._fail_inconclusive(state, "IHCG_COMPILE_REJECTED", str(exc))
            return

        violations = v9_transpiler_violations(bp.code_template or "")
        if violations:
            self._fail_inconclusive(state, "PREWRITE_GUARD_REJECTED", "; ".join(violations[:5]))
            return
        if state.ihcg is None and bp.variable_map and bp.contracts:
            roles = classify_slot_roles(bp.variable_map, None, bp.contracts, explicit_roles=bp.slot_roles)
            try:
                errs = list(validate_contract_slots(bp.contracts, bp.variable_map) or ()) + list(validate_slot_writes(bp.code_template or "", bp.variable_map, roles) or ()) + list(validate_observables(bp.code_template or "", bp.contracts, bp.variable_map, roles) or ())
            except ValueError as exc:
                self._fail_inconclusive(state, "CONTRACT_SLOT_REJECTED", str(exc)); return
            hard_errs = [e for e in errs if "FATAL" in str(e).upper()]
            if hard_errs:
                self._fail_inconclusive(state, "CONTRACT_SLOT_REJECTED", "; ".join(hard_errs[:5])); return

        if state.ihcg is not None and not state.ihcg.claimless:
            await self._evaluate_epistemic(state, phase="deductive", code=bp.code_template)
            if state.epistemic_verdict == "VERIFIED_FALSIFICATION":
                state.status = "VERIFIED_FALSIFICATION"; state.set_phase("CERTIFIED")
                await self._emit("goi_stream", "phase_transition", {"phase": "CERTIFIED", "verdict": state.epistemic_verdict}); return

        if bp.contracts:
            assertions = [inv.assertion for c in bp.contracts for inv in (c.invariants or []) if getattr(inv, "assertion", None)]
            if assertions and check_invariants_consistent(assertions).satisfiable is False:
                self._fail_inconclusive(state, "INVARIANTS_UNSAT", "Contract invariants are mutually inconsistent."); return

        state.set_phase("ADMITTED")
        await self._emit("search_log", "literature", {"count": self._literature_count()})
        await self._emit("goi_stream", "phase_transition", {"phase": "ADMITTED", "blueprint_id": bp.blueprint_id})

    async def _execute(self, state: ResearchRunState) -> None:
        """ADMITTED -> EXECUTED: execute sealed bp.code_template byte-identical with verbatim initial_state."""
        if self._aborted(state):
            state.status = state.reason_code = "ABORTED"
            state.set_phase("TERMINAL_INCONCLUSIVE")
            return
        bp = state.blueprint
        code = bp.code_template
        state.executed_module_digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
        state.blueprint = self.blueprint = bp.model_copy(update={"unified_module_code": code})
        self._last_uast, _cpp, state.results = await execute_contracts(
            self.bridge, bp, code, runtime_purity_sink=self._runtime_purity, emit_cb=self._emit, activity_cb=self.emit_activity
        )
        state.set_phase("EXECUTED")
        await self._emit("research", "phase_transition", {
            "phase": "EXECUTED", "contracts": len(state.results), "statuses": [r.status for r in state.results],
        })

    async def _certify(self, state: ResearchRunState) -> None:
        """EXECUTED -> CERTIFIED | TERMINAL_INCONCLUSIVE via 8-gate epistemic engine."""
        if self._aborted(state):
            state.status = state.reason_code = "ABORTED"
            state.set_phase("TERMINAL_INCONCLUSIVE")
            return
        bp, code = state.blueprint, state.blueprint.code_template
        if state.ihcg is not None and not state.ihcg.claimless:
            uast = getattr(self, "_last_uast", None)
            if uast is None:
                try:
                    uast, _ = lower_kernel(code)
                except Exception:  # noqa: BLE001
                    uast = None
            await self._evaluate_epistemic(state, phase="post_execution", code=code, uast=uast)
            if state.epistemic_verdict in {"VERIFIED_DISCOVERY", "VERIFIED_BOUNDARY_DISCOVERY", "VERIFIED_FALSIFICATION"}:
                state.status = state.epistemic_verdict
                state.set_phase("CERTIFIED")
            else:
                state.status = "INCONCLUSIVE_UNVERIFIED"
                state.reason_code = state.reason_code or "EPISTEMIC_NOT_CERTIFIED"
                state.set_phase("TERMINAL_INCONCLUSIVE")
        elif state.results and all(r.status == "VERIFIED" for r in state.results):
            state.status = "VERIFIED"
            state.set_phase("CERTIFIED")
        else:
            state.status = "FAILED"
            state.reason_code = state.reason_code or "CONTRACT_VERIFICATION_FAILED"
            state.set_phase("TERMINAL_INCONCLUSIVE")

        stage_st = "VERIFIED" if state.status in {"VERIFIED", "VERIFIED_DISCOVERY", "VERIFIED_BOUNDARY_DISCOVERY", "COMPUTED_NO_CLAIM"} else "FALSIFIED" if state.status == "VERIFIED_FALSIFICATION" else "REFUSED" if state.status == "REFUSED" else "ERROR"
        state.blueprint = self.blueprint = bp.model_copy(update={
            "evolution_history": list(bp.evolution_history) + [StageTelemetry(
                stage=1, status=stage_st, bundle_hash=state.results[-1].bundle_hash if state.results else "",
                telemetry=dict(state.results[-1].telemetry) if state.results else {},
                note=state.reason_code or state.epistemic_verdict, timestamp=datetime.now(timezone.utc).timestamp(),
            )]
        })
        await self._emit("research", "phase_transition", {"phase": state.phase, "status": state.status, "epistemic_verdict": state.epistemic_verdict})

    async def _evaluate_epistemic(self, state: ResearchRunState, *, phase: str, code: str, uast: Any = None) -> Any:
        if state.ihcg is None or state.ihcg.claimless or self.verification_runner is None:
            return None
        from .epistemic import evaluate_execution, incomplete_certificate
        from .vault import ResearchVaultManager
        try:
            evidence = self.verification_runner(phase=phase, state=state, code=code, uast=uast, results=state.results)
            if inspect.isawaitable(evidence):
                evidence = await evidence
            if evidence is None:
                return None
            for domain, audit in self._runtime_purity.items():
                enforced = audit.projected_steps > 0 or audit.stabilized_steps > 0
                violations = (*evidence.purity.violations, "RUNTIME_ENFORCEMENT") if enforced else evidence.purity.violations
                state.preserved_vs_enforced[domain] = audit.model_copy(update={"static_purity_passed": evidence.purity.static_purity_passed and not enforced, "violations": violations})
                if enforced:
                    evidence = replace(evidence, purity=evidence.purity.model_copy(update={"static_purity_passed": False, "violations": violations}))
            state.preserved_vs_enforced[evidence.purity.domain_tag] = evidence.purity
            cert, sig, decision = evaluate_execution(
                state.blueprint, state.ihcg, evidence, executable_digest=code_hash(code),
                vault=ResearchVaultManager(self.workspace_root), attempt=0,
                precision_refined=state.precision_refined, preserved=state.preserved_vs_enforced,
            )
            state.meaningfulness_certificate, state.canonical_signature = cert, sig
            state.epistemic_verdict = cert.epistemic_verdict.value
            if state.epistemic_verdict == "VERIFIED_DISCOVERY":
                self._verified_foundations[1] = (state.ihcg, state.blueprint, code)
            await self._emit("accelerator_log", "purity_audit", {"audit": evidence.purity.model_dump(mode="json"), "research_stage": 1})
            await self._emit("accelerator_log", "epistemic_route", {"action": decision.action, "epistemic_verdict": state.epistemic_verdict})
            return decision
        except (ValueError, KeyError, TypeError) as err:
            state.meaningfulness_certificate = incomplete_certificate(state.blueprint.blueprint_id, state.blueprint.falsifiable_hypothesis, f"FORMAL_EVIDENCE_UNVERIFIED: {err}")
            state.epistemic_verdict = "INCONCLUSIVE_UNVERIFIED"
            state.reason_code = str(err).split(":", 1)[0].strip() or "FORMAL_EVIDENCE_UNVERIFIED"
            await self._emit("accelerator_log", "epistemic_unverified", {"reason": str(err)})
            return None

    async def _seal(self, state: ResearchRunState, pr: Dict[str, Any]) -> None:
        """CERTIFIED | TERMINAL_INCONCLUSIVE -> SEALED: certificate, report, Vault v2, SSE terminal."""
        from ..llm.telemetry import get_llm_telemetry_summary
        from .epistemic import incomplete_certificate
        from .report import render_meaningfulness_certificate
        from .reporter import generate_comprehensive_research_report
        from .vault import ResearchVaultManager

        state.preserved_vs_enforced.update(self._runtime_purity)
        if state.meaningfulness_certificate is None:
            is_nl_v2 = str(state.blueprint.blueprint_id or "").startswith("nl_") or pr.get("source") == "llm_nl_v2"
            if is_nl_v2 and state.ihcg is not None and state.ihcg.claimless and state.status == "VERIFIED" and state.results:
                state.meaningfulness_certificate = self._seal_computation_cert(state)
                state.epistemic_verdict = state.status = "COMPUTED_NO_CLAIM"
            else:
                reason = state.reason_code or (
                    "NO_PROMPT_GROUNDED_HYPOTHESIS" if state.ihcg is not None and state.ihcg.claimless
                    else "FORMAL_IHCG_OR_EXECUTION_EVIDENCE_MISSING"
                )
                state.meaningfulness_certificate = incomplete_certificate(
                    state.blueprint.blueprint_id, state.blueprint.falsifiable_hypothesis, reason, diagnostics={"feasibility": state.refusal} if state.refusal else None
                )

        if state.executed_module_digest is not None:
            archived = state.blueprint.unified_module_code or state.blueprint.code_template or ""
            if hashlib.sha256(archived.encode("utf-8")).hexdigest() != state.executed_module_digest:
                state.epistemic_verdict = state.status = "INCONCLUSIVE_UNVERIFIED"
                state.meaningfulness_certificate = incomplete_certificate(
                    state.blueprint.blueprint_id, state.blueprint.falsifiable_hypothesis, "EXECUTED_ARCHIVE_DIGEST_MISMATCH"
                )
                state.set_phase("TERMINAL_INCONCLUSIVE")

        telemetry_last = dict(state.results[-1].telemetry) if state.results else {}
        try:
            state.report = generate_comprehensive_research_report(
                state.blueprint, telemetry_last, state.literature,
                results=state.results, status=state.status,
                checkpoint_path=state.checkpoint_path, epistemic_verdict=state.epistemic_verdict,
            )
        except Exception as exc:  # noqa: BLE001
            state.report = f"(report synthesis failed: {str(exc)[:200]})"
        state.report += "\n\n" + render_meaningfulness_certificate(state.meaningfulness_certificate, state.preserved_vs_enforced)

        report_path: Optional[Path] = None
        try:
            vault = ResearchVaultManager(self.workspace_root)
            telemetry_all: Dict[str, Any] = {}
            for r in state.results:
                telemetry_all.update(getattr(r, "telemetry", {}) or {})
            llm_summary = get_llm_telemetry_summary()
            for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "cache_hit_tokens", "total_calls", "total_latency_s"):
                telemetry_all[f"llm_{k}"] = float(llm_summary.get(k, 0))
            meta = vault.register_run(
                run_id=state.blueprint.blueprint_id, title=state.blueprint.title, blueprint=state.blueprint,
                report_md=state.report, status=state.status, telemetry=telemetry_all,
                target_backend=str(telemetry_all.get("backend") or telemetry_all.get("target_backend") or ""),
                literature_count=self._literature_count() or len(state.literature),
                meaningfulness_certificate=state.meaningfulness_certificate, canonical_signature=state.canonical_signature,
                llm_telemetry=llm_summary, sci_ir=pr.get("sci_ir"), intent_blueprint_jcs=pr.get("intent_blueprint_jcs"),
                nl_compile_report=pr.get("nl_report"), source=str(pr.get("source") or ""),
                compile_repair_count=state.compile_repair_count,
                sciir_commitment_blake3=str(getattr(state.blueprint, "sciir_commitment_blake3", "") or ""),
            )
            report_path = vault.run_dir(state.blueprint.blueprint_id) / "report.md"
            await self._emit("accelerator_log", "vault_archived", {"run_id": meta.get("run_id"), "status": state.status})
            await self._emit("accelerator_log", "vault_updated", {"run_id": meta.get("run_id"), "status": state.status})
        except Exception as exc:  # noqa: BLE001
            await self._emit("accelerator_log", "vault_archive_error", {"error": str(exc)[:200]})

        if state.phase == "CERTIFIED":
            state.set_phase("SEALED")

        await self._emit("accelerator_log", "research_completed", {
            "phase": state.phase, "epistemic_verdict": state.epistemic_verdict,
            "meaningfulness_certificate": state.meaningfulness_certificate.model_dump(mode="json"),
            "status": state.status, "reason_code": state.reason_code, "refusal": state.refusal,
            "compile_repair_count": state.compile_repair_count, "report": state.report,
            "run_id": state.blueprint.blueprint_id, "report_path": str(report_path) if report_path else "",
            "literature_count": self._literature_count() or len(state.literature),
        })

    @staticmethod
    def _seal_computation_cert(state: ResearchRunState) -> Any:
        import blake3 as _b3
        from .claims import ComputationCertificate, ComputedQuantity, seal_computation_certificate

        qtys = [
            ComputedQuantity(name=str(k), expression=str(k), unit="1", value=float(v), lo=float(v), hi=float(v), epsilon_total=0.0, method="ALGEBRAIC_INTERVAL")
            for r in state.results for k, v in (getattr(r, "telemetry", None) or {}).items()
            if isinstance(v, (int, float)) and math.isfinite(float(v))
        ] or [ComputedQuantity(name="computed_state", expression="state", unit="1", value=0.0, lo=0.0, hi=0.0, epsilon_total=0.0, method="ALGEBRAIC_INTERVAL")]
        return seal_computation_certificate(ComputationCertificate(
            run_id=state.blueprint.blueprint_id,
            ihcg_digest=getattr(state.ihcg, "ihcg_digest", "") or "0" * 64,
            uast_digest=state.executed_module_digest or "0" * 64,
            purity_audit={"preserved_vs_enforced": {k: str(v) for k, v in state.preserved_vs_enforced.items()}},
            quantities=tuple(qtys[:32]), claim_set_digest=_b3.blake3(b"claimless").hexdigest(), blake3_receipt="0" * 64,
        ))
