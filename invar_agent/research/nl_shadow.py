"""Shadow-mode runner for `INVAR_NL_ENGINE=shadow` (Section 3.5).

Runs v2 Stage 1, Stage 2, compile, scope check, and seal ONLY (no Vault write,
no SSE event, no Z3 gate). Caps at 1 concurrent shadow and 180s wall timeout.
Writes a redacted, relative-path JSON record to `<workspace>/.invar/nl_shadow/<run_uid>.json`.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import re
import time
from typing import Any

from invar_agent.llm.errors import redact_secrets
from invar_agent.llm.telemetry import llm_telemetry_scope
from invar_agent.nl.frontend import NLCaller, run_frontend

_SHADOW_SEM = asyncio.Semaphore(1)
_SHADOW_TIMEOUT_S = 180.0


async def run_nl_shadow(
    *,
    question: str,
    nl_caller: NLCaller,
    legacy_result: dict[str, Any],
    workspace_root: Path | str,
    run_uid: str,
    api_key: str | None = None,
) -> Path | None:
    """Execute one bounded shadow comparison and write a redacted record. Never raises."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_uid or "shadow"):
        safe_uid = "shadow"
    else:
        safe_uid = run_uid

    if _SHADOW_SEM.locked():
        return None

    async with _SHADOW_SEM:
        t0 = time.perf_counter()
        record: dict[str, Any] = {
            "schema_version": "invar.nl_shadow.v1",
            "run_uid": safe_uid,
            "elapsed_s": 0.0,
            "v2_ok": False,
            "error": "shadow did not complete",
        }
        try:
            # Shadow calls must not contaminate the legacy run's Vault telemetry.
            # The context is copied into asyncio.to_thread workers, so structured
            # provider calls land in this isolated session rather than the caller's.
            with llm_telemetry_scope(run_id=f"nl_shadow_{safe_uid}"):
                fe = await asyncio.wait_for(
                    run_frontend(question, mode="research", llm_caller=nl_caller),
                    timeout=_SHADOW_TIMEOUT_S,
                )
            elapsed_s = time.perf_counter() - t0
            legacy_feas = legacy_result.get("feasibility")
            legacy_verdict = getattr(getattr(legacy_feas, "verdict", None), "value", str(legacy_feas or ""))
            record = {
                "schema_version": "invar.nl_shadow.v1",
                "run_uid": safe_uid,
                "elapsed_s": round(elapsed_s, 3),
                "legacy_source": str(legacy_result.get("source") or ""),
                "legacy_feasibility": legacy_verdict,
                "legacy_has_blueprint": legacy_result.get("blueprint") is not None,
                "v2_ok": fe.ok,
                "v2_early_verdict": fe.early_verdict,
                "v2_reason_code": fe.reason_code.value,
                "v2_compile_repair_count": fe.compile_repair_count,
                "v2_blueprint_digest": fe.compile_result.blueprint_digest if fe.compile_result else "",
                "v2_sciir_commitment": (
                    fe.compile_result.sealed_sciir.sciir_commitment_blake3
                    if fe.compile_result and fe.compile_result.sealed_sciir
                    else ""
                ),
                "v2_diagnostics": [d.model_dump(mode="json") for d in fe.diagnostics],
                "v2_advisories": list(fe.advisories),
            }
        except BaseException as exc:  # asyncio.CancelledError is BaseException
            record = {
                "schema_version": "invar.nl_shadow.v1",
                "run_uid": safe_uid,
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "v2_ok": False,
                "error": redact_secrets(f"{type(exc).__name__}: {exc}", api_key=api_key),
            }
        finally:
            try:
                out_dir = Path(workspace_root) / ".invar" / "nl_shadow"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / f"{safe_uid}.json"
                raw = redact_secrets(json.dumps(record, indent=2, sort_keys=True, ensure_ascii=True), api_key=api_key)
                out_path.write_text(raw, encoding="utf-8")
            except Exception:
                return None
        return out_path
