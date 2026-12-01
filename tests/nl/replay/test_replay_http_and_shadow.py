"""Sprint 2 HTTP app, shadow-mode isolation, and Vault sidecar tests."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest

from invar_agent.llm.structured import StructuredResult
from invar_agent.research.nl_shadow import run_nl_shadow
from invar_agent.research.state_machine import ResearchStateMachine
from invar_agent.research.vault import write_vault_manifest
from invar_agent.schemas.research import ResearchBlueprint
from invar_agent.server import create_app
from tests.fixtures.nl.golden_blueprints import TRACE1, TRACE1_PROMPT, TRACE2, TRACE2_PROMPT


def test_trace2_through_http_plan_and_state_machine_verified_falsification(
    monkeypatch, tmp_path: Path
) -> None:
    import invar_agent.server as srv

    monkeypatch.setenv("INVAR_NL_ENGINE", "v2")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-mock-test-only")

    async def _mock_nl_caller(stage: str, messages: list[dict[str, str]], schema: Any) -> StructuredResult:
        if stage == "nl_stage1":
            return StructuredResult(ok=True, raw_text="derivation")
        return StructuredResult(ok=True, raw_text=json.dumps(TRACE2), parsed=TRACE2)

    monkeypatch.setattr(srv, "_nl_llm_callable", lambda _cfg: _mock_nl_caller)
    monkeypatch.setattr(srv, "_plan_llm_callable", lambda _cfg: (lambda _q: ""))

    client = TestClient(create_app(workspace_root=tmp_path))
    resp = client.post("/api/v1/research/plan", json={"question": TRACE2_PROMPT})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body.get("blueprint") is not None
    bp = ResearchBlueprint.model_validate(body["blueprint"])

    async def _run() -> Any:
        machine = ResearchStateMachine(tmp_path / "scratch", workspace_root=tmp_path, nl_caller=_mock_nl_caller)
        return await machine.run(bp)

    state = asyncio.run(_run())
    assert state.epistemic_verdict == "VERIFIED_FALSIFICATION"
    assert state.heal_count == 0


@pytest.mark.asyncio
async def test_shadow_mode_writes_diff_and_never_raises_on_fault(tmp_path: Path) -> None:
    async def _ok_caller(stage: str, messages: list[dict[str, str]], schema: Any) -> StructuredResult:
        if stage == "nl_stage1":
            return StructuredResult(ok=True, raw_text="derivation")
        return StructuredResult(ok=True, raw_text=json.dumps(TRACE1), parsed=TRACE1)

    legacy_stub = {"source": "legacy", "blueprint": None, "feasibility": {"verdict": "OPTIMAL_DIRECT"}}
    out_path = await run_nl_shadow(
        question=TRACE1_PROMPT,
        legacy_result=legacy_stub,
        nl_caller=_ok_caller,
        workspace_root=tmp_path,
        run_uid="shadow_test_1",
    )
    assert out_path is not None and out_path.exists()
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["run_uid"] == "shadow_test_1"
    assert data["v2_ok"] is True

    async def _boom_caller(stage: str, messages: list[dict[str, str]], schema: Any) -> StructuredResult:
        raise RuntimeError("simulated shadow provider failure")

    # Fault in shadow mode must be swallowed (never impact live legacy path)
    failed = await run_nl_shadow(
        question=TRACE1_PROMPT,
        legacy_result=legacy_stub,
        nl_caller=_boom_caller,
        workspace_root=tmp_path,
        run_uid="shadow_test_2",
    )
    assert failed is None or failed.exists()


def test_vault_sidecars_written_and_legacy_manifest_unchanged(tmp_path: Path) -> None:
    # Without NL sidecars: manifest has no intent_blueprint/nl_compile_report files
    d1 = tmp_path / "run_legacy"
    d1.mkdir()
    (d1 / "metadata.json").write_text("{}", encoding="utf-8")
    m1 = write_vault_manifest(d1, run_id="r_legacy", epistemic_verdict="VERIFIED_DISCOVERY", status="VERIFIED")
    assert not (d1 / "intent_blueprint.json").exists()
    assert not (d1 / "nl_compile_report.json").exists()
    assert m1["manifest_digest"]

    # With NL sidecars present in run directory: both files are hashed in manifest
    d2 = tmp_path / "run_v2"
    d2.mkdir()
    (d2 / "metadata.json").write_text("{}", encoding="utf-8")
    (d2 / "intent_blueprint.json").write_text('{"schema_version":"invar.intent.v1"}', encoding="utf-8")
    (d2 / "nl_compile_report.json").write_text('{"ok":true,"compile_repair_count":0}', encoding="utf-8")
    m2 = write_vault_manifest(
        d2,
        run_id="r_v2",
        epistemic_verdict="VERIFIED_DISCOVERY",
        status="VERIFIED",
    )
    assert "intent_blueprint.json" in m2["artifacts"]
    assert "nl_compile_report.json" in m2["artifacts"]
