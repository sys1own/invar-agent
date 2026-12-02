"""HTTP app and Vault sidecar tests for single-path NL v2."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from invar_agent.llm.structured import StructuredResult
from invar_agent.research.state_machine import ResearchStateMachine
from invar_agent.research.vault import write_vault_manifest
from invar_agent.schemas.research import ResearchBlueprint
from invar_agent.server import create_app
from tests.fixtures.nl.golden_blueprints import TRACE2, TRACE2_PROMPT


def test_trace2_through_http_plan_and_state_machine_verified_falsification(
    monkeypatch, tmp_path: Path
) -> None:
    import invar_agent.server as srv

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-mock-test-only")

    async def _mock_nl_caller(stage: str, messages: list[dict[str, str]], schema: Any) -> StructuredResult:
        if stage == "nl_stage1":
            return StructuredResult(ok=True, raw_text="derivation")
        return StructuredResult(ok=True, raw_text=json.dumps(TRACE2), parsed=TRACE2)

    monkeypatch.setattr(srv, "_nl_llm_callable", lambda _cfg: _mock_nl_caller)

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


def test_vault_sidecars_written_and_legacy_manifest_unchanged(tmp_path: Path) -> None:
    d1 = tmp_path / "run_legacy"
    d1.mkdir()
    (d1 / "metadata.json").write_text("{}", encoding="utf-8")
    m1 = write_vault_manifest(d1, run_id="r_legacy", epistemic_verdict="VERIFIED_DISCOVERY", status="VERIFIED")
    assert not (d1 / "intent_blueprint.json").exists()
    assert not (d1 / "nl_compile_report.json").exists()
    assert m1["manifest_digest"]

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
