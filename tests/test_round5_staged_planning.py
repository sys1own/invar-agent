import json

from fastapi.testclient import TestClient

from invar_agent import server
from invar_agent.llm.telemetry import record_llm_call
from invar_agent.research.vault import ResearchVaultManager, verify_vault_manifest


def test_planning_internal_fault_persists_scoped_bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_STATE", None)

    async def retrieval(*_args, **_kwargs):
        return [], "", "offline"

    async def unexpected(*_args, **_kwargs):
        record_llm_call(model="offline-test")
        raise NameError("undefined at runtime")

    monkeypatch.setattr("invar_agent.research.search.retrieve_before_sealing", retrieval)
    monkeypatch.setattr(server, "plan_research", unexpected)
    with TestClient(server.create_app(workspace_root=tmp_path)) as client:
        response = client.post("/api/v1/research/run", json={"question": "Compute a scalar output", "async_plan": True})
        assert response.status_code == 202
    directory = ResearchVaultManager(tmp_path).run_dir(response.json()["run_uid"])
    manifest = verify_vault_manifest(directory)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["created_at"].endswith("Z")
    assert metadata["failure_reason"] == "INTERNAL_FAULT"
    assert metadata["diagnostics"]["receipt"]["terminal_state"] == "INTERNAL_FAULT"
    assert manifest["epistemic_verdict"] == "INCONCLUSIVE_UNVERIFIED"
    assert manifest["llm_telemetry"] == metadata["llm_telemetry"]
    assert metadata["llm_telemetry"]["total_calls"] == 1
