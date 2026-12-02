"""Web server and export tests: FastAPI endpoints and curated exports."""
from __future__ import annotations

import io
import json
import sys
import textwrap
import zipfile

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

import invar_agent.server as server
from invar_agent.server import create_app


def _sample_workspace(tmp_path):
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (tmp_path / "test_calc.py").write_text("from calc import add\n\ndef test_add():\n    assert add(1, 2) == 3\n", encoding="utf-8")
    (tmp_path / "conftest.py").write_text("", encoding="utf-8")
    return tmp_path


@pytest.fixture()
def client(tmp_path, monkeypatch):
    for var in ("GEMINI_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY",
                "OPENROUTER_API_KEY", "INVAR_API_KEY", "INVAR_LLM_PROVIDER"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("INVAR_CONFIG_PATH", str(tmp_path / "invar-config.json"))
    ws = tmp_path / "ws"
    ws.mkdir()
    _sample_workspace(ws)
    monkeypatch.setattr(server, "_STATE", None)
    app = create_app(str(ws))
    return TestClient(app), ws


def test_index_and_status(client):
    tc, _ = client
    resp = tc.get("/")
    assert resp.status_code == 200
    html = resp.text
    assert "invar" in html.lower()
    # No legacy accelerate menu / .aero bloat.
    assert "Accelerate" not in html
    assert ".aero" not in html

    status = tc.get("/api/status").json()
    assert status["kernel"] == "invar-agent"
    assert "native_core_status" in status
    assert "llm" in status
    assert "solver" in status


def test_workspace_export_zip(client):
    tc, _ = client
    z = tc.get("/api/v1/workspace/export-zip")
    assert z.status_code == 200
    assert z.content[:2] == b"PK"
    with zipfile.ZipFile(io.BytesIO(z.content)) as zf:
        names = zf.namelist()
        assert "calc.py" in names


def test_config_endpoint(client, monkeypatch):
    tc, _ = client

    def fake_validate(provider, api_key, tier_overrides=None, **kwargs):
        return {"valid": True, "error": None, "models": ["gemini-3.8-flash"],
                "tier_models": {"fast": "gemini-3.8-flash", "reasoning": "gemini-3.1-pro-preview"},
                "warnings": []}

    monkeypatch.setattr("invar_agent.server.validate_provider", fake_validate)
    resp = tc.post("/api/config", json={"provider": "gemini", "api_key": "test-key-123"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["configured"] is True
    assert data["api_key_set"] is True
    assert data["key_validated"] is True
    # The key is never echoed back.
    assert "test-key-123" not in json.dumps(data)
    status = tc.get("/api/status").json()
    assert status["llm"]["provider"] == "gemini"
    assert status["llm"]["configured"] is True
    assert status["llm"]["source"] == "ui"


def test_workspace_tree_and_file(client):
    tc, _ = client
    tree = tc.get("/api/workspace/tree")
    assert tree.status_code == 200
    data = tree.json()
    names = {c["name"] for c in data["children"]}
    assert {"calc.py", "test_calc.py", "conftest.py"} <= names

    f = tc.get("/api/workspace/file", params={"path": "calc.py"})
    assert f.status_code == 200
    assert "def add" in f.json()["content"]

    missing = tc.get("/api/workspace/file", params={"path": "nope.py"})
    assert missing.status_code == 404

    traversal = tc.get("/api/workspace/file", params={"path": "../outside.py"})
    assert traversal.status_code == 403
