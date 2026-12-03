"""DeepSeek native support: tier model routing, OpenAI-SDK adapter, key validation."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

httpx = pytest.importorskip("httpx")
fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

import invar_agent.server as server
from invar_agent.config import DEFAULT_TIER_MODELS, RETIRED_DEEPSEEK_MODELS, Tier, resolve_tier_model
from invar_agent.llm.clients import get_llm_client
from invar_agent.llm.deepseek import DeepSeekChatClient, complete, validate_api_key
from invar_agent.llm.telemetry import llm_call_context, run_context_scope
from invar_agent.server import create_app


@pytest.fixture(autouse=True)
def _hermetic_env(monkeypatch, tmp_path_factory):
    """Never leak real provider keys, tier overrides or file config into these tests."""
    for var in (
        "GEMINI_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "OPENROUTER_API_KEY",
        "INVAR_API_KEY", "INVAR_LLM_PROVIDER", "INVAR_LLM_TIER_FAST", "INVAR_LLM_TIER_REASONING",
        "DEEPSEEK_MODEL_FAST", "DEEPSEEK_MODEL_REASONING",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("INVAR_CONFIG_PATH", str(tmp_path_factory.mktemp("cfg") / "config.json"))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")


# ---------------------------------------------------------------------------
# Unit: model resolution
# ---------------------------------------------------------------------------

def test_deepseek_default_tier_models():
    assert DEFAULT_TIER_MODELS["deepseek"] == {"fast": "deepseek-flash", "reasoning": "deepseek-v4-pro"}
    assert resolve_tier_model("deepseek", "fast") == "deepseek-flash"
    assert resolve_tier_model("deepseek", Tier.FAST) == "deepseek-flash"
    assert resolve_tier_model("deepseek", Tier.REASONING) == "deepseek-v4-pro"


def test_no_retired_deepseek_model_ids_anywhere():
    """deepseek-chat / deepseek-reasoner were retired on 2026-07-24 (400 errors)."""
    for provider, tiers in DEFAULT_TIER_MODELS.items():
        for model in tiers.values():
            assert model not in RETIRED_DEEPSEEK_MODELS, f"{provider} still maps to retired {model}"


def test_deepseek_env_precedence(monkeypatch):
    # Provider-specific env var wins over the generic INVAR_LLM_TIER_* one.
    monkeypatch.setenv("INVAR_LLM_TIER_FAST", json.dumps({"deepseek": "generic-fast"}))
    monkeypatch.setenv("DEEPSEEK_MODEL_FAST", "deepseek-custom-fast")
    assert resolve_tier_model("deepseek", Tier.FAST) == "deepseek-custom-fast"
    # Explicit override beats every env var.
    assert resolve_tier_model("deepseek", Tier.FAST, override="explicit-model") == "explicit-model"
    # Generic env still applies when no provider-specific one is set.
    monkeypatch.delenv("DEEPSEEK_MODEL_FAST")
    assert resolve_tier_model("deepseek", Tier.FAST) == "generic-fast"


def test_deepseek_file_config_fallback(monkeypatch):
    monkeypatch.delenv("INVAR_LLM_TIER_FAST", raising=False)
    cfg = {"tier_models": {"deepseek": {"fast": "file-fast"}}}
    assert resolve_tier_model("deepseek", Tier.FAST, file_config=cfg) == "file-fast"
    # Flat key form also works.
    cfg_flat = {"tier_models": {"deepseek_fast": "file-fast-flat"}}
    assert resolve_tier_model("deepseek", Tier.FAST, file_config=cfg_flat) == "file-fast-flat"


# ---------------------------------------------------------------------------
# Unit: client adapter (mocked OpenAI client)
# ---------------------------------------------------------------------------

class _FakeCompletions:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
            usage=SimpleNamespace(prompt_tokens=3, completion_tokens=1),
        )


class _FakeOpenAIClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=_FakeCompletions())


def test_fast_tier_client_uses_deepseek_flash():
    fake = _FakeOpenAIClient()
    client = DeepSeekChatClient(tier=Tier.FAST, api_key="sk-test", client=fake)
    assert client.model == "deepseek-flash"
    response = client.complete("hello")
    assert response.content == "ok"
    call = fake.chat.completions.calls[0]
    assert call["model"] == "deepseek-flash"
    # Thinking mode rejects sampling params — they must never be sent.
    assert "temperature" not in call
    assert "top_p" not in call


def test_capture_deepseek_completion_only_in_opted_in_run(tmp_path, monkeypatch):
    directory = tmp_path / "capture"
    fake = _FakeOpenAIClient()
    client = DeepSeekChatClient(tier=Tier.FAST, api_key="test-private-credential", client=fake)
    with run_context_scope("first"):
        client.complete("disabled")
    monkeypatch.setenv("INVAR_LLM_RESPONSE_CAPTURE_DIR", str(directory))
    client.complete("unscoped")
    assert not directory.exists()

    with run_context_scope("second"), llm_call_context("sciir_pass2", attempt=2):
        client.complete("prompt test-private-credential", thinking=False)

    [capture] = directory.iterdir()
    assert capture.name == "second.jsonl"
    [record] = [json.loads(line) for line in capture.read_text(encoding="utf-8").splitlines()]
    assert record["phase"] == "sciir_pass2"
    assert record["attempt"] == 2
    assert record["request"]["messages"][-1] == {"role": "user", "content": "prompt sk-****"}
    assert record["request"]["extra_body"] == {"thinking": {"type": "disabled"}}
    assert record["response"] == "ok"


def test_capture_write_failure_does_not_discard_completion(tmp_path, monkeypatch):
    blocked = tmp_path / "not_a_directory"
    blocked.touch()
    monkeypatch.setenv("INVAR_LLM_RESPONSE_CAPTURE_DIR", str(blocked))
    client = DeepSeekChatClient(tier=Tier.FAST, api_key="sk-test", client=_FakeOpenAIClient())
    with run_context_scope("first"):
        assert client.complete("hello").content == "ok"


def test_reasoning_tier_client_uses_deepseek_v4_pro():
    fake = _FakeOpenAIClient()
    client = DeepSeekChatClient(tier=Tier.REASONING, api_key="sk-test", client=fake)
    assert client.model == "deepseek-v4-pro"
    client.generate([{"role": "user", "content": "hi"}])
    call = fake.chat.completions.calls[0]
    assert call["model"] == "deepseek-v4-pro"
    assert "temperature" not in call and "top_p" not in call


def test_module_level_complete_resolves_tier_model():
    fake = _FakeOpenAIClient()
    fast = complete("hi", tier=Tier.FAST, client=fake)
    assert fake.chat.completions.calls[-1]["model"] == "deepseek-flash"
    complete("hi", tier=Tier.REASONING, client=fake)
    assert fake.chat.completions.calls[-1]["model"] == "deepseek-v4-pro"
    assert fast.model == "deepseek-flash"


def test_explicit_model_override_wins():
    fake = _FakeOpenAIClient()
    client = DeepSeekChatClient(tier=Tier.FAST, api_key="sk-test", model="custom-model", client=fake)
    assert client.model == "custom-model"


def test_get_llm_client_routes_deepseek_to_adapter():
    fast = get_llm_client("deepseek", tier=Tier.FAST, api_key="sk-test")
    assert isinstance(fast, DeepSeekChatClient)
    assert fast.model == "deepseek-flash"
    pro = get_llm_client("deepseek", tier=Tier.REASONING, api_key="sk-test")
    assert isinstance(pro, DeepSeekChatClient)
    assert pro.model == "deepseek-v4-pro"
    # Other providers keep the generic HTTP chat client.
    gemini = get_llm_client("gemini", tier=Tier.FAST, api_key="k")
    assert not isinstance(gemini, DeepSeekChatClient)


# ---------------------------------------------------------------------------
# Integration: API key validation (mocked GET /models)
# ---------------------------------------------------------------------------

def _models_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_validate_api_key_success():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/models"
        assert request.headers["authorization"] == "Bearer sk-good"
        return httpx.Response(200, json={"data": [{"id": "deepseek-flash"}, {"id": "deepseek-v4-pro"}]})

    verdict = validate_api_key("sk-good", client=_models_client(handler))
    assert verdict["valid"] is True
    assert verdict["error"] is None
    assert "deepseek-flash" in verdict["models"]
    assert "deepseek-v4-pro" in verdict["models"]


def test_validate_api_key_invalid():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "Invalid API key"}})

    verdict = validate_api_key("sk-bad", client=_models_client(handler))
    assert verdict["valid"] is False
    assert "401" in verdict["error"]
    assert "Invalid API key" in verdict["error"]


def test_validate_api_key_network_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom")

    verdict = validate_api_key("sk-x", client=_models_client(handler))
    assert verdict["valid"] is False
    assert "boom" in verdict["error"]


# ---------------------------------------------------------------------------
# Integration: /api/config with DeepSeek
# ---------------------------------------------------------------------------

@pytest.fixture()
def client(tmp_path, monkeypatch):
    for var in ("GEMINI_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY",
                "OPENROUTER_API_KEY", "INVAR_API_KEY", "INVAR_LLM_PROVIDER"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("INVAR_CONFIG_PATH", str(tmp_path / "invar-config.json"))
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    monkeypatch.setattr(server, "_STATE", None)
    app = create_app(str(ws))
    return TestClient(app)


def _mock_validation(monkeypatch, valid: bool, error: str = "",
                     models=None, tier_models=None):
    """Mock the server-side validate_provider used by /api/config."""
    calls = []

    def fake_validate(provider, api_key, tier_overrides=None, **kwargs):
        calls.append({"provider": provider, "api_key": api_key})
        if valid:
            return {
                "valid": True, "error": None,
                "models": models if models is not None else ["deepseek-flash", "deepseek-v4-pro"],
                "tier_models": tier_models or {"fast": "deepseek-flash", "reasoning": "deepseek-v4-pro"},
                "warnings": [],
            }
        return {"valid": False, "error": error or "provider rejected the API key (HTTP 401)",
                "models": [], "tier_models": {}, "warnings": []}

    monkeypatch.setattr("invar_agent.server.validate_provider", fake_validate)
    return calls


def test_api_config_deepseek_invalid_key_rejected(client, monkeypatch):
    _mock_validation(monkeypatch, valid=False, error="DeepSeek rejected the API key (HTTP 401): Invalid API key")
    resp = client.post("/api/config", json={"provider": "deepseek", "api_key": "sk-bad"})
    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert "DeepSeek" in detail["error"]




def test_api_config_validates_all_providers(client, monkeypatch):
    calls = _mock_validation(
        monkeypatch, valid=True,
        models=["gemini-3.8-flash", "gemini-3.1-pro-preview"],
        tier_models={"fast": "gemini-3.8-flash", "reasoning": "gemini-3.1-pro-preview"},
    )
    resp = client.post("/api/config", json={"provider": "gemini", "api_key": "AIza-test"})
    assert resp.status_code == 200
    # Non-DeepSeek providers are validated too (no more unvalidated storage).
    assert calls and calls[0]["provider"] == "gemini"
    data = resp.json()
    assert data["key_validated"] is True
    assert data["tier_models"]["fast"] == "gemini-3.8-flash"


# ---------------------------------------------------------------------------
# Pillar 4 / §5.1: DeepSeek sampling forwarding + NL stage request body mocks
# ---------------------------------------------------------------------------

def test_deepseek_nl_stages_sampling_thinking_off_vs_on(monkeypatch):
    from invar_agent.llm.nl_routing import resolve_nl_stage_route
    from invar_agent.llm.structured import call_structured_llm

    stages = ("nl_stage1", "nl_stage2", "nl_stage2_reask", "nl_repair_1", "nl_repair_2")
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}

    # 1. Thinking disabled (default for all 5 stages): temperature=0.0, top_p=1.0, extra_body thinking disabled, no seed
    for stage in stages:
        route = resolve_nl_stage_route(stage, provider="deepseek")
        assert route.temperature == 0.0
        assert route.disable_thinking is True

        captured_calls = []

        class _StageCompletions:
            def create(self, **kwargs):
                captured_calls.append(kwargs)
                msg = "Derivation markdown" if stage == "nl_stage1" else '{"ok": true}'
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=msg), finish_reason="stop")],
                    usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                )

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_StageCompletions()))
        ds = DeepSeekChatClient(tier=route.tier, api_key="sk-test", client=fake_client)
        res = call_structured_llm(
            stage=stage,
            messages=[{"role": "system", "content": "json schema"}, {"role": "user", "content": "hi"}],
            schema=None if stage == "nl_stage1" else schema,
            provider="deepseek",
            api_key="sk-test",
            injected_client=ds,
        )
        assert res.ok
        assert len(captured_calls) == 1
        call = captured_calls[0]
        assert call["temperature"] == 0.0
        assert call["top_p"] == 1.0
        assert call["extra_body"] == {"thinking": {"type": "disabled"}}
        assert "seed" not in call

    # 2. Thinking enabled: no temperature, no top_p, no seed
    for stage in stages:
        captured_calls = []

        class _ThinkCompletions:
            def create(self, **kwargs):
                captured_calls.append(kwargs)
                msg = "Derivation markdown" if stage == "nl_stage1" else '{"ok": true}'
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=msg), finish_reason="stop")],
                    usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                )

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_ThinkCompletions()))
        ds = DeepSeekChatClient(tier=Tier.REASONING, api_key="sk-test", client=fake_client)
        res = call_structured_llm(
            stage=stage,
            messages=[{"role": "system", "content": "json schema"}, {"role": "user", "content": "hi"}],
            schema=None if stage == "nl_stage1" else schema,
            provider="deepseek",
            api_key="sk-test",
            routing_overrides={stage: {"disable_thinking": False}},
            injected_client=ds,
        )
        assert res.ok
        call = captured_calls[0]
        assert "temperature" not in call
        assert "top_p" not in call
        assert "seed" not in call
        assert "extra_body" not in call


def test_chat_client_conditional_capabilities_seed_and_strip_on_400():
    from invar_agent.llm.clients import ChatLLMClient, _STRIPPED_OPTIONAL_PARAMS

    _STRIPPED_OPTIONAL_PARAMS.clear()
    seen_payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append((request.url.host, body))
        if len(seen_payloads) == 2 and "temperature" in body:
            return httpx.Response(400, json={"error": {"message": "Unsupported parameter: temperature"}})
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        })

    transport = httpx.MockTransport(handler)
    # DeepSeek with thinking enabled -> omits temperature/top_p/seed
    ds_http = ChatLLMClient("deepseek", "deepseek-v4-pro", api_key="sk-ds", transport=transport)
    ds_http.generate([{"role": "user", "content": "hi"}], temperature=0.0, extra_payload={"seed": 42})
    assert "temperature" not in seen_payloads[0][1]
    assert "top_p" not in seen_payloads[0][1]
    assert "seed" not in seen_payloads[0][1]

    # DeepSeek with thinking disabled -> sends temperature & top_p, never seed; strips on 400 fallback
    ds_http.generate(
        [{"role": "user", "content": "hi"}],
        temperature=0.0,
        extra_payload={"extra_body": {"thinking": {"type": "disabled"}}, "seed": 42},
    )
    assert seen_payloads[1][1]["temperature"] == 0.0
    assert seen_payloads[1][1]["top_p"] == 1.0
    assert "seed" not in seen_payloads[1][1]
    assert "temperature" not in seen_payloads[2][1]
    assert "top_p" not in seen_payloads[2][1]

    # OpenAI accepts fixed seed
    oa_http = ChatLLMClient("openai", "gpt-5.4-mini", api_key="sk-oa", transport=transport)
    oa_http.generate([{"role": "user", "content": "hi"}], temperature=0.0, extra_payload={"seed": 7})
    assert seen_payloads[3][1]["seed"] == 7
    assert seen_payloads[3][1]["temperature"] == 0.0

