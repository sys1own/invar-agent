"""Four-tier structured decoding, downgrade ladder, SAP recovery, and Block A stability tests (Section 9.2)."""
from __future__ import annotations

import json

import httpx
import pytest

from invar_agent.ir.json_recovery import recover_json_sap
from invar_agent.llm.capabilities import resolve_capabilities
from invar_agent.llm.structured import call_structured_llm, reset_downgrade_cache
from invar_agent.llm.telemetry import llm_telemetry_scope
from invar_agent.nl.contracts import IntentBlueprint, to_portable_wire_schema
from invar_agent.nl.frontend import load_prompt_text, sap_recover_for_structured


def _ok_body(content: str, *, finish_reason: str = "stop", refusal: str | None = None, tool_calls=None) -> dict:
    msg: dict = {"role": "assistant", "content": content}
    if refusal is not None:
        msg["refusal"] = refusal
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-test",
        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 8},
    }


def test_tier_a_strict_schema_and_openrouter_require_parameters() -> None:
    reset_downgrade_cache()
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json=_ok_body('{"ok": true}'))

    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}
    res = call_structured_llm(
        stage="nl_stage2",
        messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
        schema=schema,
        provider="openrouter",
        api_key="test-key",
        transport=httpx.MockTransport(handler),
    )
    assert res.ok and res.parsed == {"ok": True}
    assert res.tier_used == "A_STRICT_SCHEMA"
    assert seen_payloads[0]["response_format"]["type"] == "json_schema"
    assert seen_payloads[0]["response_format"]["json_schema"]["strict"] is True
    assert seen_payloads[0]["provider"] == {"require_parameters": True}


def test_tier_b_strict_tool_extraction() -> None:
    reset_downgrade_cache()
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json=_ok_body(
                "",
                tool_calls=[{"id": "tc1", "type": "function", "function": {"name": "emit_invar_intent_v1", "arguments": '{"ok": true}'}}],
            ),
        )

    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}
    res = call_structured_llm(
        stage="nl_stage2",
        messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
        schema=schema,
        provider="openai",
        api_key="test-key",
        capability_overrides={"openai": {"decoding_tier": "B_STRICT_TOOL"}},
        transport=httpx.MockTransport(handler),
    )
    assert res.ok and res.parsed == {"ok": True}
    assert res.tier_used == "B_STRICT_TOOL"
    assert seen_payloads[0]["tools"][0]["function"]["strict"] is True
    assert "tool_choice" not in seen_payloads[0]


def test_http_400_downgrade_ladder_is_remembered() -> None:
    reset_downgrade_cache()
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        if body.get("response_format", {}).get("type") == "json_schema":
            return httpx.Response(400, json={"error": {"message": "json_schema response_format is not supported"}})
        return httpx.Response(200, json=_ok_body('{"ok": true}'))

    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}
    r1 = call_structured_llm(
        stage="nl_stage2",
        messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
        schema=schema,
        provider="openai",
        api_key="test-key",
        transport=httpx.MockTransport(handler),
    )
    assert r1.ok and r1.tier_used == "C_JSON_OBJECT" and r1.capabilities_source == "downgrade"
    assert calls == 2

    # Second call starts directly at C_JSON_OBJECT without hitting 400 again
    r2 = call_structured_llm(
        stage="nl_stage2",
        messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
        schema=schema,
        provider="openai",
        api_key="test-key",
        transport=httpx.MockTransport(handler),
    )
    assert r2.ok and r2.tier_used == "C_JSON_OBJECT" and r2.capabilities_source == "downgrade"
    assert calls == 3


def test_truncation_retry_refusal_empty_and_telemetry_parity() -> None:
    reset_downgrade_cache()
    responses = [
        httpx.Response(200, json=_ok_body('{"ok": ', finish_reason="length")),
        httpx.Response(200, json=_ok_body('{"ok": true}', finish_reason="stop")),
    ]
    idx = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal idx
        r = responses[idx]
        idx += 1
        return r

    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}
    with llm_telemetry_scope("structured_tel") as sess:
        res = call_structured_llm(
            stage="nl_stage2",
            messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
            schema=schema,
            provider="openai",
            api_key="test-key",
            transport=httpx.MockTransport(handler),
        )
        assert res.ok and res.wire_attempts == 2
        assert sess.summary()["total_calls"] == 2

    # Refusal -> refused=True
    res_ref = call_structured_llm(
        stage="nl_stage2",
        messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
        schema=schema,
        provider="openai",
        api_key="test-key",
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=_ok_body("", refusal="policy_refusal"))),
    )
    assert not res_ref.ok and res_ref.refused and "policy_refusal" in res_ref.refusal_reason


def test_unknown_provider_fails_closed_nl_f11() -> None:
    reset_downgrade_cache()
    with pytest.raises(ValueError, match="Unknown LLM provider"):
        call_structured_llm(
            stage="nl_stage2",
            messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
            schema={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            provider="mystery_vendor_xyz",
            api_key="secret",
        )


def test_tier_d_sap_recovery_and_block_a_byte_stability() -> None:
    raw = 'Here is the blueprint:\n<BLUEPRINT_JSON>\n```json\n{"a": "4.0", "b": 4.0, "grid_points": 16, "items": "single", "path": "c:\\xtest",}\n```\n</BLUEPRINT_JSON>'
    schema = {
        "type": "object",
        "properties": {
            "a": {"type": "string"},
            "b": {"type": "string"},
            "grid_points": {"type": "integer"},
            "items": {"type": "array", "items": {"type": "string"}},
            "path": {"type": "string"},
        },
        "required": ["a", "b", "grid_points", "items", "path"],
        "additionalProperties": False,
    }
    rec = recover_json_sap(raw, schema=schema)
    assert rec.data["a"] == "4.0"
    assert rec.data["b"] == "4.0"
    assert rec.data["grid_points"] == 16 and isinstance(rec.data["grid_points"], int)
    assert rec.data["items"] == ["single"]
    assert "extract_tagged_block" in rec.recovery_steps
    assert "strip_trailing_commas" in rec.recovery_steps
    assert "escape_invalid_backslashes" in rec.recovery_steps
    assert "wrap_scalar_to_list" in rec.recovery_steps

    # Block A prompt files are byte-identical across loads and contain zero SHBT text
    for fn in ("stage1_research.txt", "stage1_builder.txt", "stage2_project.txt", "micro_repair.txt", "builder_leaf.txt"):
        t1 = load_prompt_text(fn)
        t2 = load_prompt_text(fn)
        assert t1 == t2
        assert t1.isascii()
        assert "shbt" not in t1.lower()

    # Capabilities resolution precedence
    c = resolve_capabilities("deepseek", "deepseek-chat")
    assert c.decoding_tier == "C_JSON_OBJECT" and c.supports_thinking is True
    data2, _ = sap_recover_for_structured('{"x": 1}', None)
    assert data2 == {"x": 1}
