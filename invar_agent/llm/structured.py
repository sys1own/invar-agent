"""Four-tier structured decoding adapter & downgrade ladder (Section 6.1).

Layer 1 (`llm`): must NOT import `invar_agent.ir` or `invar_agent.nl`.
Tier-D SAP recovery is injected by the caller (`recover_json_fn`).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Callable, Mapping

import httpx

from invar_agent.config import Tier, resolve_tier_model
from invar_agent.llm.capabilities import DecodingTier, ProviderCapabilities, resolve_capabilities
from invar_agent.llm.clients import ChatLLMClient, LLMResponse, get_llm_client
from invar_agent.llm.errors import LLMProviderError
from invar_agent.llm.nl_routing import NLStageRoute, resolve_nl_stage_route
from invar_agent.llm.telemetry import llm_call_context

# Process-wide remembered downgrades: (provider, model) -> DecodingTier
_DOWNGRADED_TIERS: dict[tuple[str, str], DecodingTier] = {}


@dataclass(frozen=True)
class StructuredResult:
    ok: bool
    raw_text: str = ""
    parsed: dict[str, Any] | None = None
    tier_used: str = ""
    capabilities_source: str = "builtin"
    recovery_steps: tuple[str, ...] = ()
    finish_reason: str | None = None
    refused: bool = False
    refusal_reason: str = ""
    error: str = ""
    wire_attempts: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


def reset_downgrade_cache() -> None:
    """Clear remembered per-process tier downgrades (used in tests)."""
    _DOWNGRADED_TIERS.clear()


def _is_schema_or_param_400(exc: LLMProviderError) -> bool:
    if exc.status_code != 400:
        return False
    msg = (exc.upstream_message or "").lower()
    return any(
        tok in msg
        for tok in (
            "response_format",
            "json_schema",
            "strict",
            "schema",
            "tools",
            "tool_choice",
            "unsupported",
            "unknown parameter",
            "invalid_request",
            "not supported",
        )
    )


def _prepare_tier_request(
    tier: DecodingTier,
    messages: list[dict[str, str]],
    schema: dict[str, Any],
    schema_name: str,
    caps: ProviderCapabilities,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Build messages + extra_payload for one decoding tier."""
    msgs = [dict(m) for m in messages]
    extra: dict[str, Any] = dict(caps.extra_request_payload)
    compact_schema = json.dumps(schema, sort_keys=True, separators=(",", ":"), ensure_ascii=True)

    if tier == "A_STRICT_SCHEMA":
        extra["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": True,
                "schema": schema,
            },
        }
    elif tier == "B_STRICT_TOOL":
        extra["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": f"emit_{schema_name}",
                    "description": f"Emit a valid {schema_name} JSON object.",
                    "strict": True,
                    "parameters": schema,
                },
            }
        ]
    elif tier == "C_JSON_OBJECT":
        extra["response_format"] = {"type": "json_object"}
        # Append sorted compact schema to system message (Block A) for Tier C
        if msgs and msgs[0].get("role") == "system":
            if "\nSCHEMA\n" not in msgs[0]["content"]:
                msgs[0]["content"] = msgs[0]["content"] + "\nSCHEMA\n" + compact_schema
            if caps.requires_json_word_in_prompt and "json" not in msgs[0]["content"].lower():
                msgs[0]["content"] += "\nReturn valid json."
    else:  # D_LENIENT_SAP
        if msgs and msgs[0].get("role") == "system":
            if "\nSCHEMA\n" not in msgs[0]["content"]:
                msgs[0]["content"] = msgs[0]["content"] + "\nSCHEMA\n" + compact_schema
            msgs[0]["content"] += "\nWrap the JSON object in <BLUEPRINT_JSON>...</BLUEPRINT_JSON>."

    return msgs, extra


def _make_client(
    provider: str,
    model: str,
    api_key: str,
    tier: Tier,
    caps: ProviderCapabilities,
    transport: httpx.BaseTransport | None = None,
    injected_client: Any = None,
) -> Any:
    if injected_client is not None:
        return injected_client
    if caps.transport == "openai_sdk" or provider == "deepseek":
        return get_llm_client(provider=provider, tier=tier, api_key=api_key, model=model)
    base_url = caps.base_url or None
    return ChatLLMClient(
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        tier=tier,
        transport=transport,
    )


def call_structured_llm(
    *,
    stage: str,
    messages: list[dict[str, str]],
    schema: dict[str, Any] | None,
    schema_name: str = "invar_intent_v1",
    provider: str,
    api_key: str,
    tier_overrides: Mapping[str, str] | None = None,
    capability_overrides: Mapping[str, Any] | None = None,
    routing_overrides: Mapping[str, Any] | None = None,
    recover_json_fn: Callable[[str, dict[str, Any] | None], tuple[dict[str, Any], tuple[str, ...]]] | None = None,
    transport: httpx.BaseTransport | None = None,
    injected_client: Any = None,
) -> StructuredResult:
    """Execute one NL compiler LLM stage with 4-tier structured decoding, downgrade ladder,
    truncation/empty-reply retry, refusal handling, and per-request telemetry.
    """
    route: NLStageRoute = resolve_nl_stage_route(stage, provider=provider, config_overrides=routing_overrides)
    model = resolve_tier_model(provider, route.tier, override=(tier_overrides or {}).get(route.tier.value))
    if not model:
        raise ValueError(
            f"Unknown LLM provider {provider!r} with no configured model or base_url "
            "(fail-closed: configure model and base_url explicitly in ProviderCapabilities)"
        )
    caps = resolve_capabilities(provider, model, overrides=dict(capability_overrides or {}))

    # Unknown provider without explicit base_url fails closed (NL-F11)
    client = _make_client(
        provider, model, api_key, route.tier, caps,
        transport=transport, injected_client=injected_client,
    )

    # Free-form Stage 1 (schema is None)
    if schema is None:
        extra_s1: dict[str, Any] = dict(caps.extra_request_payload)
        if route.disable_thinking and caps.supports_thinking and caps.thinking_disable_payload:
            extra_s1.update(caps.thinking_disable_payload)
        if caps.supports_seed and provider != "deepseek":
            extra_s1.setdefault("seed", caps.default_seed)
        wire_attempts = 0
        total_in = 0
        total_out = 0
        budget = route.max_tokens
        for attempt in (1, 2):
            wire_attempts += 1
            with llm_call_context(phase=stage, tier=route.tier.value, attempt=attempt):
                if provider == "deepseek" and hasattr(client, "generate"):
                    text = client.generate(
                        messages,
                        temperature=route.temperature,
                        max_tokens=budget,
                        thinking=not route.disable_thinking,
                        extra_payload=extra_s1 or None,
                    )
                else:
                    text = client.generate(
                        messages,
                        temperature=route.temperature,
                        max_tokens=budget,
                        extra_payload=extra_s1 or None,
                    )
            resp: LLMResponse | None = getattr(client, "_last_response", None)
            if resp is not None:
                total_in += resp.input_tokens
                total_out += resp.output_tokens
                if resp.refusal or resp.finish_reason == "content_filter":
                    return StructuredResult(
                        ok=False,
                        raw_text=text,
                        tier_used="FREE_MARKDOWN",
                        capabilities_source=caps.source,
                        finish_reason=resp.finish_reason,
                        refused=True,
                        refusal_reason=resp.refusal or "content_filter",
                        wire_attempts=wire_attempts,
                        input_tokens=total_in,
                        output_tokens=total_out,
                    )
            if text.strip() and (resp is None or resp.finish_reason != "length"):
                return StructuredResult(
                    ok=True,
                    raw_text=text,
                    tier_used="FREE_MARKDOWN",
                    capabilities_source=caps.source,
                    finish_reason=resp.finish_reason if resp else None,
                    wire_attempts=wire_attempts,
                    input_tokens=total_in,
                    output_tokens=total_out,
                )
            # Empty or truncated Stage 1: one retry on FAST with doubled budget (<= 16384)
            budget = min(budget * 2, 16384)
            if injected_client is None:
                fast_model = resolve_tier_model(provider, Tier.FAST, override=(tier_overrides or {}).get(Tier.FAST.value))
                client = _make_client(
                    provider, fast_model, api_key, Tier.FAST, caps,
                    transport=transport,
                )
        return StructuredResult(
            ok=bool(text.strip()),
            raw_text=text,
            tier_used="FREE_MARKDOWN",
            capabilities_source=caps.source,
            finish_reason=resp.finish_reason if resp else None,
            error="" if text.strip() else "Stage 1 returned empty response after retry",
            wire_attempts=wire_attempts,
            input_tokens=total_in,
            output_tokens=total_out,
        )

    # Structured Stage 2 / Repair: build decoding tier sequence with remembered downgrade
    start_tier = _DOWNGRADED_TIERS.get((provider, model), caps.decoding_tier)
    cap_source = "downgrade" if (provider, model) in _DOWNGRADED_TIERS else caps.source
    tier_seq: list[DecodingTier] = [start_tier]
    for nxt in caps.downgrade_ladder:
        if nxt not in tier_seq:
            tier_seq.append(nxt)
    if "D_LENIENT_SAP" not in tier_seq:
        tier_seq.append("D_LENIENT_SAP")

    wire_attempts = 0
    total_in = 0
    total_out = 0
    last_error = ""

    for idx_t, active_tier in enumerate(tier_seq):
        if idx_t > 0:
            _DOWNGRADED_TIERS[(provider, model)] = active_tier
            cap_source = "downgrade"

        tier_msgs, tier_extra = _prepare_tier_request(active_tier, messages, schema, schema_name, caps)
        if route.disable_thinking and caps.supports_thinking and caps.thinking_disable_payload:
            tier_extra.update(caps.thinking_disable_payload)
        if caps.supports_seed and provider != "deepseek":
            tier_extra.setdefault("seed", caps.default_seed)

        budget = route.max_tokens
        downgrade_now = False
        for attempt in (1, 2):
            wire_attempts += 1
            try:
                with llm_call_context(phase=stage, tier=route.tier.value, attempt=attempt):
                    if provider == "deepseek" and hasattr(client, "generate"):
                        text = client.generate(
                            tier_msgs,
                            temperature=route.temperature,
                            max_tokens=budget,
                            thinking=not route.disable_thinking,
                            json_object=(active_tier == "C_JSON_OBJECT"),
                            extra_payload=tier_extra or None,
                        )
                    else:
                        text = client.generate(
                            tier_msgs,
                            temperature=route.temperature,
                            max_tokens=budget,
                            extra_payload=tier_extra or None,
                        )
            except LLMProviderError as exc:
                last_error = str(exc)
                if _is_schema_or_param_400(exc) and idx_t + 1 < len(tier_seq):
                    downgrade_now = True
                    break
                return StructuredResult(
                    ok=False,
                    tier_used=active_tier,
                    capabilities_source=cap_source,
                    error=last_error,
                    wire_attempts=wire_attempts,
                    input_tokens=total_in,
                    output_tokens=total_out,
                )

            resp = getattr(client, "_last_response", None)
            if resp is not None:
                total_in += resp.input_tokens
                total_out += resp.output_tokens
                if resp.refusal or resp.finish_reason == "content_filter":
                    return StructuredResult(
                        ok=False,
                        raw_text=text,
                        tier_used=active_tier,
                        capabilities_source=cap_source,
                        finish_reason=resp.finish_reason,
                        refused=True,
                        refusal_reason=resp.refusal or "content_filter",
                        wire_attempts=wire_attempts,
                        input_tokens=total_in,
                        output_tokens=total_out,
                    )

            # Extract JSON payload according to tier
            raw_payload = text
            if active_tier == "B_STRICT_TOOL" and resp is not None and resp.tool_calls:
                raw_payload = (resp.tool_calls[0].get("function") or {}).get("arguments") or ""

            # Check finish_reason == "length" BEFORE parsing -> one retry with doubled budget (<= 16384)
            if resp is not None and resp.finish_reason == "length" and attempt == 1 and budget < 16384:
                budget = min(budget * 2, 16384)
                continue

            # Empty / whitespace-only -> one retry
            if not (raw_payload or "").strip():
                if attempt == 1:
                    continue
                last_error = "Empty or whitespace-only response from provider"
                break

            # Try strict JSON parse first, then SAP recovery if available
            try:
                obj = json.loads(raw_payload)
                if isinstance(obj, dict):
                    return StructuredResult(
                        ok=True,
                        raw_text=raw_payload,
                        parsed=obj,
                        tier_used=active_tier,
                        capabilities_source=cap_source,
                        finish_reason=resp.finish_reason if resp else None,
                        wire_attempts=wire_attempts,
                        input_tokens=total_in,
                        output_tokens=total_out,
                    )
            except json.JSONDecodeError as exc:
                last_error = str(exc)
                if recover_json_fn is not None:
                    try:
                        obj, steps = recover_json_fn(raw_payload, schema)
                        return StructuredResult(
                            ok=True,
                            raw_text=raw_payload,
                            parsed=obj,
                            tier_used=active_tier,
                            capabilities_source=cap_source,
                            recovery_steps=tuple(steps),
                            finish_reason=resp.finish_reason if resp else None,
                            wire_attempts=wire_attempts,
                            input_tokens=total_in,
                            output_tokens=total_out,
                        )
                    except Exception as rec_exc:
                        last_error = str(rec_exc)
                break

        if not downgrade_now:
            break

    return StructuredResult(
        ok=False,
        tier_used=tier_seq[-1],
        capabilities_source=cap_source,
        error=last_error or "Failed to obtain valid structured JSON",
        wire_attempts=wire_attempts,
        input_tokens=total_in,
        output_tokens=total_out,
    )
