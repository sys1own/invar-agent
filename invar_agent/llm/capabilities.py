"""Target: invar_agent/llm/capabilities.py (llm layer: must not import invar_agent.nl)."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

DecodingTier = Literal["A_STRICT_SCHEMA", "B_STRICT_TOOL", "C_JSON_OBJECT", "D_LENIENT_SAP"]


class ProviderCapabilities(BaseModel):
    """Local routing record. Never sent to a model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: str
    model: str
    decoding_tier: DecodingTier
    transport: Literal["openai_sdk", "openai_compatible_http"]
    base_url: str = ""  # required for providers without a built-in URL
    downgrade_ladder: tuple[DecodingTier, ...] = ("C_JSON_OBJECT", "D_LENIENT_SAP")
    supports_thinking: bool = False
    thinking_disable_payload: dict[str, Any] = Field(default_factory=dict)
    requires_json_word_in_prompt: bool = False
    extra_request_payload: dict[str, Any] = Field(default_factory=dict)
    cache_mode: Literal["explicit_breakpoint", "implicit_auto", "prefix_disk", "none"] = "implicit_auto"
    max_output_tokens_safe: int = 4096
    supports_seed: bool = False
    default_seed: int = 0
    source: Literal["builtin", "config", "probe", "downgrade"] = "builtin"


_BUILTIN: dict[str, dict[str, Any]] = {
    "deepseek": dict(decoding_tier="C_JSON_OBJECT", transport="openai_sdk", downgrade_ladder=("D_LENIENT_SAP",),
                     supports_thinking=True, requires_json_word_in_prompt=True, cache_mode="prefix_disk",
                     thinking_disable_payload={"extra_body": {"thinking": {"type": "disabled"}}},
                     max_output_tokens_safe=16384, supports_seed=False),
    "openai": dict(decoding_tier="A_STRICT_SCHEMA", transport="openai_compatible_http", supports_seed=True),
    "gemini": dict(decoding_tier="A_STRICT_SCHEMA", transport="openai_compatible_http", supports_seed=False),
    "openrouter": dict(decoding_tier="A_STRICT_SCHEMA", transport="openai_compatible_http",
                       extra_request_payload={"provider": {"require_parameters": True}}, supports_seed=False),
}
_UNKNOWN = dict(decoding_tier="C_JSON_OBJECT", transport="openai_compatible_http",
                downgrade_ladder=("D_LENIENT_SAP",), requires_json_word_in_prompt=True)


def resolve_capabilities(provider: str, model: str, overrides: dict[str, Any] | None = None) -> ProviderCapabilities:
    """Precedence: config override for "provider/model", then "provider", then the builtin row.

    `overrides` is the `provider_capabilities` mapping of the JSON config file. No model name is
    hardcoded here: models come only from `invar_agent.config.resolve_tier_model`.
    """
    row = dict(_BUILTIN.get(provider, _UNKNOWN))
    source = "builtin"
    for key in (provider, f"{provider}/{model}"):
        patch = (overrides or {}).get(key)
        if patch:
            row.update(patch)
            source = "config"
    return ProviderCapabilities(provider=provider, model=model, source=source, **row)
