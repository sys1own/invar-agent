"""Stage-to-tier routing, token budgets, and thinking policy for `invar_agent/nl/` (Section 6.4).

Layer 1 (`llm`): must not import `ir` or `nl`. Models come exclusively from
`invar_agent.config.resolve_tier_model`.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Mapping

from invar_agent.config import Tier


@dataclass(frozen=True)
class NLStageRoute:
    stage: str
    tier: Tier
    max_tokens: int
    temperature: float
    disable_thinking: bool


_DEFAULTS: dict[str, tuple[Tier, int, float, bool]] = {
    "nl_stage1": (Tier.REASONING, 8192, 0.0, True),
    "nl_stage2": (Tier.REASONING, 8192, 0.0, True),
    "nl_stage2_reask": (Tier.REASONING, 8192, 0.0, True),
    "nl_repair_1": (Tier.REASONING, 1536, 0.0, True),
    "nl_repair_2": (Tier.REASONING, 2048, 0.0, True),
}


def resolve_nl_stage_route(
    stage: str,
    *,
    provider: str = "",
    config_overrides: Mapping[str, Any] | None = None,
) -> NLStageRoute:
    """Resolve tier, max_tokens, temperature, and thinking toggle for an NL compiler stage."""
    base = _DEFAULTS.get(stage, (Tier.FAST, 4096, 0.0, True))
    tier, max_tokens, temperature, disable_thinking = base

    # Config overrides under `nl_routing.<stage>`
    has_think_override = False
    if config_overrides and isinstance(config_overrides.get(stage), Mapping):
        ov = config_overrides[stage]
        if "tier" in ov:
            tier = Tier(str(ov["tier"]).lower())
        if "max_tokens" in ov:
            max_tokens = int(ov["max_tokens"])
        if "temperature" in ov:
            temperature = float(ov["temperature"])
        if "disable_thinking" in ov:
            disable_thinking = bool(ov["disable_thinking"])
            has_think_override = True

    # Environment overrides: INVAR_NL_MAX_TOKENS_<STAGE> & INVAR_NL_STAGE1_THINKING
    env_tok = os.environ.get(f"INVAR_NL_MAX_TOKENS_{stage.upper()}")
    if env_tok and env_tok.strip().isdigit():
        max_tokens = max(256, min(16384, int(env_tok.strip())))

    if stage == "nl_stage1":
        env_think = os.environ.get("INVAR_NL_STAGE1_THINKING", "").strip().lower()
        if env_think in ("1", "true", "yes", "on"):
            disable_thinking = False
        elif env_think in ("0", "false", "no", "off"):
            disable_thinking = True
        elif not has_think_override and provider.lower() == "deepseek":
            disable_thinking = True

    return NLStageRoute(
        stage=stage,
        tier=tier,
        max_tokens=max_tokens,
        temperature=temperature,
        disable_thinking=disable_thinking,
    )
