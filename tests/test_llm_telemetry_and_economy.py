"""Offline unit and regression tests for Phase 0 LLM telemetry, token economy,
context compaction, delta-only healing, prefix-cache determinism, and circuit breakers.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from invar_agent.config import Tier
from invar_agent.llm import (
    extract_usage_tokens,
    get_llm_telemetry_summary,
    llm_call_context,
    llm_telemetry_scope,
    record_llm_call,
    reset_llm_telemetry,
)
from invar_agent.llm.deepseek import DeepSeekChatClient
from invar_agent.research.plan import compact_literature_digest


def test_llm_telemetry_accounting_and_run_budget_summary():
    """Verify prompt, completion, reasoning, cache_hit token extraction and per-run summary."""
    reset_llm_telemetry()
    usage = SimpleNamespace(
        prompt_tokens=1200,
        completion_tokens=450,
        prompt_cache_hit_tokens=960,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=180),
    )
    extracted = extract_usage_tokens(usage)
    assert extracted == {
        "prompt_tokens": 1200,
        "completion_tokens": 450,
        "reasoning_tokens": 180,
        "cache_hit_tokens": 960,
    }

    with llm_telemetry_scope("test_run_01") as session:
        with llm_call_context("blueprint_planning", tier="fast", attempt=1):
            record_llm_call(
                model="deepseek-flash",
                prompt_tokens=2000,
                completion_tokens=600,
                reasoning_tokens=0,
                cache_hit_tokens=1500,
                latency_s=1.25,
            )
        with llm_call_context("reflex_heal_refine", tier="reasoning", attempt=2):
            record_llm_call(
                model="deepseek-v4-pro",
                prompt_tokens=1800,
                completion_tokens=900,
                reasoning_tokens=400,
                cache_hit_tokens=1600,
                latency_s=3.50,
            )
        summary = get_llm_telemetry_summary()

    assert summary["run_id"] == "test_run_01"
    assert summary["total_calls"] == 2
    assert summary["prompt_tokens"] == 3800
    assert summary["completion_tokens"] == 1500
    assert summary["reasoning_tokens"] == 400
    assert summary["cache_hit_tokens"] == 3100
    assert summary["total_tokens"] == 5300
    assert summary["total_latency_s"] == pytest.approx(4.75, rel=1e-3)
    assert summary["by_phase"]["blueprint_planning"]["cache_hit_tokens"] == 1500
    assert summary["by_tier"]["reasoning"]["reasoning_tokens"] == 400
    assert len(session.calls) == 2


def test_deepseek_client_records_cache_hit_and_reasoning_tokens():
    """DeepSeekChatClient must populate reasoning_tokens and cache_hit_tokens on LLMResponse."""

    class _FakeCompletions:
        def create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'), finish_reason="stop")],
                usage=SimpleNamespace(
                    prompt_tokens=1024,
                    completion_tokens=256,
                    prompt_cache_hit_tokens=896,
                    completion_tokens_details=SimpleNamespace(reasoning_tokens=64),
                ),
            )

    fake_sdk = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    with llm_telemetry_scope("deepseek_unit"):
        client = DeepSeekChatClient(tier=Tier.FAST, api_key="sk-test", client=fake_sdk)
        resp = client.complete("ping", thinking=False)
        summary = get_llm_telemetry_summary()

    assert resp.input_tokens == 1024
    assert resp.output_tokens == 256
    assert resp.cache_hit_tokens == 896
    assert resp.reasoning_tokens == 64
    assert summary["cache_hit_tokens"] == 896
    assert summary["reasoning_tokens"] == 64










def test_phase2_shbt_ghost_autonomous_activation_and_builder_lowering():
    """Lock autonomous 4-repo SHBT activation without 'SHBT' mention, plus spectral units & C++ double literals."""
    from invar_agent.builder.ingestion.equation_lowerer import clean_math, equation_parts, unit_dimension
    from invar_agent.research.shbt_federation import resolve_shbt_solvability

    prompt_no_shbt = (
        "Model synthetic gravitational source M_seed = alpha_seed * Delta_N within R_congestion = 2.954e15 m "
        "coupled to 3+1D CCZ4 (kappa_1 = 0.15) at 50.518 kHz with 94.20% SiC recovery, "
        "Ford-Roman QI open dual-ledger eta_A = 10/33, eta_D = 23/33, and TMSV 21.715 dB squeezing (10^-14)."
    )
    res = resolve_shbt_solvability(prompt_no_shbt, allow_remote_fetch=False)
    assert res.should_activate is True
    repos = {spec.repo for spec in res.matched_repos}
    assert "sys1own/shbt-ghost" in repos
    assert "sys1own/shbt-sglt" in repos
    assert "sys1own/shbt-exotic" in repos

    # Spectral density half-integer unit & dimensionless aliases (UPG-008: exact rationals in parse_unit, Builder rejects fractional)
    from fractions import Fraction
    from invar_agent.builder.ingestion.equation_lowerer import FormalGateError
    from invar_agent.ir.units import parse_unit
    assert unit_dimension("dimensionless").exponents == (0, 0, 0, 0, 0, 0, 0)
    assert unit_dimension("dB").exponents == (0, 0, 0, 0, 0, 0, 0)
    assert parse_unit("m/(1/s)^0.5").dim == (Fraction(0), Fraction(1), Fraction(1, 2), Fraction(0), Fraction(0), Fraction(0), Fraction(0))
    with pytest.raises(FormalGateError, match="HIN_FRACTIONAL_DIMENSION"):
        unit_dimension("m/(1/s)^0.5")

    # SymPy Piecewise & Greek subscript ASCII lowering
    lhs, rel, rhs = equation_parts(clean_math("dtheta_inf_norm/dt = Piecewise((0, theta_inf_norm < 0), (-0.15*theta_inf_norm, True))"))
    assert str(lhs) == "theta_inf_norm" and rel == "="
    lhs2, rel2, _ = equation_parts(clean_math(r"\|\Theta\|_\infty \le 10^{-8}"))
    assert str(lhs2) == "Theta_norm_inf" and rel2 == "<="
