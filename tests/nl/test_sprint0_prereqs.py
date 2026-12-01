"""Sprint 0 prerequisite regression tests (S0.2, S0.3, S0.6-S0.13)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from invar_agent import _native


def test_s02_deep_and_oversized_expr_survives_in_subprocess() -> None:
    code = r"""
import json
from invar_agent import _native

for fn in (
    lambda: _native.py_expr_parse("(" * 700 + "x" + ")" * 700, "formal"),
    lambda: _native.py_expr_parse("x + " * 10000 + "1", "formal"),
    lambda: _native.py_expr_canonicalize("{" * 400 + "}" * 400),
    lambda: _native.py_expr_render("{" * 400 + "}" * 400, "formal"),
    lambda: _native.py_check_algebraic_equivalence("(" * 300 + "+ x 1" + ")" * 300, "x"),
):
    try:
        fn()
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for deep/oversized input")
print("SURVIVED")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess crashed or failed: {proc.stderr}"
    assert "SURVIVED" in proc.stdout


def test_s03_advertised_functions_and_boolean_guards_parse() -> None:
    from invar_agent.ir.function_registry import FUNCTION_REGISTRY, prompt_function_vocabulary

    vocab = prompt_function_vocabulary()
    assert "implies" not in vocab

    for fn in vocab:
        spec = FUNCTION_REGISTRY[fn]
        if fn in ("if", "if_then_else"):
            expr = "if(x > 0 and x < 10, 1.0, 0.0)"
        elif spec.is_stochastic:
            expr = f"{fn}()"
        elif spec.min_arity == 1:
            expr = f"{fn}(x)"
        elif spec.min_arity == 2:
            expr = f"{fn}(x, y)"
        elif spec.min_arity == 3:
            expr = f"{fn}(x, y, z)"
        else:
            continue
        parsed = json.loads(_native.py_parse_sci_expr(expr))
        assert isinstance(parsed, dict), f"Failed to parse advertised function {fn}: {expr}"

    # Chained & compound boolean guard in if()
    guard_expr = "if(10 <= t and t < 30, 2.4, 0.5)"
    parsed_guard = json.loads(_native.py_parse_sci_expr(guard_expr))
    assert parsed_guard["kind"] == "if_then_else"


def test_s06_horizon_reconciled_in_model_time_unit() -> None:
    from invar_agent.research.claim_ledger import extract_claim_ledger, reconcile_si_horizon

    ledger = extract_claim_ledger("Simulate A(t) over 60 min.")
    assert ledger.duration_si_s == pytest.approx(3600.0)
    dt_min, steps_min = reconcile_si_horizon(ledger, 0.1, 200, time_unit_scale_s=60.0)
    assert dt_min * steps_min == pytest.approx(60.0, rel=1e-6)

    dt_s, steps_s = reconcile_si_horizon(ledger, 0.1, 200, time_unit_scale_s=1.0)
    assert dt_s * steps_s == pytest.approx(3600.0, rel=1e-6)


def test_s07_temporal_scope_catches_remains_for_all_t() -> None:
    from invar_agent.ir.provenance import bind_obligation_provenance, check_bound_temporal_scope

    prompt = "Claim: A(t) remains >= 4.0 mM for all t in [0, 60] s."
    ob = bind_obligation_provenance(
        prompt,
        {
            "id": "ob_1",
            "expression": "A >= 4.0",
            "provenance": {
                "origin": "USER_PROMPT",
                "quote": "A(t) remains >= 4.0 mM for all t in [0, 60] s",
                "thresholds": ["4.0"],
            },
        },
        question_kind="UNIVERSAL",
    )
    assert ob["obligation_class"] == "HYPOTHESIS_TARGET"
    diags = check_bound_temporal_scope(prompt, [ob], {})
    assert any(d["code"] == "CLAIM_TEMPORAL_SCOPE_UNBOUND" for d in diags)


def test_s08_state_family_rejects_attribute_traversal() -> None:
    from invar_agent.ir.state_family import BoundarySpec, StateFamily, expand_state_family

    fam = StateFamily(
        name="u",
        shape=[3],
        length_symbols=["L"],
        coordinate_symbols=["x"],
        initial_text="().__class__.__bases__[0]",
        rhs_text="lap(u)",
        boundaries=[
            BoundarySpec(axis=0, side="LOW", kind="DIRICHLET", value_text="0.0"),
            BoundarySpec(axis=0, side="HIGH", kind="DIRICHLET", value_text="0.0"),
        ],
    )
    with pytest.raises(ValueError, match="STATE_FAMILY_UNSAFE_EXPR"):
        expand_state_family(fam, length_values={"L": 1.0})


def test_s09_from_sci_ir_without_certificate_is_unverified() -> None:
    from invar_agent.builder.ingestion.schemas import CanonicalResearchIR
    from invar_agent.ir.schema import (
        AlgebraicClosureConfig,
        Archetype,
        FrozenSymbolTable,
        ModelBodyDraft,
        RawEquationDraft,
        ScientificDomain,
        SiDimension,
        SlotRole,
        SymbolDecl,
    )
    from invar_agent.ir.typechecker import scope_check_and_lower
    from invar_agent.ir.ihcg_bridge import seal_sciir_ihcg

    table = FrozenSymbolTable(
        ir_id="test_s09",
        domain=ScientificDomain.PHYSICS_THERMO,
        archetype=Archetype.ALGEBRAIC_CLOSURE,
        symbols=[
            SymbolDecl(name="x", role=SlotRole.CONSTANT, dimension=SiDimension(unit_label="1"), initial_or_default=2.0),
            SymbolDecl(name="y", role=SlotRole.DERIVED_OBSERVABLE, dimension=SiDimension(unit_label="1")),
        ],
    )
    body = ModelBodyDraft(
        config=AlgebraicClosureConfig(),
        observables=[RawEquationDraft(target="y", expr_text="x * 3.0")],
    )
    outcome = scope_check_and_lower(table, body, user_prompt="Compute y = 3*x", check_dimensions=True)
    assert outcome.ok and outcome.sci_ir is not None
    sealed = seal_sciir_ihcg(outcome.sci_ir)
    bld_ir = CanonicalResearchIR.from_sci_ir(sealed)
    assert bld_ir.research_import_role == "LEGACY_UNVERIFIED"
    assert bld_ir.epistemic_verdict is None
    assert bld_ir.user_approved is False


def test_s10_his_rejects_unsafe_integers() -> None:
    assert _native.py_jcs_canonicalize(json.dumps({"n": 9007199254740991})) == '{"n":9007199254740991}'
    with pytest.raises(ValueError, match="safe range"):
        _native.py_jcs_canonicalize(json.dumps({"n": 9007199254740992}))
    with pytest.raises(ValueError, match="safe range"):
        _native.py_jcs_canonicalize(json.dumps({"n": -9007199254740992}))


def test_s11_deepseek_retry_records_telemetry_per_wire_request() -> None:
    from invar_agent.config import Tier
    from invar_agent.llm.deepseek import DeepSeekChatClient
    from invar_agent.llm.telemetry import llm_telemetry_scope

    calls = [
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"a": 1', reasoning_content=""), finish_reason="length")],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, prompt_cache_hit_tokens=0),
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"a": 1}', reasoning_content=""), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=8, prompt_cache_hit_tokens=0),
        ),
    ]
    wire_count = 0

    class FakeCompletions:
        def create(self, **kwargs):
            nonlocal wire_count
            resp = calls[wire_count]
            wire_count += 1
            return resp

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    client = DeepSeekChatClient(api_key="test", model="deepseek-chat", tier=Tier.FAST, client=fake_client)

    with llm_telemetry_scope("s11_test") as sess:
        out = client.generate([{"role": "user", "content": "json"}], max_tokens=256)
        assert out == '{"a": 1}'
        assert wire_count == 2
        assert sess.summary()["total_calls"] == 2


def test_s12_cpp20_and_rust_pi_emission() -> None:
    from invar_agent.builder.emitters.hybrid_compute import sources
    from invar_agent.builder.ingestion.schemas import (
        CanonicalResearchIR,
        EquationRole,
        ExtractedConstant,
        ExtractedEquation,
        SIDimensionVectorModel,
        SourceSpan,
        StateVariableSpec,
        VerificationStatus,
    )

    prov = SourceSpan(file="inline.md", location="eq_1", quote="y = pi * x")
    ir = CanonicalResearchIR(
        ir_id="pi_test",
        source_mode="upload",
        title="Pi Test",
        summary="Test pi emission",
        state_variables=[
            StateVariableSpec(
                symbol="x",
                slot_index=0,
                initial_value=1.0,
                dimension=SIDimensionVectorModel(),
                provenance=prov,
            )
        ],
        equations=[
            ExtractedEquation(
                equation_id="eq_1",
                raw_latex="dx/dt = pi * x",
                canonical_latex="dx/dt = pi * x",
                sympy_expr="pi * x",
                lhs_symbol="x",
                role=EquationRole.EVOLUTION_LAW,
                hin_homogeneous=True,
                z3_satisfiable=True,
                verification_status=VerificationStatus.VERIFIED,
                provenance=prov,
            )
        ],
        constants=[],
        user_approved=True,
    )
    from invar_agent.builder.ingestion.pipeline import seal_ir
    from invar_agent.builder.planner import BuilderPlanner
    from invar_agent.builder.uast_models import BuilderArchitectureSpec, BuilderProfile

    ir = seal_ir(ir)
    uast = BuilderPlanner().compile(
        ir,
        BuilderArchitectureSpec(
            project_name="pi_test",
            profiles=[BuilderProfile.HYBRID_COMPUTE_LIBRARY],
        ),
    )
    ctx = SimpleNamespace(ir=ir, uast=uast, overlay=Path("."))
    files = sources(ctx)
    cpp_src = next(v for k, v in files.items() if k.endswith(".cpp"))
    rs_src = next(v for k, v in files.items() if k.endswith(".rs"))
    assert "#include <numbers>" in cpp_src
    assert "std::numbers::pi" in cpp_src
    assert "M_PI" not in cpp_src
    assert "std::f64::consts::PI" in rs_src
