"""v2 Vault Reference admission, fail-closed D2 pre-v2 rejection, and commitment integrity tests (S2.4)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from invar_agent.builder.ingestion.archive_guard import IngestionError
from invar_agent.builder.ingestion.vault_adapter import load_vault_bundle
from invar_agent.nl import compile_blueprint
from invar_agent.research import meaningfulness as _m
from invar_agent.research.vault import ResearchVaultManager
from invar_agent.schemas.research import InvariantConstraint, ResearchBlueprint, VerificationContract
from tests.fixtures.nl.golden_blueprints import TRACE1, TRACE1_PROMPT, TRACE2, TRACE2_PROMPT, doc, eq, sym


def _patch_cert(monkeypatch, run_id: str, verdict: _m.EpistemicVerdict = _m.EpistemicVerdict.VERIFIED_DISCOVERY):
    def _fake_validate(raw, module_code=None, bp=None):
        payload = {"run_id": run_id, "epistemic_verdict": verdict.value}
        return SimpleNamespace(
            run_id=run_id,
            epistemic_verdict=verdict,
            certified_valid_domain=None,
            model_dump=lambda mode="json": dict(payload),
            model_dump_json=lambda indent=2: json.dumps(payload, indent=indent),
        )

    monkeypatch.setattr("invar_agent.research.epistemic.validate_certificate_artifacts", _fake_validate)
    monkeypatch.setattr("invar_agent.research.epistemic.parse_run_certificate", _fake_validate)


def _dummy_bp(run_id: str) -> ResearchBlueprint:
    return ResearchBlueprint(
        blueprint_id=run_id,
        title="v2 Vault Reference",
        falsifiable_hypothesis="H",
        search_queries=[],
        contracts=[
            VerificationContract(
                contract_id="c1",
                target_backend="cpp",
                initial_state=[1.0],
                dt=0.01,
                steps=10,
                invariants=[InvariantConstraint(variable_name="x", assertion="state[0] >= 0")],
            )
        ],
        code_template="def simulation_step(buf, dt):\n    buf.data[0] = buf.data[0]\n",
        unified_module_code="def simulation_step(buf, dt):\n    buf.data[0] = buf.data[0]\n",
        variable_map={"x": 0},
    )


@pytest.mark.parametrize("name,wire,prompt", [("TRACE1", TRACE1, TRACE1_PROMPT), ("TRACE2", TRACE2, TRACE2_PROMPT)])
def test_v2_vault_admits_via_from_sci_ir(tmp_path: Path, monkeypatch, name: str, wire: dict, prompt: str) -> None:
    run_id = f"v2_{name.lower()}"
    _patch_cert(monkeypatch, run_id, _m.EpistemicVerdict.VERIFIED_DISCOVERY)
    cres = compile_blueprint(wire, mode="research", user_prompt=prompt)
    assert cres.ok and cres.sealed_sciir is not None, cres.diagnostics
    sealed = cres.sealed_sciir

    ResearchVaultManager(tmp_path).register_run(
        run_id=run_id,
        title=f"v2 {name}",
        blueprint=_dummy_bp(run_id),
        report_md="Verified v2 run.",
        status="VERIFIED_DISCOVERY",
        sci_ir=sealed.ir.model_dump(mode="json"),
        intent_blueprint_jcs=cres.blueprint_jcs,
        nl_compile_report={"ok": True, "repair_rounds": 0},
        source="llm_nl_v2",
        sciir_commitment_blake3=sealed.sciir_commitment_blake3,
    )
    ir = load_vault_bundle(tmp_path, run_id)
    assert ir.ir_id == f"vault:{run_id}"
    assert ir.source_mode == "vault"
    assert ir.research_import_role == "POSITIVE_EVIDENCE"
    assert ir.epistemic_verdict == "VERIFIED_DISCOVERY"
    assert ir.sciir_commitment_blake3 == sealed.sciir_commitment_blake3


def test_pre_v2_vault_fails_closed_d2(tmp_path: Path, monkeypatch) -> None:
    """Decision D2: pre-v2 Vault entries without source=llm_nl_v2 + sci_ir.json fail closed."""
    run_id = "legacy_pre_v2"
    _patch_cert(monkeypatch, run_id, _m.EpistemicVerdict.VERIFIED_DISCOVERY)
    ResearchVaultManager(tmp_path).register_run(
        run_id=run_id,
        title="Legacy pre-v2 run",
        blueprint=_dummy_bp(run_id),
        report_md="Legacy run.",
        status="VERIFIED_DISCOVERY",
    )
    with pytest.raises(IngestionError) as exc_info:
        load_vault_bundle(tmp_path, run_id)
    assert exc_info.value.code == "VAULT_PRE_V2_UNSUPPORTED"


def test_v2_vault_commitment_mismatch_fails_closed(tmp_path: Path, monkeypatch) -> None:
    """Tampering with sci_ir.json or manifest commitment fails closed."""
    run_id = "v2_tampered_commit"
    _patch_cert(monkeypatch, run_id, _m.EpistemicVerdict.VERIFIED_DISCOVERY)
    cres = compile_blueprint(TRACE2, mode="research", user_prompt=TRACE2_PROMPT)
    assert cres.ok and cres.sealed_sciir is not None
    sealed = cres.sealed_sciir
    ResearchVaultManager(tmp_path).register_run(
        run_id=run_id,
        title="Tamper test",
        blueprint=_dummy_bp(run_id),
        report_md="Verified.",
        status="VERIFIED_DISCOVERY",
        sci_ir=sealed.ir.model_dump(mode="json"),
        intent_blueprint_jcs=cres.blueprint_jcs,
        nl_compile_report={"ok": True, "repair_rounds": 0},
        source="llm_nl_v2",
        sciir_commitment_blake3="f" * 64,  # intentionally wrong commitment
    )
    with pytest.raises(IngestionError) as exc_info:
        load_vault_bundle(tmp_path, run_id)
    assert exc_info.value.code == "VAULT_SCIIR_COMMITMENT_MISMATCH"


def test_v2_vault_computed_no_claim_rejected_as_evidence(tmp_path: Path, monkeypatch) -> None:
    """COMPUTED_NO_CLAIM is never admitted as verified positive evidence (T6)."""
    run_id = "v2_claimless"
    _patch_cert(monkeypatch, run_id, SimpleNamespace(value="COMPUTED_NO_CLAIM"))
    cert_obj = {"run_id": run_id, "epistemic_verdict": "COMPUTED_NO_CLAIM"}
    ResearchVaultManager(tmp_path).register_run(
        run_id=run_id,
        title="Claimless run",
        blueprint=_dummy_bp(run_id),
        report_md="Computed.",
        status="COMPUTED_NO_CLAIM",
    )
    run_dir = tmp_path / ".invar" / "research_vault" / run_id
    from invar_agent.research.vault import write_vault_manifest
    (run_dir / "meaningfulness_certificate.json").write_text(json.dumps(cert_obj), encoding="utf-8")
    meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    meta["meaningfulness_certificate"] = cert_obj
    (run_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    write_vault_manifest(run_dir, run_id=run_id, epistemic_verdict="COMPUTED_NO_CLAIM", status="COMPUTED_NO_CLAIM")
    with pytest.raises(IngestionError) as exc_info:
        load_vault_bundle(tmp_path, run_id)
    assert exc_info.value.code == "COMPUTED_NO_CLAIM_NOT_EVIDENCE"


def test_v2_vault_falsification_admitted_as_negative_constraint(tmp_path: Path, monkeypatch) -> None:
    """VERIFIED_FALSIFICATION is admitted strictly as NEGATIVE_CONSTRAINT_ONLY."""
    run_id = "v2_falsified"
    _patch_cert(monkeypatch, run_id, _m.EpistemicVerdict.VERIFIED_FALSIFICATION)
    ResearchVaultManager(tmp_path).register_run(
        run_id=run_id,
        title="Falsified run",
        blueprint=_dummy_bp(run_id),
        report_md="Falsified.",
        status="VERIFIED_FALSIFICATION",
    )
    ir = load_vault_bundle(tmp_path, run_id)
    assert ir.research_import_role == "NEGATIVE_CONSTRAINT_ONLY"
    assert ir.negative_constraints and ir.negative_constraints[0]["run_id"] == run_id
