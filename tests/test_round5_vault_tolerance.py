import json

from fastapi.testclient import TestClient

from invar_agent import server
from invar_agent.research import meaningfulness as m
from invar_agent.research.claims import ComputationCertificate, seal_computation_certificate
from invar_agent.research.uniqueness import check_intra_vault_uniqueness, load_verified_vault_entries
from invar_agent.research.vault import ResearchVaultManager, write_vault_manifest

from test_falsification_uniqueness_core import cds, fidelity, graph


def _archive(vault, certificate, *, signature=None, inconsistent=False):
    run_id = certificate.run_id
    directory = vault.run_dir(run_id)
    directory.mkdir(parents=True)
    verdict = certificate.epistemic_verdict.value
    raw = certificate.model_dump(mode="json")
    metadata = {
        "run_id": run_id,
        "status": verdict,
        "meaningfulness_certificate": {} if inconsistent else raw,
    }
    if signature is not None:
        metadata["canonical_signature"] = signature.model_dump(mode="json")
    (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (directory / "meaningfulness_certificate.json").write_text(json.dumps(raw), encoding="utf-8")
    (directory / "blueprint.json").write_text(json.dumps({
        "blueprint_id": run_id, "title": "Scalar research", "falsifiable_hypothesis": "x >= 0",
        "search_queries": [], "code_template": "",
        "contracts": [{"contract_id": "scalar", "target_backend": "cpp",
                       "initial_state": [0.0], "dt": 1.0, "steps": 1,
                       "invariants": [{"variable_name": "x", "assertion": "state[0] >= 0"}]}],
    }), encoding="utf-8")
    (directory / "report.md").write_text("# Research results", encoding="utf-8")
    (directory / "unified_module.py").write_text("", encoding="utf-8")
    write_vault_manifest(directory, run_id=run_id, epistemic_verdict=verdict, status=verdict)


def test_vault_http_and_uniqueness_tolerate_compute_and_tampered_entries(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_STATE", None)
    vault = ResearchVaultManager(tmp_path)
    model = graph("x >= 0", equations={"law": "x*x-x"})
    signature = cds(model)
    verified = m.build_meaningfulness_certificate(
        run_id="verified", verdict=m.EpistemicVerdict.VERIFIED_DISCOVERY, ihcg=model,
        contract_audit=m.ContractAudit(entailment_locked=True, classification="CONSTRAINING", z3_logic_tier="QF_LRA"),
        nontriviality_audit=m.verify_claim_nontriviality(model, ["x >= 0"]),
        purity_audit=m.PurityAudit(static_purity_passed=True, domain_tag="test"),
        fidelity_audit=fidelity(), identifiability_audit=m.IdentifiabilityAudit(coupling_passed=True),
        uniqueness_audit=m.UniquenessAudit(
            passed=True, cds_model_hash=signature.model_hash, cds_claim_hash=signature.claim_hash,
            cds_full_hash=signature.full_hash, vault_class="NOVEL_FIRST_IN_VAULT", reference_nontrivial=True,
        ),
        significance_audit=m.SignificanceAudit(
            passed=True, null_baseline_description="closed null", effect_size_estimate=1.0,
            certified_lower_margin=0.9, method="ODE_GCI_SEPARATION", relative_effect_size=1.0,
            micro_effect_warning=False,
        ),
        uast_digest="d" * 64,
    )
    _archive(vault, verified, signature=signature)
    compute = ComputationCertificate(
        run_id="computation", ihcg_digest="a" * 64, uast_digest="b" * 64,
        purity_audit={"passed": True}, quantities=(), claim_set_digest="c" * 64, blake3_receipt="0" * 64,
    )
    _archive(vault, seal_computation_certificate(compute))
    _archive(vault, seal_computation_certificate(compute.model_copy(update={"run_id": "tampered"})), inconsistent=True)

    with TestClient(server.create_app(workspace_root=tmp_path)) as client:
        response = client.get("/api/v1/research/vault")
        assert response.status_code == 200
        assert {row["run_id"]: row["status"] for row in response.json()["runs"]} == {
            "verified": "VERIFIED_DISCOVERY", "computation": "COMPUTED_NO_CLAIM", "tampered": "INTEGRITY_ERROR",
        }
        for run_id, code in (("computation", "COMPUTED_NO_CLAIM_NOT_EVIDENCE"), ("tampered", "VAULT_CERTIFICATE_MISMATCH")):
            result = client.post("/api/v1/builder/ingest", data={"vault_ids": json.dumps([run_id])})
            assert result.status_code == 422 and result.json()["detail"]["code"] == code

    entries = load_verified_vault_entries(vault)
    assert [entry.run_id for entry in entries] == ["verified"]
    duplicate = check_intra_vault_uniqueness(
        signature, model, m.EpistemicVerdict.VERIFIED_DISCOVERY, entries, epsilon_disc=1e-6, epsilon_total=1e-6,
    )
    assert duplicate.vault_class == "EXACT_ALGEBRAIC_DUPLICATE"
