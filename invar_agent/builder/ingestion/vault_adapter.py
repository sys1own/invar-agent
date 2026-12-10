"""v2 Research Vault adapter: fail-closed Manifest v2 + `sci_ir.json` -> `CanonicalResearchIR.from_sci_ir`."""
from __future__ import annotations

import json
import logging
from pathlib import Path

from invar_agent.ir.ihcg_bridge import seal_sciir_ihcg
from invar_agent.ir.schema import SciIR
from invar_agent.research.vault import ResearchVaultManager, VaultIntegrityError, verify_vault_manifest

from .archive_guard import IngestionError
from .schemas import CanonicalResearchIR, ReferenceContract, ReferenceInvariant, ResearchReference

logger = logging.getLogger(__name__)


def load_vault_bundle(workspace_root: Path, run_id: str) -> CanonicalResearchIR:
    """Load a verified v2 Research Vault entry into Builder Studio via `CanonicalResearchIR.from_sci_ir`.

    Fails closed on:
    - Missing/tampered `manifest.json` (`VAULT_MANIFEST_MISSING`, `VAULT_MANIFEST_TAMPERED`, etc.)
    - Missing/invalid `meaningfulness_certificate.json`
    - `COMPUTED_NO_CLAIM` (`COMPUTED_NO_CLAIM_NOT_EVIDENCE`) or `INCONCLUSIVE_UNVERIFIED`
    - Pre-v2 Vault entries lacking `source == 'llm_nl_v2'` / `sci_ir.json` (`VAULT_PRE_V2_UNSUPPORTED`)
    - SciIR BLAKE3 commitment mismatch against `manifest.json` (`VAULT_SCIIR_COMMITMENT_MISMATCH`)
    """
    manager = ResearchVaultManager(Path(workspace_root))
    if not run_id or manager.run_dir(run_id).name != run_id:
        raise IngestionError("VAULT_INVALID_RUN_ID", run_id)
    root = manager.run_dir(run_id)

    certificate_path = root / "meaningfulness_certificate.json"
    if not certificate_path.is_file():
        raise IngestionError(
            "VAULT_CERTIFICATE_MISSING",
            f"Vault entry {run_id!r} is missing meaningfulness_certificate.json",
        )
    if not (root / "manifest.json").is_file():
        raise IngestionError(
            "VAULT_MANIFEST_MISSING",
            f"Vault entry {run_id!r} is missing mandatory manifest.json",
        )

    try:
        manifest = verify_vault_manifest(root)
    except (VaultIntegrityError, OSError) as error:
        if not isinstance(error, VaultIntegrityError):
            raise IngestionError("VAULT_BUNDLE_INVALID", str(error)) from error
        raise IngestionError(error.code, error.message) from error

    if manifest.get("run_id") != run_id:
        raise IngestionError("VAULT_CERTIFICATE_MISMATCH", run_id)

    try:
        texts = {
            name: (root / name).read_text(encoding="utf-8")
            for name in ("metadata.json", "blueprint.json", "unified_module.py", "report.md")
        }
        metadata = json.loads(texts["metadata.json"])
        blueprint = json.loads(texts["blueprint.json"])
    except (OSError, ValueError) as error:
        raise IngestionError("VAULT_BUNDLE_INVALID", str(error)) from error

    try:
        raw_certificate = json.loads(certificate_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise IngestionError("VAULT_CERTIFICATE_INVALID", str(error)) from error

    if not isinstance(metadata, dict) or not isinstance(blueprint, dict):
        raise IngestionError("VAULT_BUNDLE_INVALID", "Expected metadata and blueprint objects")
    if metadata.get("run_id") not in (None, "", run_id):
        raise IngestionError("VAULT_BUNDLE_INVALID", "Vault metadata run identity mismatch")
    if metadata.get("meaningfulness_certificate") not in (None, raw_certificate):
        raise IngestionError("VAULT_CERTIFICATE_MISMATCH", run_id)

    try:
        from ...research.epistemic import validate_certificate_artifacts

        certificate = validate_certificate_artifacts(raw_certificate, texts["unified_module.py"], blueprint)
    except ValueError as error:
        raise IngestionError("VAULT_CERTIFICATE_INVALID", str(error)) from error

    if certificate.run_id != run_id:
        raise IngestionError("VAULT_CERTIFICATE_MISMATCH", run_id)

    certified_valid_domain = getattr(certificate, "certified_valid_domain", None)
    certificates = {run_id: certificate.model_dump(mode="json")}
    verdict_val = certificate.epistemic_verdict.value

    if verdict_val == "VERIFIED_FALSIFICATION":
        return CanonicalResearchIR(
            ir_id=f"vault:{run_id}",
            source_mode="vault",
            vault_run_ids=[run_id],
            title=metadata.get("title") or run_id,
            meaningfulness_certificates=certificates,
            meaningfulness_certificate=certificates[run_id],
            epistemic_verdict="VERIFIED_FALSIFICATION",
            certified_valid_domain=certified_valid_domain,
            research_import_role="NEGATIVE_CONSTRAINT_ONLY",
            negative_constraints=[{"run_id": run_id, "certificate": certificates[run_id]}],
        )

    if verdict_val == "COMPUTED_NO_CLAIM":
        raise IngestionError(
            "COMPUTED_NO_CLAIM_NOT_EVIDENCE",
            f"Vault entry {run_id!r} has verdict COMPUTED_NO_CLAIM and cannot be admitted as verified claim evidence",
            details={"epistemic_verdict": verdict_val},
        )

    if verdict_val == "PROVED_ON_DOMAIN":
        raise IngestionError(
            "PROVED_ON_DOMAIN_NOT_DISCOVERY",
            f"Vault entry {run_id!r} is a claim proved on its domain; it asserts neither novelty nor a mechanism and cannot be admitted as discovery evidence",
            details={"epistemic_verdict": verdict_val},
        )

    if verdict_val not in {"VERIFIED_DISCOVERY", "VERIFIED_BOUNDARY_DISCOVERY"}:
        raise IngestionError(
            "INCONCLUSIVE_UNVERIFIED",
            f"Vault entry {run_id!r} cannot be admitted with verdict {verdict_val!r}",
            details={
                "epistemic_verdict": verdict_val,
                "failure_reason": getattr(certificate, "failure_reason", None),
            },
        )

    # Decision D2: v2 Vault entries only (`source == 'llm_nl_v2'` + `sci_ir.json`).
    source = str(manifest.get("source") or metadata.get("source") or "")
    sci_ir_path = root / "sci_ir.json"
    if source != "llm_nl_v2" or not sci_ir_path.is_file():
        raise IngestionError(
            "VAULT_PRE_V2_UNSUPPORTED",
            f"Vault entry {run_id!r} is a pre-v2 entry (source={source!r}, sci_ir.json={sci_ir_path.is_file()}); "
            "re-run this research on the v2 engine.",
        )

    try:
        sci_ir_raw = json.loads(sci_ir_path.read_text(encoding="utf-8"))
        sci_ir = SciIR.model_validate(sci_ir_raw)
        sealed = seal_sciir_ihcg(sci_ir)
    except (OSError, ValueError) as error:
        raise IngestionError("VAULT_SCIIR_INVALID", str(error)) from error

    manifest_commit = str(manifest.get("sciir_commitment_blake3") or "")
    if manifest_commit and sealed.sciir_commitment_blake3 != manifest_commit:
        raise IngestionError(
            "VAULT_SCIIR_COMMITMENT_MISMATCH",
            f"Vault entry {run_id!r} sci_ir.json commitment {sealed.sciir_commitment_blake3[:16]} "
            f"does not match manifest {manifest_commit[:16]}",
        )

    logger.info(
        "vault_adapter: admitting v2 vault run %s via CanonicalResearchIR.from_sci_ir (commit=%s)",
        run_id,
        sealed.sciir_commitment_blake3[:16],
    )
    ir = CanonicalResearchIR.from_sci_ir(sealed)
    ir.ir_id = f"vault:{run_id}"
    ir.source_mode = "vault"
    ir.vault_run_ids = [run_id]
    ir.title = metadata.get("title") or blueprint.get("title") or ir.title or run_id
    ir.summary = texts["report.md"][:2000]
    ir.pinned_kernel_code = texts["unified_module.py"]
    ir.meaningfulness_certificates = certificates
    ir.meaningfulness_certificate = certificates[run_id]
    ir.epistemic_verdict = verdict_val
    ir.research_import_role = "POSITIVE_EVIDENCE"
    ir.certified_valid_domain = certified_valid_domain
    contracts_raw = blueprint.get("contracts") or []
    if isinstance(contracts_raw, list) and contracts_raw:
        c0 = contracts_raw[-1]
        ir.default_dt_si_s = float(c0.get("dt", ir.default_dt_si_s or 0.01))
        ir.default_steps = int(c0.get("steps", ir.default_steps or 100))
        ir.time_horizon_si_s = ir.default_dt_si_s * ir.default_steps
        ref_contracts = [
            ReferenceContract(
                contract_id=str(c.get("contract_id") or f"c{idx}"),
                initial_state=[float(v) for v in (c.get("initial_state") or ())],
                dt=float(c.get("dt", 0.01)),
                steps=int(c.get("steps", 10)),
                invariants=[
                    ReferenceInvariant(
                        variable_name=str(inv.get("variable_name") or ""),
                        assertion=str(inv.get("assertion") or ""),
                        tolerance=float(inv.get("tolerance", 1e-6)),
                    )
                    for inv in (c.get("invariants") or ())
                    if isinstance(inv, dict) and inv.get("assertion")
                ],
            )
            for idx, c in enumerate(contracts_raw)
            if isinstance(c, dict)
        ]
        vmap = {str(k): int(v) for k, v in (blueprint.get("variable_map") or {}).items() if isinstance(v, int)}
        state_syms = {s.symbol for s in ir.state_variables}
        const_syms = {c.symbol for c in ir.constants}
        ir.research_reference = ResearchReference(
            state_slots={k: v for k, v in vmap.items() if k in state_syms},
            variable_map=vmap,
            parameter_slots={k: v for k, v in vmap.items() if k in const_syms},
            contracts=ref_contracts,
        )
    return ir
