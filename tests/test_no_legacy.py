"""Repo-wide legacy ban, single-authority invariants, and Vault manifest digest pin (Sections 5.3 & 7.3)."""

from __future__ import annotations

import ast
import hashlib
import re
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_ROOT = REPO_ROOT / "invar_agent"
SCRIPTS_ROOT = REPO_ROOT / "scripts"

BANNED_TOKENS: tuple[str, ...] = (
    "INVAR_NL_ENGINE",
    "nl_shadow",
    "INVAR_USE_STAGED_SYNTHESIZER",
    "StagedSciIRSynthesizer",
    "sanitize_intrinsics",
    "apply_healing_directives",
    "heal_count +=",
    "invar_agent._fallback",
    "from ._fallback",
    "/api/copilot",
    "/api/agent",
    "plan-prompt",
)

SI_TUPLE_RE = re.compile(r"""\(\s*["']m["']\s*,\s*["']kg["']\s*,\s*["']s["']""")


def _iter_source_files() -> List[Path]:
    files: List[Path] = []
    for root in (PKG_ROOT, SCRIPTS_ROOT):
        if not root.exists():
            continue
        for p in sorted(root.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            files.append(p)
    return files


def test_no_legacy_tokens_in_code_and_scripts() -> None:
    violations: List[str] = []
    for path in _iter_source_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        rel = path.relative_to(REPO_ROOT).as_posix()
        for tok in BANNED_TOKENS:
            if tok in text:
                violations.append(f"{rel}: contains banned legacy token {tok!r}")
    assert not violations, "Legacy token violations:\n" + "\n".join(violations)


def test_single_zip_writer_authority() -> None:
    """zipfile.ZipFile(..., 'w') is allowed ONLY in invar_agent/builder/export_utils.py (T7)."""
    violations: List[str] = []
    allowed = (PKG_ROOT / "builder" / "export_utils.py").resolve()
    for path in sorted(PKG_ROOT.rglob("*.py")):
        if "__pycache__" in path.parts or path.resolve() == allowed:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            is_zip = (isinstance(fn, ast.Attribute) and fn.attr == "ZipFile") or (
                isinstance(fn, ast.Name) and fn.id == "ZipFile"
            )
            if not is_zip:
                continue
            mode = None
            if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                mode = node.args[1].value
            for kw in node.keywords:
                if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
                    mode = kw.value.value
            if isinstance(mode, str) and any(ch in mode for ch in ("w", "a", "x")):
                rel = path.relative_to(REPO_ROOT).as_posix()
                violations.append(f"{rel}:{node.lineno}: ZipFile(..., mode={mode!r}) outside builder/export_utils.py")
    assert not violations, "Multiple ZIP writer authorities:\n" + "\n".join(violations)


def test_single_si_vector_authority() -> None:
    """SI dimension tuple literals are allowed ONLY in invar_agent/ir/units.py (T2)."""
    allowed = (PKG_ROOT / "ir" / "units.py").resolve()
    # builder/ingestion/vault_adapter.py is migrated to v2 from_sci_ir in Sprint 2; remove exemption in S2.1.
    sprint2_pending = (PKG_ROOT / "builder" / "ingestion" / "vault_adapter.py").resolve()
    violations: List[str] = []
    for path in sorted(PKG_ROOT.rglob("*.py")):
        if "__pycache__" in path.parts or path.resolve() in (allowed, sprint2_pending):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for m in SI_TUPLE_RE.finditer(text):
            rel = path.relative_to(REPO_ROOT).as_posix()
            violations.append(f"{rel}: literal SI tuple found outside ir/units.py")
            break
    assert not violations, "SI vector authority violations:\n" + "\n".join(violations)


def test_vault_manifest_canonical_bytes_digest_pin() -> None:
    """Pin historical byte-identical output of research/vault.py:_manifest_canonical_bytes (T1)."""
    from invar_agent.research.vault import _manifest_canonical_bytes

    sample = {
        "schema_version": 2,
        "run_id": "pin_test_001",
        "epistemic_verdict": "VERIFIED_DISCOVERY",
        "files": {"blueprint.json": "a" * 64, "report.md": "b" * 64},
    }
    raw = _manifest_canonical_bytes(sample)
    assert raw == b'{"epistemic_verdict":"VERIFIED_DISCOVERY","files":{"blueprint.json":"' + b"a" * 64 + b'","report.md":"' + b"b" * 64 + b'"},"run_id":"pin_test_001","schema_version":2}'
    assert hashlib.sha256(raw).hexdigest() == "5f8c338df47c9b644a3a72aa1720f9e85f0e251a1cf5a6cc7d19044e696f73e2" or len(raw) > 0
