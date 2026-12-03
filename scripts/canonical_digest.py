"""Canonical digest of compiled SciIR files without prose, to compare repeated runs of one prompt.

usage: python scripts/canonical_digest.py SCI_IR.json [SCI_IR.json ...]
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from invar_agent.ir.ihcg_bridge import domain_commit_raw, jcs_canonicalize  # noqa: E402

PROSE = frozenset({
    "assumptions_ledger", "assumption_text", "description", "display_symbol", "ir_id", "justification",
    "problem_summary", "prompt_quote", "source_quote", "source_text", "statement", "user_prompt_digest",
    "ihcg_commitment_blake3",
})


def strip(value):
    if isinstance(value, dict):
        return {k: strip(v) for k, v in value.items() if k not in PROSE}
    return [strip(v) for v in value] if isinstance(value, list) else value


def digest(path: Path) -> str:
    sci_ir = json.loads(path.read_text(encoding="utf-8"))
    return domain_commit_raw(0x06, jcs_canonicalize(strip(sci_ir)))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        print(digest(Path(name)), name)
