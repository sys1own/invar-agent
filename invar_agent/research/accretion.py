"""Content hash of an emitted kernel module."""

from __future__ import annotations

import hashlib


def code_hash(code: str) -> str:
    return hashlib.blake2b(code.encode(), digest_size=32).hexdigest()
