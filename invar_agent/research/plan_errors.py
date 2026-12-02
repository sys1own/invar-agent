"""Formalization and planning error types, attempt sink, and diagnostics persistence."""

from __future__ import annotations

import copy
import json
import os
import re
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Iterable, Optional

FORMALIZATION_ATTEMPT_SINK: ContextVar[Optional[list[dict[str, Any]]]] = ContextVar(
    "formalization_attempt_sink", default=None
)

_SECRET_ENV_VARS = (
    "DEEPSEEK_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "ANTHROPIC_API_KEY",
)
_INLINE_KEY_RE = re.compile(r"\b(sk-[A-Za-z0-9_\-]{12,}|AIza[0-9A-Za-z_\-]{20,})\b")


def _redact_secrets(value: Any, extra_secrets: Iterable[str] = ()) -> Any:
    secrets = [s for s in extra_secrets if isinstance(s, str) and len(s) >= 8]
    for env_name in _SECRET_ENV_VARS:
        val = os.environ.get(env_name)
        if val and len(val) >= 8:
            secrets.append(val)

    def _scrub(obj: Any) -> Any:
        if isinstance(obj, str):
            out = obj
            for s in secrets:
                if s in out:
                    out = out.replace(s, "[REDACTED]")
            return _INLINE_KEY_RE.sub("[REDACTED]", out)
        if isinstance(obj, dict):
            return {k: _scrub(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_scrub(v) for v in obj]
        return obj

    return _scrub(value)


def persist_formalization_diagnostics(
    workspace_root: str | Path,
    run_uid: str,
    attempts: Iterable[dict[str, Any]],
    *,
    extra_secrets: Iterable[str] = (),
) -> Optional[Path]:
    """Persist per-attempt formalization diagnostics under <workspace>/.invar/diagnostics/formalization/<run_uid>/."""
    attempt_list = list(attempts)
    if not attempt_list:
        return None
    safe_uid = re.sub(r"[^A-Za-z0-9_.\-]", "_", str(run_uid or "unknown"))
    out_dir = Path(workspace_root) / ".invar" / "diagnostics" / "formalization" / safe_uid
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, item in enumerate(attempt_list, start=1):
        attempt_num = item.get("attempt", idx)
        sanitized = _redact_secrets(item, extra_secrets=extra_secrets)
        (out_dir / f"attempt_{attempt_num}.json").write_text(
            json.dumps(sanitized, indent=2, default=str),
            encoding="utf-8",
        )
    return out_dir


class FormalizationError(ValueError):
    def __init__(self, attempts):
        self.validation_attempts = tuple(copy.deepcopy(attempts))
        super().__init__(
            "FORMALIZATION_VALIDATION_FAILED\n"
            + "\n".join(f"attempt {item['attempt']}: {item['error']}" for item in attempts)
        )

    def structured_detail(
        self,
        *,
        run_uid: Optional[str] = None,
        diagnostics_dir: Optional[str] = None,
    ) -> dict[str, Any]:
        per_field: list[dict[str, Any]] = []
        for item in self.validation_attempts:
            for d in (item.get("diagnostics") or []):
                if isinstance(d, dict):
                    per_field.append({"attempt": item.get("attempt"), **d})
        out: dict[str, Any] = {
            "code": "PLANNING_VALIDATION_FAILED",
            "message": str(self),
            "attempts": [
                {
                    "attempt": item.get("attempt"),
                    "error_type": item.get("error_type"),
                    "error": item.get("error"),
                    "prompt_sha256": item.get("prompt_sha256"),
                    "elapsed_s": item.get("elapsed_s"),
                    "diagnostics": item.get("diagnostics") or [],
                    "encoding_diagnostics": item.get("encoding_diagnostics") or [],
                    "nl_report": item.get("nl_report"),
                }
                for item in self.validation_attempts
            ],
            "per_field_diagnostics": per_field,
        }
        first_nl_report = next(
            (item.get("nl_report") for item in self.validation_attempts if item.get("nl_report") is not None),
            None,
        )
        if first_nl_report is not None:
            out["nl_report"] = first_nl_report
        if run_uid:
            out["run_uid"] = run_uid
        if diagnostics_dir:
            out["diagnostics_dir"] = diagnostics_dir
        return out
