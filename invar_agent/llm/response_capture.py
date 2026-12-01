"""Opt-in, local capture of replayable research completions."""

import json
import logging
import os
import re
from pathlib import Path
from threading import Lock

from .errors import redact_secrets
from .telemetry import get_active_run_context

_lock = Lock()
_logger = logging.getLogger(__name__)


def capture_response(request, response, *, phase, attempt, finish_reason, api_key):
    root = os.environ.get("INVAR_LLM_RESPONSE_CAPTURE_DIR")
    run = get_active_run_context()
    if not root or run is None or not re.fullmatch(r"[A-Za-z0-9_-]+", run.run_uid):
        return

    def scrub(value):
        if isinstance(value, str):
            return redact_secrets(value, api_key)
        if isinstance(value, dict):
            return {key: scrub(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [scrub(item) for item in value]
        return value

    directory = Path(root)
    payload = scrub(dict(request=request, response=response, phase=phase,
                         attempt=attempt, finish_reason=finish_reason))
    try:
        with _lock:
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            target = directory / f"{run.run_uid}.jsonl"
            if target.is_symlink():
                raise OSError(f"Refusing to write response capture to symlink: {target}")
            flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(target, flags, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=True) + "\n")
    except OSError:
        _logger.warning("Could not write opt-in LLM response capture")
