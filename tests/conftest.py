"""Pytest configuration for xdist worker isolation and optional Z3 thread-confinement probing."""
from __future__ import annotations

import faulthandler
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import threading
import time
from typing import Any

import pytest

WORKER = os.environ.get("PYTEST_XDIST_WORKER")
_SCRATCH: list[Path] = []
_Z3_PROBE_ORIGINALS: dict[type, Any] = {}
_Z3_FOREIGN_RELEASES: list[tuple[str, int, str]] = []
_Z3_INTENTIONAL_RACE_DEFERRED = 0
_TRACE_FILE = None


def pytest_addoption(parser):
    parser.addoption("--k", action="store", type=int, default=1, help="live_eval repetitions per task")


@pytest.fixture(scope="session")
def live_k(request) -> int:
    return max(1, int(request.config.getoption("--k")))


def _write_progress_event(event: str, nodeid: str, **detail) -> None:
    base = os.environ.get("INVAR_TEST_PROGRESS", "").strip()
    if not base:
        return
    suffix = WORKER or "main"
    path = Path(f"{base}.{suffix}.jsonl")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"event": event, "nodeid": nodeid, "t": time.time(), **detail}) + "\n")
    except OSError:
        pass


def pytest_runtest_logstart(nodeid, location):
    _write_progress_event("start", str(nodeid))


def pytest_runtest_logfinish(nodeid, location):
    _write_progress_event("finish", str(nodeid))


def pytest_runtest_logreport(report):
    _write_progress_event(
        "report", report.nodeid, phase=report.when, outcome=report.outcome,
        detail=report.longreprtext if report.failed else "",
    )


def record_intentional_z3_race_deferred(delta: int) -> None:
    global _Z3_INTENTIONAL_RACE_DEFERRED
    _Z3_INTENTIONAL_RACE_DEFERRED += max(0, int(delta))


def _install_z3_probe() -> None:
    """When INVAR_Z3_THREAD_PROBE=1, record any Z3 __del__ called off the Z3 worker thread."""
    try:
        import z3  # type: ignore
        from invar_agent.runtime.isolation import get_z3_worker_tid
    except Exception:
        return

    for cls in (z3.AstRef, z3.Solver, z3.ModelRef, z3.AstVector):
        if cls in _Z3_PROBE_ORIGINALS:
            continue
        orig = cls.__del__
        _Z3_PROBE_ORIGINALS[cls] = orig

        def _make_probe(c: type, fn: Any):
            def _probed_del(self: Any):
                if os.environ.get("_INVAR_Z3_INTENTIONAL_RACE") != "1":
                    worker_tid = get_z3_worker_tid()
                    cur_tid = threading.get_ident()
                    if worker_tid is not None and cur_tid != worker_tid:
                        _Z3_FOREIGN_RELEASES.append(
                            (c.__name__, cur_tid, threading.current_thread().name)
                        )
                return fn(self)

            return _probed_del

        cls.__del__ = _make_probe(cls, orig)


def pytest_configure(config):
    global _TRACE_FILE
    try:
        os.environ["INVAR_LIVE_K"] = str(max(1, int(config.getoption("--k"))))
    except Exception:
        pass
    progress = os.environ.get("INVAR_TEST_PROGRESS")
    if progress:
        trace = Path(f"{progress}.trace.{os.getpid()}")
        _TRACE_FILE = trace.open("w", encoding="utf-8")
        if hasattr(signal, "SIGUSR2"):
            faulthandler.register(signal.SIGUSR2, file=_TRACE_FILE, all_threads=True)
            trace.with_suffix(f"{trace.suffix}.ready").touch()
    if os.environ.get("INVAR_Z3_THREAD_PROBE") == "1":
        _install_z3_probe()

    if not WORKER:
        return
    for name in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    root = Path(tempfile.mkdtemp(prefix=f"invar_ws_{WORKER}_"))
    _SCRATCH.append(root)
    os.environ["INVAR_WORKSPACE_DIR"] = str(root / "workspace")
    os.environ["INVAR_CONFIG_PATH"] = str(root / "config.json")
    from hypothesis import HealthCheck, database, settings

    db = Path(config.rootpath) / ".hypothesis" / "xdist" / WORKER
    db.mkdir(parents=True, exist_ok=True)
    settings.register_profile(
        f"invar_{WORKER}",
        database=database.DirectoryBasedExampleDatabase(str(db)),
        suppress_health_check=[HealthCheck.too_slow],
        deadline=None,
    )
    settings.load_profile(f"invar_{WORKER}")


@pytest.hookimpl(tryfirst=True)
def pytest_sessionfinish(session, exitstatus):
    trace = _TRACE_FILE or sys.__stderr__
    if trace is not None:
        delay = float(os.environ.get("INVAR_TEST_SHUTDOWN_TRACE_DELAY", "15"))
        faulthandler.dump_traceback_later(delay, file=trace)
    isolation = sys.modules.get("invar_agent.runtime.isolation")
    if isolation is not None and not isolation.shutdown_z3_executor():
        print("\n[INVAR_Z3_SHUTDOWN] Executor did not stop within the shutdown deadline")
        session.exitstatus = 1
    if os.environ.get("INVAR_Z3_THREAD_PROBE") == "1":
        from invar_agent.runtime.isolation import get_z3_deferred_release_count

        deferred = max(0, get_z3_deferred_release_count() - _Z3_INTENTIONAL_RACE_DEFERRED)
        if _Z3_FOREIGN_RELEASES or deferred:
            print(
                f"\n[INVAR_Z3_THREAD_PROBE] FAILURE: "
                f"foreign_releases={len(_Z3_FOREIGN_RELEASES)} "
                f"deferred_releases={deferred} "
                f"sample={_Z3_FOREIGN_RELEASES[:5]}"
            )
            session.exitstatus = 1
        else:
            print(
                "\n[INVAR_Z3_THREAD_PROBE] OK: 0 foreign-thread Z3 releases, "
                "0 unexpected deferred releases"
            )


def pytest_unconfigure(config):
    for cls, orig in list(_Z3_PROBE_ORIGINALS.items()):
        try:
            cls.__del__ = orig
        except Exception:
            pass
    _Z3_PROBE_ORIGINALS.clear()
    for root in _SCRATCH:
        shutil.rmtree(root, ignore_errors=True)
    _SCRATCH.clear()
