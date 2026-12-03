#!/usr/bin/env python3
"""Unified two-lane offline test runner for invar-agent (UPG-018 non-hanging watchdog).

Runs:
  1. ``cargo test`` (unless ``--pytest-only`` is passed)
  2. Parallel pytest lane: ``pytest -m "not live and not serial" -n auto --maxprocesses=<workers> --dist loadgroup``
  3. Serial pytest lane:   ``pytest -m "serial and not live" -n 0``

Monitors child stdout on a background thread with an idle watchdog
(`INVAR_TEST_IDLE_TIMEOUT`, default 300s). On idle timeout or unreported tests,
prints started-but-unfinished node IDs, kills the process tree, and exits with code 3.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time


REPO_ROOT = Path(__file__).resolve().parent.parent
_COLLECTED_RE = re.compile(r"collected\s+(\d+)\s+items(?:\s*/\s*(\d+)\s+deselected)?")
_SUMMARY_RE = re.compile(r"(\d+)\s+passed")


def _default_workers() -> int:
    raw = os.environ.get("INVAR_TEST_WORKERS", "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= 1:
                return val
        except ValueError:
            pass
    return 6


def _idle_timeout_s() -> float:
    raw = os.environ.get("INVAR_TEST_IDLE_TIMEOUT", "").strip()
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return 300.0


def _kill_process_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            capture_output=True,
            check=False,
        )
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except OSError:
            proc.kill()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def _progress_records(progress_base: Path):
    for path in sorted(progress_base.parent.glob(f"{progress_base.name}.*.jsonl")):
        try:
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue
        except OSError:
            continue


def _read_progress_files(progress_base: Path) -> tuple[set[str], set[str]]:
    started: set[str] = set()
    finished: set[str] = set()
    for rec in _progress_records(progress_base):
        if rec["event"] == "start":
            started.add(rec["nodeid"])
        elif rec["event"] == "finish":
            finished.add(rec["nodeid"])
    return started, finished


def _interrupted_summary(progress_base: Path) -> int:
    _, finished = _read_progress_files(progress_base)
    passed, failed = set(), set()
    shown = set()
    for rec in _progress_records(progress_base):
        if rec["event"] != "report":
            continue
        nodeid = rec["nodeid"]
        if rec["outcome"] == "failed":
            failed.add(nodeid)
            key = (nodeid, rec["phase"])
            if key not in shown:
                shown.add(key)
                print(f"\n[FAILED {rec['phase']}] {nodeid}\n{rec['detail']}", flush=True)
        elif rec["outcome"] == "passed" and rec["phase"] == "call":
            passed.add(nodeid)
    return len((passed & finished) - failed)


def _watchdog_diagnostics(pid: int, progress_base: Path | None) -> None:
    print("[WATCHDOG] Process tree (PID PPID COMMAND):", file=sys.stderr, flush=True)
    seen = set()
    if os.name == "nt":
        cmd = ["powershell.exe", "-NoProfile", "-Command",
               "Get-CimInstance Win32_Process | ForEach-Object {"
               " '{0} {1} {2}' -f $_.ProcessId, $_.ParentProcessId, $_.Name }"]
    else:
        cmd = ["ps", "-A", "-o", "pid=,ppid=,comm="]
    try:
        output = subprocess.check_output(cmd, text=True, errors="replace", timeout=3)
        children: dict[int, list[tuple[int, str]]] = {}
        rows: dict[int, str] = {}
        for line in output.splitlines():
            fields = line.split(maxsplit=2)
            if len(fields) != 3 or not (fields[0].isdigit() and fields[1].isdigit()):
                continue
            child, parent = int(fields[0]), int(fields[1])
            rows[child] = line.strip()
            children.setdefault(parent, []).append((child, line.strip()))
        pending = [(pid, rows.get(pid, str(pid)), 0)]
        while pending:
            child, row, depth = pending.pop()
            if child in seen:
                continue
            seen.add(child)
            print("  " * depth + row, file=sys.stderr)
            pending.extend((c, r, depth + 1) for c, r in reversed(children.get(child, [])))
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"[WATCHDOG] Process tree unavailable: {exc}", file=sys.stderr)

    if progress_base is None:
        return
    traces = sorted(p for p in progress_base.parent.glob(f"{progress_base.name}.trace.*")
                    if p.suffix[1:].isdigit())
    if hasattr(signal, "SIGUSR2"):
        for path in traces:
            worker_pid = int(path.suffix[1:])
            if worker_pid in seen and path.with_suffix(f"{path.suffix}.ready").exists():
                try:
                    os.kill(worker_pid, signal.SIGUSR2)
                except OSError:
                    pass
        if traces:
            time.sleep(0.25)
    for path in traces:
        try:
            dump = path.read_text(encoding="utf-8", errors="replace")
            if dump:
                print(f"[WATCHDOG] Python stacks for PID {path.suffix[1:]}:\n{dump}", file=sys.stderr)
        except OSError as exc:
            print(f"[WATCHDOG] Could not read {path}: {exc}", file=sys.stderr)


def _run_step(
    label: str,
    cmd: list[str],
    env: dict[str, str],
    *,
    progress_base: Path | None = None,
    idle_timeout_s: float = 300.0,
) -> tuple[int, float, str, bool]:
    print(f"\n=== [{label}] {' '.join(cmd)} ===", flush=True)
    t0 = time.perf_counter()
    step_env = dict(env)
    step_env["PYTHONUNBUFFERED"] = "1"
    if progress_base is not None:
        step_env["INVAR_TEST_PROGRESS"] = str(progress_base)
        step_env["INVAR_TEST_SHUTDOWN_TRACE_DELAY"] = str(min(15.0, idle_timeout_s / 2))

    popen_kwargs: dict = dict(
        cwd=str(REPO_ROOT),
        env=step_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen(cmd, **popen_kwargs)

    lines: list[str] = []
    last_activity = [time.monotonic()]
    eof_event = threading.Event()

    def _reader() -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                last_activity[0] = time.monotonic()
                sys.stdout.write(line)
                sys.stdout.flush()
                lines.append(line)
        finally:
            eof_event.set()

    reader_t = threading.Thread(target=_reader, daemon=True)
    reader_t.start()

    timed_out = False
    while not eof_event.wait(timeout=1.0):
        if proc.poll() is not None:
            eof_event.wait(timeout=5.0)
            break
        if time.monotonic() - last_activity[0] > idle_timeout_s:
            timed_out = True
            print(
                f"\n[WATCHDOG] {label} idle for > {idle_timeout_s:.1f}s — killing process tree!",
                file=sys.stderr,
                flush=True,
            )
            if progress_base is not None:
                started, finished = _read_progress_files(progress_base)
                unfinished = sorted(started - finished)
                print(
                    f"[WATCHDOG] Started-but-unfinished nodes ({len(unfinished)}): {unfinished[:30]}",
                    file=sys.stderr,
                    flush=True,
                )
            try:
                _watchdog_diagnostics(proc.pid, progress_base)
            finally:
                _kill_process_tree(proc)
            break

    reader_t.join(timeout=5.0)
    rc = 3 if timed_out else proc.wait()
    elapsed = time.perf_counter() - t0
    return rc, elapsed, "".join(lines), timed_out


def _collect_nodeids(pytest_prefix: list[str], marker_expr: str, env: dict[str, str]) -> list[str] | None:
    proc = subprocess.run(
        [*pytest_prefix, "--collect-only", "-q", "-m", marker_expr],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        return None
    nodeids: list[str] = []
    for line in proc.stdout.splitlines():
        s = line.strip()
        if "::" in s and not s.startswith(("=", "-", "WARNING")):
            nodeids.append(s)
    return nodeids


def _parse_passed(output: str) -> int:
    matches = _SUMMARY_RE.findall(output)
    return int(matches[-1]) if matches else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run invar-agent offline test suite (two-lane).")
    parser.add_argument(
        "--workers",
        type=int,
        default=_default_workers(),
        help="Max pytest-xdist worker processes for parallel lane (default: INVAR_TEST_WORKERS or 6).",
    )
    parser.add_argument(
        "--pytest-only",
        action="store_true",
        help="Skip cargo test and run only the two pytest lanes.",
    )
    parser.add_argument(
        "--verify-partition",
        action="store_true",
        help="Verify exact test count partition and that every collected node reports completion.",
    )
    parser.add_argument(
        "--gates",
        action="store_true",
        help="Run structural release gates (cargo test + DAG/wiring/no-legacy/byte-identity/wire-schema) before the two lanes.",
    )
    parser.add_argument(
        "--extra-pytest-args",
        nargs=argparse.REMAINDER,
        default=[],
        help="Additional arguments forwarded to both pytest lanes.",
    )
    args = parser.parse_args(argv)

    env = os.environ.copy()
    env.pop("PYTEST_ADDOPTS", None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    for _tvar in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
        env.setdefault(_tvar, "1")
    idle_limit = _idle_timeout_s()

    pytest_exe = str(Path(sys.executable).parent / ("pytest.exe" if os.name == "nt" else "pytest"))
    if not Path(pytest_exe).is_file():
        pytest_prefix = [sys.executable, "-m", "pytest"]
    else:
        pytest_prefix = [pytest_exe]

    total_start = time.perf_counter()
    cargo_s: float | None = None
    cargo_rc = 0

    if not args.pytest_only or args.gates:
        cargo_rc, cargo_s, _, cargo_to = _run_step("cargo test --workspace", ["cargo", "test", "--workspace"], env, idle_timeout_s=idle_limit)
        if cargo_to or cargo_rc != 0:
            print(f"\n[FAIL] cargo test exited with {cargo_rc} after {cargo_s:.2f}s")
            return 3 if cargo_to else cargo_rc

    if args.gates:
        gate_cmd = [
            *pytest_prefix,
            "tests/test_import_dag.py",
            "tests/nl/test_wiring.py",
            "tests/test_no_legacy.py",
            "tests/test_v2_kernel_byte_identity.py",
            "tests/nl/test_contracts_wire.py",
            "tests/test_loc_budget.py",
            "-q",
            "-n",
            "0",
        ]
        gate_rc, gate_s, _, gate_to = _run_step("structural gates (-n 0)", gate_cmd, env, idle_timeout_s=idle_limit)
        if gate_to or gate_rc != 0:
            print(f"\n[FAIL] structural gates exited with {gate_rc} after {gate_s:.2f}s")
            return 3 if gate_to else gate_rc

    collected_total: list[str] | None = None
    if args.verify_partition:
        collected_total = _collect_nodeids(pytest_prefix, "not live", env)
        collected_par = _collect_nodeids(pytest_prefix, "not live and not serial", env)
        collected_ser = _collect_nodeids(pytest_prefix, "serial and not live", env)
        if collected_total is None or collected_par is None or collected_ser is None:
            print("[FAIL] Failed to collect test node IDs!", file=sys.stderr)
            return 2
        n_total, n_par, n_ser = len(collected_total), len(collected_par), len(collected_ser)
        print(
            f"\n[partition] total_offline={n_total}, parallel={n_par}, serial={n_ser}, "
            f"sum={n_par + n_ser}",
            flush=True,
        )
        if n_total <= 0 or n_par + n_ser != n_total or (set(collected_par) | set(collected_ser)) != set(collected_total):
            print("[FAIL] Test partition mismatch!", file=sys.stderr)
            return 2

    prog_dir = Path(tempfile.mkdtemp(prefix=".invar_test_progress_", dir=Path.home()))
    keep_reports = True
    try:
        par_prog = prog_dir / "par"
        ser_prog = prog_dir / "ser"

        par_cmd = [
            *pytest_prefix,
            "-rfE",
            "-m",
            "not live and not serial",
            "-n",
            "auto",
            f"--maxprocesses={max(1, args.workers)}",
            "--dist",
            "loadgroup",
            *args.extra_pytest_args,
        ]
        par_rc, par_s, par_out, par_to = _run_step(
            f"pytest parallel (max {args.workers} workers)",
            par_cmd,
            env,
            progress_base=par_prog,
            idle_timeout_s=idle_limit,
        )

        ser_cmd = [
            *pytest_prefix,
            "-rfE",
            "-m",
            "serial and not live",
            "-n",
            "0",
            *args.extra_pytest_args,
        ]
        ser_rc, ser_s, ser_out, ser_to = _run_step(
            "pytest serial (-n 0)",
            ser_cmd,
            env,
            progress_base=ser_prog,
            idle_timeout_s=idle_limit,
        )

        par_started, par_finished = _read_progress_files(par_prog)
        ser_started, ser_finished = _read_progress_files(ser_prog)
        all_finished = par_finished | ser_finished
        unreported: list[str] = []
        if args.verify_partition and collected_total is not None and not args.extra_pytest_args:
            unreported = sorted(set(collected_total) - all_finished)

        total_s = time.perf_counter() - total_start
        par_passed = _interrupted_summary(par_prog) if par_to or (par_rc and not _SUMMARY_RE.search(par_out)) else _parse_passed(par_out)
        ser_passed = _interrupted_summary(ser_prog) if ser_to or (ser_rc and not _SUMMARY_RE.search(ser_out)) else _parse_passed(ser_out)

        print("\n================ OFFLINE TEST SUMMARY ================")
        if cargo_s is not None:
            print(f"  Cargo test    : {cargo_s:7.2f} s  (exit {cargo_rc})")
        print(f"  Parallel lane : {par_s:7.2f} s  (exit {par_rc}, {par_passed} passed, workers<={args.workers})")
        print(f"  Serial lane   : {ser_s:7.2f} s  (exit {ser_rc}, {ser_passed} passed)")
        if args.verify_partition and collected_total is not None:
            print(f"  Reported      : {len(all_finished)}/{len(collected_total)} finished, {len(unreported)} unreported")
        print(f"  Total wall    : {total_s:7.2f} s  ({total_s / 60.0:.2f} min, {par_passed + ser_passed} pytest passed)")
        print("======================================================")

        if par_to or ser_to:
            return 3
        if unreported:
            print(f"[FAIL] {len(unreported)} collected tests never reported completion: {unreported[:20]}", file=sys.stderr)
            return 3
        if par_rc != 0:
            return par_rc
        if ser_rc != 0:
            return ser_rc
        keep_reports = False
        return 0
    finally:
        if keep_reports:
            print(f"[REPORT] Test reports and traceback dumps: {prog_dir}", flush=True)
        else:
            shutil.rmtree(prog_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
