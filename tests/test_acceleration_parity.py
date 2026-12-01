"""BUG-040: INVAR_ACCEL_CACHE=0 lossless acceleration kill-switch parity tests."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import subprocess

import pytest

from invar_agent.runtime import cabi_bridge
from invar_agent.runtime.accel import accel_enabled
from invar_agent.runtime.cabi_bridge import DynamicCABIBridge
from invar_agent.runtime.isolation import run_isolated_kernel_smoke


def test_accel_enabled_flag_parsing(monkeypatch):
    monkeypatch.delenv("INVAR_ACCEL_CACHE", raising=False)
    assert accel_enabled() is True
    for off in ("0", "false", "FALSE", "off", "no"):
        monkeypatch.setenv("INVAR_ACCEL_CACHE", off)
        assert accel_enabled() is False
    monkeypatch.setenv("INVAR_ACCEL_CACHE", "1")
    assert accel_enabled() is True


def test_isolation_parity_with_and_without_accel_cache(monkeypatch):
    code = (
        "def simulation_step(buf, dt):\n"
        "    buf.data[0] = buf.data[0] + dt * (-0.5 * buf.data[0])\n"
    )
    monkeypatch.setenv("INVAR_ACCEL_CACHE", "1")
    out1 = run_isolated_kernel_smoke(code, dt=0.1)

    monkeypatch.setenv("INVAR_ACCEL_CACHE", "0")
    out0 = run_isolated_kernel_smoke(code, dt=0.1)

    assert out1["ok"] is True
    assert out0["ok"] is True
    assert out1.get("sample") == out0.get("sample")


@pytest.mark.parametrize("warm", [False, True])
def test_cabi_cache_kill_switch_bypasses_reads_and_writes(monkeypatch, tmp_path, warm):
    calls = []
    monkeypatch.setattr(cabi_bridge, "_EXPORTED_SYMBOLS_CACHE", OrderedDict())
    monkeypatch.setattr(cabi_bridge.shutil, "which", lambda name: name)
    bridge = DynamicCABIBridge(tmp_path / "cabi")
    assert bridge.workspace == tmp_path / "cabi"

    def run(cmd, **kwargs):
        calls.append(cmd[0])
        if cmd[0] == "nm":
            return subprocess.CompletedProcess(cmd, 0, stdout="0000 T execute_step\n")
        Path(cmd[-1]).touch()
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(cabi_bridge.subprocess, "run", run)
    if warm:
        monkeypatch.setenv("INVAR_ACCEL_CACHE", "1")
        assert bridge.exported_symbols(bridge.compile("kernel")) == ["execute_step"]
        assert bridge.exported_symbols(bridge.compile("kernel")) == ["execute_step"]
        assert calls == [bridge.compiler, "nm"]
    cached = dict(bridge._cache), dict(cabi_bridge._EXPORTED_SYMBOLS_CACHE)
    calls.clear()
    monkeypatch.setenv("INVAR_ACCEL_CACHE", "0")
    for _ in range(2):
        assert bridge.exported_symbols(bridge.compile("kernel")) == ["execute_step"]
    assert calls == [bridge.compiler, "nm"] * 2
    assert cached == (bridge._cache, cabi_bridge._EXPORTED_SYMBOLS_CACHE)
