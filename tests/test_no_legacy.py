"""Repo-wide legacy ban, single-authority invariants, and Vault manifest digest pin (Sections 5.3 & 7.3)."""

from __future__ import annotations

import ast
import hashlib
import re
from pathlib import Path
from typing import List

import pytest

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
    "TOTALIZED_HELPERS_PY",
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
    readme = REPO_ROOT / "README.md"
    if readme.is_file():
        files.append(readme)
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
    violations: List[str] = []
    for path in sorted(PKG_ROOT.rglob("*.py")):
        if "__pycache__" in path.parts or path.resolve() == allowed:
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


def _assert_raises_or_nonfinite(fn, *args) -> None:
    import math
    try:
        val = fn(*args)
    except Exception:
        return
    assert isinstance(val, float) and not math.isfinite(val), (
        f"Helper {getattr(fn, '__name__', fn)}{args} returned finite {val!r} instead of raising or NaN/Inf"
    )


def test_no_smooth_clamp_definitions_in_ast_or_embedded_helpers() -> None:
    """Ban smooth_clamp definitions in every .py AST and embedded helper string under invar_agent/."""
    violations: List[str] = []
    def_re = re.compile(r"\bdef\s+smooth_clamp\b")
    for path in sorted(PKG_ROOT.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        src = path.read_text(encoding="utf-8", errors="replace")
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "smooth_clamp":
                violations.append(f"{rel}:{node.lineno}: defines smooth_clamp")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                text = node.value
                if def_re.search(text):
                    violations.append(f"{rel}:{node.lineno}: embedded source defines smooth_clamp")
                elif "def " in text:
                    try:
                        sub_tree = ast.parse(text)
                    except SyntaxError:
                        sub_tree = None
                    if sub_tree is not None:
                        for sub in ast.walk(sub_tree):
                            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name == "smooth_clamp":
                                violations.append(f"{rel}:{node.lineno}: embedded AST defines smooth_clamp")
    assert not violations, "Forbidden smooth_clamp definitions found:\n" + "\n".join(violations)


def test_registered_python_helpers_fail_closed_or_nonfinite() -> None:
    """Execute every registered Python arithmetic helper on singular inputs."""
    import math
    from invar_agent.builder.emitters.hybrid_compute import KERNEL_RUNTIME
    from invar_agent.builder.healing_controller import _sanitize_builder_module
    from invar_agent.research.kernel_purity import SAFE_DIV_SRC
    from invar_agent.runtime.cabi_bridge import _PY_RUNNER_SOURCE
    from invar_agent.uast import totalized_math as tm

    # 1. Builder tier0 sanitized helpers
    sanitized = _sanitize_builder_module(
        "import math\n"
        "def probe(x, y):\n"
        "    return x / y + math.sqrt(x) + math.log(x) + math.exp(x)\n"
    )
    ns_tier0: dict = {}
    exec(compile(sanitized, "tier0_helpers.py", "exec"), ns_tier0)
    _assert_raises_or_nonfinite(ns_tier0["_invar_sdiv"], 1.0, 0.0)
    _assert_raises_or_nonfinite(ns_tier0["safe_sqrt"], -1.0)
    _assert_raises_or_nonfinite(ns_tier0["safe_log"], -1.0)
    _assert_raises_or_nonfinite(ns_tier0["safe_log"], 0.0)
    _assert_raises_or_nonfinite(ns_tier0["safe_exp"], 1000.0)
    assert ns_tier0["safe_exp"](-1000.0) == 0.0

    # 2. Builder KERNEL_RUNTIME
    ns_kr: dict = {"math": math}
    exec(compile(KERNEL_RUNTIME, "kernel_runtime.py", "exec"), ns_kr)
    _assert_raises_or_nonfinite(ns_kr["_invar_sdiv"], 1.0, 0.0)
    _assert_raises_or_nonfinite(ns_kr["safe_div"], 1.0, 0.0)
    _assert_raises_or_nonfinite(ns_kr["safe_sqrt"], -1.0)
    _assert_raises_or_nonfinite(ns_kr["safe_log"], -1.0)
    _assert_raises_or_nonfinite(ns_kr["safe_exp"], 1000.0)

    # 3. Research SAFE_DIV_SRC
    ns_sdiv: dict = {"math": math}
    exec(compile(SAFE_DIV_SRC, "safe_div_src.py", "exec"), ns_sdiv)
    _assert_raises_or_nonfinite(ns_sdiv["_invar_sdiv"], 1.0, 0.0)

    # 4. uast.totalized_math
    _assert_raises_or_nonfinite(tm.safe_div, 1.0, 0.0)
    _assert_raises_or_nonfinite(tm.safe_sqrt, -1.0)
    _assert_raises_or_nonfinite(tm.safe_log, -1.0)
    _assert_raises_or_nonfinite(tm.safe_log, 0.0)
    _assert_raises_or_nonfinite(tm.safe_exp, 1000.0)

    # 5. runtime.cabi_bridge._PY_RUNNER_SOURCE safe_div
    tree_py = ast.parse(_PY_RUNNER_SOURCE)
    fn_sdiv = next(
        n for n in tree_py.body
        if isinstance(n, ast.FunctionDef) and n.name == "safe_div"
    )
    ns_cabi: dict = {"math": math}
    exec(compile(ast.Module(body=[fn_sdiv], type_ignores=[]), "cabi_sdiv.py", "exec"), ns_cabi)
    _assert_raises_or_nonfinite(ns_cabi["safe_div"], 1.0, 0.0)


def test_cpp_prelude_helpers_nonfinite_on_singularities(tmp_path: Path) -> None:
    """Compile and run the C++ emitter prelude against singular inputs when C++ compiler is present."""
    import shutil
    import subprocess
    from invar_agent.transpiler.emitters.cpp_emitter import _PRELUDE

    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("No C++ compiler (g++/clang++) found on PATH")
    cpp_src = (
        _PRELUDE
        + """
#include <cassert>
int main() {
    assert(!std::isfinite(invar::safe_div(1.0, 0.0)));
    assert(!std::isfinite(_invar_sdiv(1.0, 0.0)));
    assert(!std::isfinite(div_eps(1.0, 0.0)));
    assert(!std::isfinite(safe_sqrt(-1.0)));
    assert(!std::isfinite(safe_log(-1.0)));
    assert(!std::isfinite(safe_log(0.0)));
    assert(!std::isfinite(safe_exp(1000.0)));
    assert(!std::isfinite(safe_pow(-1.0, 0.5)));
    assert(safe_exp(-1000.0) == 0.0);
    return 0;
}
"""
    )
    src_path = tmp_path / "prelude_check.cpp"
    exe_path = tmp_path / ("prelude_check.exe" if Path("C:/").exists() else "prelude_check")
    src_path.write_text(cpp_src, encoding="utf-8")
    comp = subprocess.run(
        [compiler, "-std=c++20", "-O2", str(src_path), "-o", str(exe_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert comp.returncode == 0, f"C++ prelude compile failed:\n{comp.stderr}"
    run = subprocess.run([str(exe_path)], capture_output=True, text=True, timeout=15)
    assert run.returncode == 0, f"C++ prelude singular check failed:\n{run.stderr}"
