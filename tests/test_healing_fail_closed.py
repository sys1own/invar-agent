"""Pillar 5 fail-closed arithmetic tests covering H1-H8 and Hypothesis properties."""
from __future__ import annotations

import ast
import math
from pathlib import Path

from hypothesis import given, settings, strategies as st
import numpy as np
import pytest

from invar_agent.builder.error_taxonomy import TIER2_CODES, BuildFault, ErrorTier, classify_error
from invar_agent.builder.healing_controller import HealingController, _sanitize_builder_module
from test_builder_healing_breaker import port_for
from test_builder_state_machine import NoLLM, make_graph, make_ir


def test_h1_leaf_supplied_clamping_invar_sdiv_rejected() -> None:
    bad = (
        "def _invar_sdiv(a, b):\n"
        "    return a / (b if abs(b) > 1e-30 else 1e-30)\n"
        "def simulation_step(x, k):\n"
        "    return {'x': x / k}\n"
    )
    with pytest.raises(BuildFault) as caught:
        HealingController(NoLLM()).tier0(bad)
    assert caught.value.code == "PY_DOMAIN_ARITHMETIC_GUARD"


def test_h2_leaf_supplied_clamping_safe_sqrt_and_aliases_rejected() -> None:
    cases = [
        "import math\ndef safe_sqrt(x):\n    return 0.0 if x < 0 else math.sqrt(x)\ndef f(x):\n    return math.sqrt(x)\n",
        "import math\ndef safe_log(x):\n    return 0.0\ndef f(x):\n    return math.log(x)\n",
        "def smooth_clamp(x, lo, hi):\n    return min(hi, max(lo, x))\n",
        "_invar_sdiv = lambda a, b: 1.0\ndef f(a, b):\n    return a / b\n",
        "from math import sqrt as safe_sqrt\ndef f(x):\n    return x\n",
        "def _invar_original_simulation_step(x, k):\n    return {'x': 1}\n",
    ]
    for src in cases:
        with pytest.raises(BuildFault) as caught:
            _sanitize_builder_module(src)
        assert caught.value.code == "PY_DOMAIN_ARITHMETIC_GUARD"


def test_h3_augassign_div_rewritten_with_single_eval_for_subscript_and_attribute() -> None:
    src = (
        "class Box:\n"
        "    def __init__(self, v):\n"
        "        self.v = v\n"
        "def aug_name(x, d):\n"
        "    x /= d\n"
        "    return x\n"
        "def aug_sub(arr, idx_log, d):\n"
        "    def next_idx():\n"
        "        idx_log.append(1)\n"
        "        return 0\n"
        "    arr[next_idx()] /= d\n"
        "    return arr[0]\n"
        "def aug_attr(box_log, box, d):\n"
        "    def get_box():\n"
        "        box_log.append(1)\n"
        "        return box\n"
        "    get_box().v /= d\n"
        "    return box.v\n"
    )
    out = _sanitize_builder_module(src)
    ns: dict = {}
    exec(compile(out, "h3.py", "exec"), ns)
    assert ns["aug_name"](6.0, 2.0) == 3.0
    with pytest.raises(ValueError, match="DOMAIN_ERROR"):
        ns["aug_name"](6.0, 0.0)

    idx_log: list[int] = []
    arr = [10.0]
    assert ns["aug_sub"](arr, idx_log, 2.0) == 5.0
    assert len(idx_log) == 1
    with pytest.raises(ValueError, match="DOMAIN_ERROR"):
        ns["aug_sub"]([10.0], [], 0.0)

    box_log: list[int] = []
    b = ns["Box"](8.0)
    assert ns["aug_attr"](box_log, b, 4.0) == 2.0
    assert len(box_log) == 1
    with pytest.raises(ValueError, match="DOMAIN_ERROR"):
        ns["aug_attr"]([], ns["Box"](8.0), 0.0)


def test_h4_numpy_float32_complex_and_path_operands() -> None:
    out = _sanitize_builder_module(
        "from pathlib import Path\n"
        "def div_op(a, b):\n"
        "    return a / b\n"
        "def join_p():\n"
        "    return Path('a') / 'b'\n"
    )
    ns: dict = {}
    exec(compile(out, "h4.py", "exec"), ns)
    with pytest.raises(ValueError, match="DOMAIN_ERROR"):
        ns["div_op"](np.float32(1.0), np.float32(0.0))
    with pytest.raises(ValueError, match="DOMAIN_ERROR"):
        ns["div_op"](complex(1.0, 2.0), complex(0.0, 0.0))
    with pytest.raises(ValueError, match="DOMAIN_ERROR"):
        ns["div_op"](np.array([1.0, 2.0]), np.array([1.0, 0.0]))
    assert ns["div_op"](np.float32(6.0), np.float32(2.0)) == pytest.approx(3.0)
    assert ns["join_p"]() == Path("a") / "b"


def test_h5_sanitizer_failure_fails_closed(monkeypatch) -> None:
    monkeypatch.setattr(
        "invar_agent.builder.healing_controller._ensure_nonempty_blocks",
        lambda _tree: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with pytest.raises(BuildFault) as caught:
        _sanitize_builder_module("def f(a, b):\n    return a / b\n")
    assert caught.value.code == "PY_DOMAIN_ARITHMETIC_GUARD"


def test_h6_smooth_clamp_removed_and_idempotence_preserved() -> None:
    src = "import math\ndef f(x, y):\n    return math.sqrt(x) / y\n"
    once = _sanitize_builder_module(src)
    twice = _sanitize_builder_module(once)
    assert ast.dump(ast.parse(once)) == ast.dump(ast.parse(twice))
    assert "smooth_clamp" not in once
    assert "numbers" in once and "cmath" in once


def test_h7_bound_clamp_violation_never_clamps_and_routes_to_tier2() -> None:
    assert "BOUND_CLAMP_VIOLATION" in TIER2_CODES
    code, tier = classify_error(BuildFault("BOUND_CLAMP_VIOLATION", "out of range"), "llm_extension_slot")
    assert code == "BOUND_CLAMP_VIOLATION" and tier == ErrorTier.TIER2_BOUNDED_LLM
    port = port_for(make_graph(make_ir()))
    with pytest.raises(BuildFault, match="never clamped"):
        HealingController(NoLLM()).tier1(
            "def simulation_step(x, k):\n    return {'x': -1.0}\n",
            port,
            error_code="BOUND_CLAMP_VIOLATION",
        )


def test_h8_safe_exp_allows_harmless_underflow_and_rejects_overflow() -> None:
    out = _sanitize_builder_module("import math\ndef f(x):\n    return math.exp(x)\n")
    ns: dict = {}
    exec(compile(out, "h8.py", "exec"), ns)
    assert ns["f"](-1000.0) == 0.0
    assert ns["f"](-750.0) == 0.0
    with pytest.raises(ValueError, match="DOMAIN_ERROR"):
        ns["f"](710.0)
    with pytest.raises(ValueError, match="DOMAIN_ERROR"):
        ns["f"](float("nan"))


@settings(derandomize=True, max_examples=40)
@given(
    num=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
    neg_arg=st.floats(min_value=-1e6, max_value=-1e-9, allow_nan=False, allow_infinity=False),
    big_exp=st.floats(min_value=710.0, max_value=1e4, allow_nan=False, allow_infinity=False),
)
def test_property_singular_expressions_never_return_finite_clamped_value(
    num: float, neg_arg: float, big_exp: float
) -> None:
    out = _sanitize_builder_module(
        "import math\n"
        "def f_div(a, b):\n    return a / b\n"
        "def f_sqrt(x):\n    return math.sqrt(x)\n"
        "def f_log(x):\n    return math.log(x)\n"
        "def f_exp(x):\n    return math.exp(x)\n"
    )
    ns: dict = {}
    exec(compile(out, "prop.py", "exec"), ns)
    for fn, args in (
        ("f_div", (num, 0.0)),
        ("f_sqrt", (neg_arg,)),
        ("f_log", (neg_arg,)),
        ("f_log", (0.0,)),
        ("f_exp", (big_exp,)),
        ("f_exp", (float("inf"),)),
    ):
        with pytest.raises(ValueError, match="DOMAIN_ERROR"):
            val = ns[fn](*args)
            assert not math.isfinite(val)
