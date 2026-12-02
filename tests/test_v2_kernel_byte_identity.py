"""v2 kernel byte-identity & SciIR commitment gate (Section 7.3).

Verifies that for every golden research trace (and offline Round-5/R6 fixture):
1. `nl.compile_blueprint` -> `sciir_to_research_blueprint` -> `finalize_sealed_blueprint`
   preserves `bp.sciir_commitment_blake3 == sealed.commitment`.
2. `ResearchStateMachine._execute` passes the exact bytes of `instrument_purity(bp.code_template)`
   to the execution bridge (zero reactive AST patching, zero sanitizer mutation).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, List

import pytest

from invar_agent.nl import compile_blueprint
from invar_agent.research.blueprint_parse import parse_planned_blueprint
from invar_agent.research.kernel_purity import instrument_purity
from invar_agent.research.nl_plan import _make_feasibility
from invar_agent.research.sciir_blueprint import sciir_to_research_blueprint
from invar_agent.research.sealed_plan import finalize_sealed_blueprint
from invar_agent.research.state_machine import ResearchStateMachine
from invar_agent.schemas.research import ResearchBlueprint
from tests.fixtures.nl.golden_blueprints import (
    TRACE1,
    TRACE1_PROMPT,
    TRACE2,
    TRACE2_PROMPT,
    TRACE4,
    TRACE4_PROMPT,
)

RESEARCH_TRACES = [
    ("TRACE1", TRACE1, TRACE1_PROMPT),
    ("TRACE2", TRACE2, TRACE2_PROMPT),
    ("TRACE4", TRACE4, TRACE4_PROMPT),
]


class _RecordingBridge:
    """Records exact Python/C++ kernel bytes handed to the bridge without running a compiler."""

    def __init__(self) -> None:
        self.python_sources: List[str] = []
        self.cpp_sources: List[str] = []

    def run(self, cpp_code: str, initial: List[float], dt: float, steps: int, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        self.cpp_sources.append(cpp_code)
        # Force Python path only if we want python bytes, or return synthetic finite run
        return {
            "state": list(initial),
            "trace_min": list(initial),
            "trace_max": list(initial),
            "finite": True,
            "execution_time_ms": 0.1,
            "first_nonfinite_step": -1,
        }

    def run_python(self, py_code: str, initial: List[float], dt: float, steps: int, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        self.python_sources.append(py_code)
        return {
            "state": list(initial),
            "trace_min": list(initial),
            "trace_max": list(initial),
            "finite": True,
            "execution_time_ms": 0.1,
            "first_nonfinite_step": -1,
        }

    def cleanup_scratch(self) -> None:
        pass


@pytest.mark.parametrize("name,wire,prompt", RESEARCH_TRACES)
def test_v2_kernel_byte_identity_and_commitment(tmp_path: Path, name: str, wire: Dict[str, Any], prompt: str) -> None:
    cres = compile_blueprint(wire, mode="research", user_prompt=prompt)
    assert cres.ok and cres.sealed_sciir is not None and cres.blueprint is not None, (
        f"{name} failed compile_blueprint: {cres.diagnostics}"
    )
    sealed = cres.sealed_sciir
    ibp = cres.blueprint
    feas = _make_feasibility(ibp.feasibility_verdict, ibp.problem_summary)
    bp_dict = sciir_to_research_blueprint(
        sealed,
        user_prompt=prompt,
        title=ibp.problem_summary[:120],
        question_kind=ibp.question_kind,
        horizon_override=cres.horizon_override,
        min_steps=cres.min_steps,
    )
    finalized = asyncio.run(
        finalize_sealed_blueprint(
            sealed=sealed,
            sciir_bp_dict=bp_dict,
            question=prompt,
            feasibility=feas,
            source="llm_nl_v2",
            parse_blueprint_fn=parse_planned_blueprint,
            extra_result={
                "sci_ir": sealed.ir.model_dump(mode="json"),
                "intent_blueprint_jcs": cres.blueprint_jcs,
                "nl_report": {"ok": True, "repair_rounds": 0},
                "compile_repair_count": 0,
            },
        )
    )
    assert finalized is not None and finalized.get("blueprint"), f"{name} failed finalize_sealed_blueprint"
    bp = ResearchBlueprint.model_validate(finalized["blueprint"])
    assert bp.sciir_commitment_blake3 == sealed.sciir_commitment_blake3, (
        f"{name}: sciir_commitment_blake3 mismatch ({bp.sciir_commitment_blake3} != {sealed.sciir_commitment_blake3})"
    )

    # Record exact C++ and Python bytes executed by forcing run() to fall back to run_python()
    class _PythonRecordingBridge(_RecordingBridge):
        def run(self, cpp_code: str, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            from invar_agent.runtime.cabi_bridge import KernelExecutionError

            self.cpp_sources.append(cpp_code)
            raise KernelExecutionError("no C++ compiler found")

    bridge = _PythonRecordingBridge()
    sm = ResearchStateMachine(tmp_path, bridge=bridge, verification_runner=lambda **_kw: None)
    state = asyncio.run(sm.run(bp, run_uid=f"byteid-{name}", planner_result=finalized))

    assert state.executed_module_digest is not None
    expected_py = instrument_purity(bp.code_template)
    from invar_agent.research.kernel_exec import lower_kernel

    _uast, expected_cpp = lower_kernel(expected_py)
    assert bridge.cpp_sources, f"{name}: bridge.run was not invoked"
    for observed_cpp in bridge.cpp_sources:
        assert observed_cpp == expected_cpp, f"{name}: C++ kernel bytes mutated before execution!"
    if bridge.python_sources:
        for observed_py in bridge.python_sources:
            assert observed_py == expected_py, f"{name}: Python kernel bytes mutated before execution!"
    assert bp.code_template == state.blueprint.unified_module_code
