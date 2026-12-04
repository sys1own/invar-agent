"""Offline end-to-end execution of trajectory queries and level-set requests (mock model)."""
from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import Any

import pytest

from invar_agent.llm.structured import StructuredResult
from invar_agent.research.claims import verify_computation_certificate
from invar_agent.research.nl_plan import plan_with_nl_frontend
from invar_agent.research.plan_errors import FormalizationError
from invar_agent.research.state_machine import ResearchStateMachine
from invar_agent.schemas.research import ResearchBlueprint
from tests.fixtures.nl.golden_blueprints import asm, claim, doc, eq, sym

_PREAMBLE = "A reservoir level z starts at 6 and drains at relative rate r per second for 9 s, r from 0.1 to 1. "


def _document(items, functionals, analyses=(), kind="COMPUTE"):
    out = doc(
        kind, "ENGINEERING_CTRL", "Draining reservoir.",
        [sym("t", "independent", "s", "0"), sym("z", "state", "1", "6", "0", "12"),
         sym("r", "parameter", "1/s", "0.4", "0.1", "1")],
        [eq("eq_z", "ode", "d(z)/dt", "-r*z")],
        items=items, functionals=functionals, ledger=[asm("a1", "r", "nominal rate", "prompt")],
        indep="t", lo="0", hi="9",
    )
    out["analyses"] = list(analyses)
    return out


def _functional(name: str, op: str, target: str) -> dict[str, str]:
    return {"id": name, "op": op, "target": target, "window_low": "", "window_high": ""}


def _run(prompt: str, document: dict[str, Any], workspace: Path):
    async def caller(stage, messages, schema):
        if stage == "nl_stage1":
            return StructuredResult(ok=True, raw_text="derivation")
        return StructuredResult(ok=True, raw_text=json.dumps(document), parsed=document)

    async def go():
        planned = await plan_with_nl_frontend(prompt, nl_caller=caller)
        machine = ResearchStateMachine(workspace / "scratch", workspace_root=workspace, nl_caller=caller)
        return await machine.run(ResearchBlueprint.model_validate(planned["blueprint"]), planner_result=planned)

    return asyncio.run(go())


def test_requested_queries_are_computed_with_containing_bounds(tmp_path: Path) -> None:
    prompt = _PREAMBLE + "Report when z reaches the level 2 and the integral of z."
    document = _document(
        [claim("q1", "REQUESTED_QUANTITY", "t_hit", "when z reaches the level 2")],
        [_functional("t_hit", "first_time", "z < 2"), _functional("area", "integral", "z")],
    )
    state = _run(prompt, document, tmp_path)
    assert state.status == "COMPUTED_NO_CLAIM", state.reason_code
    certificate = state.meaningfulness_certificate
    quantities = {q.name: q for q in certificate.quantities}
    for name, truth in (("t_hit", math.log(3.0) / 0.4), ("area", 15.0 * (1.0 - math.exp(-3.6)))):
        assert quantities[name].method == "VALIDATED_FLOW"
        assert quantities[name].lo - 1e-13 <= truth <= quantities[name].hi + 1e-13  # `truth` itself is rounded
        assert quantities[name].epsilon_total < 1e-9
        assert certificate.fidelity_audits[name]["status"] == "ENCLOSED"
    assert verify_computation_certificate(certificate)
    assert "t_hit" in state.report and "VALIDATED_FLOW" in state.report
    assert "grid-refinement estimate" not in state.report


def test_a_query_the_engine_declines_is_reported_as_a_labelled_estimate(tmp_path: Path) -> None:
    prompt = _PREAMBLE + "Report the integral of z."
    document = _document(
        [claim("q1", "REQUESTED_QUANTITY", "area", "the integral of z")], [_functional("area", "integral", "z")],
    )
    document["equations"][0]["rhs"] = "-r*abs(z)"
    state = _run(prompt, document, tmp_path)
    assert state.status == "COMPUTED_NO_CLAIM", state.reason_code
    [area] = state.meaningfulness_certificate.quantities
    assert area.method == "TRAJECTORY_FUNCTIONAL" and area.lo <= 15.0 * (1.0 - math.exp(-3.6)) <= area.hi
    assert state.meaningfulness_certificate.fidelity_audits["area"]["status"] == "ENCLOSURE_UNSUPPORTED_OPERATOR"
    assert "`area` is a grid-refinement estimate, not an enclosure: `ENCLOSURE_UNSUPPORTED_OPERATOR`" in state.report


def test_query_only_thresholds_units_and_peaks_of_observables(tmp_path: Path) -> None:
    prompt = _PREAMBLE + (
        "The level is in mg/L. Report when z falls below the alarm level 2000 ug/L, "
        "the peak of w = 3*z and the integral of z."
    )
    document = _document(
        [claim("q1", "REQUESTED_QUANTITY", "t_hit", "when z falls below the alarm level 2000 ug/L")],
        [_functional("t_hit", "first_time", "z < alarm"), _functional("top", "max", "w"), _functional("area", "integral", "z")],
    )
    document["symbols"][1]["unit"] = "mg/L"
    document["symbols"] += [sym("alarm", "parameter", "ug/L", "2000"), sym("w", "output_metric", "mg/L", "")]
    document["equations"].append(eq("eq_w", "algebraic_explicit", "w", "3*z"))
    state = _run(prompt, document, tmp_path)
    assert state.status == "COMPUTED_NO_CLAIM", state.reason_code
    quantities = {q.name: q for q in state.meaningfulness_certificate.quantities}
    truths = {"t_hit": math.log(3.0) / 0.4, "top": 18.0, "area": 15.0 * (1.0 - math.exp(-3.6))}
    for name, truth in truths.items():
        assert quantities[name].method == "VALIDATED_FLOW", (name, state.meaningfulness_certificate.fidelity_audits)
        assert quantities[name].lo - 1e-13 <= truth <= quantities[name].hi + 1e-13, (name, quantities[name])
        assert quantities[name].epsilon_total < 1e-9
    assert (quantities["t_hit"].unit, quantities["top"].unit, quantities["area"].unit) == ("s", "mg/L", "(mg/L)*(s)")


def test_an_asserted_threshold_is_not_absorbed_by_an_event_query() -> None:
    from invar_agent.nl import compile_blueprint

    prompt = _PREAMBLE + "Verify that when r is nominal z stays above 1."
    document = _document(
        [claim("q1", "REQUESTED_QUANTITY", "t_hit", "when r is nominal z stays above 1")],
        [_functional("t_hit", "first_time", "z < 1")],
    )
    compiled = compile_blueprint(document, mode="research", user_prompt=prompt)
    assert "E_GAMED_CLAIM_DEMOTION" in [d.error_code for d in compiled.diagnostics]


def test_unreached_event_ends_unverified_without_a_number(tmp_path: Path) -> None:
    prompt = _PREAMBLE + "Report when z reaches the level 11."
    document = _document(
        [claim("q1", "REQUESTED_QUANTITY", "t_hit", "when z reaches the level 11")],
        [_functional("t_hit", "first_time", "z > 11")],
    )
    state = _run(prompt, document, tmp_path)
    assert state.status == "INCONCLUSIVE_UNVERIFIED"
    assert state.reason_code == "EVENT_NOT_REACHED_IN_HORIZON"
    assert "Proven" in state.meaningfulness_certificate.failure_reason


@pytest.mark.serial  # ~50 s of subprocess solves alone; exceeds the 120 s per-test timeout under xdist load
def test_level_set_reports_a_containing_bracket_but_never_certifies(tmp_path: Path) -> None:
    prompt = _PREAMBLE + "Find the smallest r such that z_end is at most 1."
    document = _document(
        [claim("q1", "REQUESTED_QUANTITY", "z_end <= 1", "the smallest r such that z_end is at most 1", "boundary_threshold")],
        [_functional("z_end", "final", "z")],
        [{"id": "an_1", "kind": "min_satisfying", "states": [], "parameter": "r", "output": "z_end"}],
    )
    state = _run(prompt, document, tmp_path)
    assert state.status == "INCONCLUSIVE_UNVERIFIED"
    assert state.reason_code == "BOUNDARY_BRACKET_NOT_CERTIFIED"
    found = state.meaningfulness_certificate.diagnostics["level_set"]
    assert found["p_lo"] <= math.log(6.0) / 9.0 <= found["p_hi"]
    assert found["certified_verdict"] is False


def test_claim_on_a_query_output_is_refused_with_a_typed_code(tmp_path: Path) -> None:
    quote = "the event time t_hit of z reaching 2 is less than 3 s"
    document = _document(
        [claim("c1", "HYPOTHESIS_CLAIM", "t_hit < 3", quote, "forall_domain", "none", "s")],
        [_functional("t_hit", "first_time", "z < 2")], kind="UNIVERSAL",
    )
    with pytest.raises(FormalizationError) as error:
        _run(_PREAMBLE + f"Claim: {quote}.", document, tmp_path)
    assert "QUERY_CLAIM_NOT_CERTIFIABLE" in json.dumps(error.value.__dict__, default=str)


def test_builder_import_refuses_to_drop_queries_silently() -> None:
    from invar_agent.builder.ingestion.equation_lowerer import FormalGateError
    from invar_agent.builder.ingestion.schemas import CanonicalResearchIR
    from invar_agent.nl import compile_blueprint

    prompt = _PREAMBLE + "Report the integral of z."
    document = _document(
        [claim("q1", "REQUESTED_QUANTITY", "area", "the integral of z")], [_functional("area", "integral", "z")],
    )
    compiled = compile_blueprint(document, mode="research", user_prompt=prompt)
    assert compiled.ok and compiled.sealed_sciir is not None, compiled.diagnostics
    with pytest.raises(FormalGateError, match="trajectory queries"):
        CanonicalResearchIR.from_sci_ir(compiled.sealed_sciir)
