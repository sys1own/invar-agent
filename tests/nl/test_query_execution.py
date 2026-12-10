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
from invar_agent.research.epistemic import validate_certificate_artifacts
from invar_agent.research.meaningfulness import meaningfulness_gates, verify_certificate_receipt
from invar_agent.research.nl_plan import plan_with_nl_frontend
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
    assert not {"boundary"} & certificate.model_dump().keys() and state.ihcg.search is None  # old receipts keep verifying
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


def _search_document(condition: str, quote: str, op: str, target: str, kind: str = "min_satisfying"):
    return _document(
        [claim("q1", "REQUESTED_QUANTITY", condition, quote, "boundary_threshold")], [_functional("z_q", op, target)],
        [{"id": "an_1", "kind": kind, "states": [], "parameter": "r", "output": "z_q"}],
    )


def test_a_requested_threshold_search_seals_a_certified_bracket(tmp_path: Path) -> None:
    prompt = _PREAMBLE + "Find the smallest r such that z_q is at most 1."
    document = _search_document("z_q <= 1", "the smallest r such that z_q is at most 1", "final", "z")
    state = _run(prompt, document, tmp_path)
    assert state.status == state.epistemic_verdict == "COMPUTED_NO_CLAIM", state.reason_code
    certificate = state.meaningfulness_certificate
    quantities = {q.name: q for q in certificate.quantities}
    truth = math.log(6.0) / 9.0
    bracket = quantities["min r"]
    assert bracket.method == "VALIDATED_BOUNDARY" and bracket.lo <= truth <= bracket.hi and bracket.hi - bracket.lo < 2e-6
    assert quantities["z_q"].method == "VALIDATED_FLOW"  # the nominal value of the searched output is reported too
    record = certificate.boundary
    assert record["status"] == "BOUNDARY_CERTIFIED" and record["bracket"] == [bracket.lo, bracket.hi]
    assert record["excluded"]["from"] == 0.1 and record["excluded"]["to"] == bracket.lo and record["excluded"]["boxes"] > 0
    assert state.ihcg.search["level_set"]["threshold"] == 1.0
    assert verify_computation_certificate(certificate)
    assert not verify_computation_certificate(certificate.model_copy(update={"boundary": {**record, "bracket": [0.0, 1.0]}}))
    assert "The smallest such `r` lies in" in state.report and "Proven free of satisfying values" in state.report


def test_a_search_survives_a_nominal_value_that_does_not_exist(tmp_path: Path) -> None:
    prompt = _PREAMBLE + "Find the smallest r such that z_q is at most 5, the time z falls below 0.1."
    quote = "the smallest r such that z_q is at most 5"
    state = _run(prompt, _search_document("z_q <= 5", quote, "first_time", "z < 0.1"), tmp_path)
    assert state.status == "COMPUTED_NO_CLAIM", state.reason_code
    [bracket] = state.meaningfulness_certificate.quantities
    assert bracket.lo <= math.log(60.0) / 5.0 <= bracket.hi
    assert state.meaningfulness_certificate.fidelity_audits["z_q"]["unreported"] == "EVENT_NOT_REACHED_IN_HORIZON"


def test_an_unattainable_condition_is_reported_as_proven_absent(tmp_path: Path) -> None:
    prompt = _PREAMBLE + "Find the largest r such that z_q is at least 7."
    document = _search_document("z_q >= 7", "the largest r such that z_q is at least 7", "final", "z", "max_satisfying")
    state = _run(prompt, document, tmp_path)
    assert state.status == "COMPUTED_NO_CLAIM", state.reason_code
    assert state.meaningfulness_certificate.boundary["status"] == "NOT_SATISFIABLE_IN_RANGE"
    assert "Proven: no `r` in the declared range meets the condition." in state.report


def test_a_run_with_a_claim_also_runs_its_search_without_touching_the_verdict(tmp_path: Path) -> None:
    prompt = _PREAMBLE + "Verify that z stays above 7 for every r. Also find the smallest r such that z_q is at most 1."
    document = _document(
        [claim("c1", "HYPOTHESIS_CLAIM", "z > 7", "z stays above 7 for every r", "forall_domain", "always", "1"),
         claim("q1", "REQUESTED_QUANTITY", "z_q <= 1", "find the smallest r such that z_q is at most 1", "boundary_threshold")],
        [_functional("z_q", "final", "z")],
        [{"id": "an_1", "kind": "min_satisfying", "states": [], "parameter": "r", "output": "z_q"}], kind="MIXED",
    )
    state = _run(prompt, document, tmp_path)
    assert state.status == "VERIFIED_FALSIFICATION", state.reason_code
    certificate = state.meaningfulness_certificate
    record = certificate.computed_evidence["boundary"]
    assert record["status"] == "BOUNDARY_CERTIFIED" and record["bracket"][0] <= math.log(6.0) / 9.0 <= record["bracket"][1]
    assert verify_certificate_receipt(certificate) and all(meaningfulness_gates(certificate).values())
    assert not verify_certificate_receipt(certificate.model_copy(update={"computed_evidence": None}))
    assert "computed evidence beside the verdict" in state.report
    replayed = validate_certificate_artifacts(
        certificate.model_dump(mode="json"), state.blueprint.unified_module_code, state.blueprint.model_dump(mode="json"))
    assert replayed.computed_evidence == certificate.computed_evidence  # the sealed search is part of the replayed graph
    sealed = state.ihcg.model_copy(update={"search": None})
    with pytest.raises(ValueError, match="IHCG_SEAL_MISMATCH"):
        sealed.assert_sealed()


@pytest.mark.serial
def test_a_false_claim_on_an_event_time_is_falsified_where_the_event_comes_late(tmp_path: Path) -> None:
    quote = "the event time t_hit of z reaching 2 is less than 3 s"
    document = _document(
        [claim("c1", "HYPOTHESIS_CLAIM", "t_hit < 3", quote, "forall_domain", "none", "s")],
        [_functional("t_hit", "first_time", "z < 2")], kind="UNIVERSAL",
    )
    state = _run(_PREAMBLE + f"Claim: {quote}.", document, tmp_path)
    assert state.status == "VERIFIED_FALSIFICATION", (state.reason_code, state.meaningfulness_certificate.failure_reason)
    certificate = state.meaningfulness_certificate
    rate = certificate.falsification_certificate.counterexample_theta["r"]
    assert 3.0 < math.log(3.0) / rate <= 9.0  # the event happens at the witness, after the deadline
    assert state.ihcg.queries["t_hit"]["op"] == "first_time"
    assert all(meaningfulness_gates(certificate).values()) and verify_certificate_receipt(certificate)


def test_a_claim_on_the_period_of_a_signal_with_no_cycle_is_refused_with_its_reason(tmp_path: Path) -> None:
    quote = "the period of z is less than 3 s"
    document = _document(
        [claim("c1", "HYPOTHESIS_CLAIM", "z_period < 3", quote, "forall_domain", "none", "s")],
        [_functional("z_period", "period", "z")], kind="UNIVERSAL",
    )
    state = _run(_PREAMBLE + f"Claim: {quote}.", document, tmp_path)  # a draining level never completes a cycle
    assert state.status == "INCONCLUSIVE_UNVERIFIED" and state.reason_code == "PERIOD_NOT_ESTABLISHED"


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


def test_ensemble_statistics_of_a_stochastic_model_are_estimates_with_error_bounds(tmp_path: Path) -> None:
    prompt = ("A stock price follows geometric Brownian motion with drift 0.07 and volatility 0.2 per year, starting at 100. "
              "What is the expected price after one year, and what is the probability that it ends below 95?")
    document = doc(
        "COMPUTE", "ECON_COMPLEX", "GBM terminal price.",
        [sym("t", "independent", "yr", "0", "0", "1"), sym("S", "state", "1", "100"),
         sym("mu", "constant", "1/yr", "0.07"), sym("sigma", "constant", "1/(yr^0.5)", "0.2")],
        [eq("eq_S", "discrete_recurrence", "S[n+1]", "S[n] + mu * S[n] * dt + sigma * S[n] * dW")],
        items=[claim("q1", "REQUESTED_QUANTITY", "E_S", "expected price after one year"),
               claim("q2", "REQUESTED_QUANTITY", "P_low", "probability that it ends below 95")],
        functionals=[_functional("E_S", "final", "mean(S)"), _functional("P_low", "final", "prob(S < 95)")],
        ledger=[], indep="t", lo="0", hi="1",
    )
    state = _run(prompt, document, tmp_path)
    assert state.epistemic_verdict == "COMPUTED_NO_CLAIM"
    found = {q.name: q for q in state.meaningfulness_certificate.quantities}
    assert {q.method for q in found.values()} == {"MC_EMPIRICAL_BERNSTEIN"}  # a statistic is never labelled a proof
    exact_mean, exact_prob = 100.0 * math.exp(0.07), 0.3061  # lognormal: P(S_1 < 95) = Phi((ln 0.95 - 0.05) / 0.2)
    assert found["E_S"].lo <= exact_mean <= found["E_S"].hi and found["E_S"].epsilon_total > 0
    assert found["P_low"].lo <= exact_prob <= found["P_low"].hi and 0.0 <= found["P_low"].lo
    assert "not bounded" in found["E_S"].expression
    assert "dt_step=0.00390625" in found["E_S"].expression  # 256 steps over the year, not one


def test_an_event_that_already_holds_at_the_start_is_not_reported_as_a_time_of_zero(tmp_path: Path) -> None:
    prompt = _PREAMBLE + "Report when z equals 6."
    document = _document(
        [claim("q1", "REQUESTED_QUANTITY", "t_hit", "when z equals 6")], [_functional("t_hit", "first_time", "z == 6")],
    )
    state = _run(prompt, document, tmp_path)
    assert state.status == "INCONCLUSIVE_UNVERIFIED" and state.reason_code == "EVENT_HOLDS_AT_START"


def test_a_recurrence_that_never_uses_the_step_is_run_for_exactly_its_horizon(tmp_path: Path) -> None:
    prompt = "A symmetric random walk takes 200 steps of plus or minus one. What is the probability that the final position lies between -10 and 10?"
    document = doc(
        "COMPUTE", "ECON_COMPLEX", "Random walk.",
        [sym("n", "independent", "1", "0", "0", "200"), sym("S", "state", "1", "0")],
        [eq("eq_S", "discrete_recurrence", "S[n+1]", "S[n] + 2 * step(0.5 - rand_uniform01(seed, n)) - 1")],
        items=[claim("q1", "REQUESTED_QUANTITY", "P_in", "probability that the final position lies between -10 and 10")],
        functionals=[_functional("P_in", "final", "prob(abs(S) <= 10)")], ledger=[], indep="n", lo="0", hi="200",
    )
    state = _run(prompt, document, tmp_path)
    (found,) = state.meaningfulness_certificate.quantities
    assert found.lo <= 0.5633 <= found.hi  # P(|S_200| <= 10) for a simple random walk; 256 steps would give about 0.47


def test_a_single_sampled_path_is_not_reported_as_a_result(tmp_path: Path) -> None:
    prompt = "A walk S[n+1] = S[n] + 2 * step(0.5 - rand_uniform01(seed, n)) - 1 starts at 0 and takes 20 steps. What is the final position?"
    document = doc(
        "COMPUTE", "ECON_COMPLEX", "Random walk.",
        [sym("n", "independent", "1", "0", "0", "20"), sym("S", "state", "1", "0")],
        [eq("eq_S", "discrete_recurrence", "S[n+1]", "S[n] + 2 * step(0.5 - rand_uniform01(seed, n)) - 1")],
        items=[claim("q1", "REQUESTED_QUANTITY", "S_end", "the final position")],
        functionals=[_functional("S_end", "final", "S")], ledger=[], indep="n", lo="0", hi="20",
    )
    state = _run(prompt, document, tmp_path)
    assert state.status == "INCONCLUSIVE_UNVERIFIED" and state.reason_code == "SAMPLED_MODEL_NEEDS_ENSEMBLE_STATISTIC"
