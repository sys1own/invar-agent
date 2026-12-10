"""A formalization the compiler rejects is restarted from the request, not patched forever; a failure the request causes is not."""
from __future__ import annotations

import asyncio
import copy
import json

import pytest

from invar_agent.llm.structured import StructuredResult
from invar_agent.research.nl_plan import plan_with_nl_frontend
from invar_agent.research.plan_errors import FormalizationError
from tests.nl.test_claim_cover import _rotation


def _caller(documents: list[dict], seen: list[str]):
    """Stage 2 hands out the next document per formalization; every other stage answers with the current one."""
    state = {"i": -1}

    async def call(stage, messages, schema):
        seen.append(stage)
        if stage == "nl_stage1":
            state["i"] += 1
            if state["i"] and "Independent attempt" not in messages[-1]["content"]:
                raise AssertionError("a restart must tell the model it is an independent attempt")
            return StructuredResult(ok=True, raw_text="derivation")
        document = documents[min(state["i"], len(documents) - 1)]
        return StructuredResult(ok=True, raw_text=json.dumps(document), parsed=document)

    return call


def _broken(document: dict) -> dict:
    bad = copy.deepcopy(document)
    bad["equations"][0]["rhs"] = "w*y_undeclared"  # a symbol no declaration defines
    return bad


def test_a_formalization_that_does_not_compile_is_restarted_and_the_second_draft_is_used() -> None:
    prompt, good = _rotation("the final x_q is below 0.5", "x_q < 0.5", ranged=False)
    seen: list[str] = []
    result = asyncio.run(plan_with_nl_frontend(prompt, nl_caller=_caller([_broken(good), good], seen)))
    assert result["nl_report"]["formalizations"] == 2
    assert seen.count("nl_stage1") == 2 and result["blueprint"] is not None


def test_a_request_that_never_compiles_stops_after_the_budget_and_says_how_many_drafts_failed() -> None:
    prompt, good = _rotation("the final x_q is below 0.5", "x_q < 0.5", ranged=False)
    seen: list[str] = []
    with pytest.raises(FormalizationError, match="after 3 independent formalizations"):
        asyncio.run(plan_with_nl_frontend(prompt, nl_caller=_caller([_broken(good)], seen)))
    assert seen.count("nl_stage1") == 3


def test_the_budget_can_be_one_and_a_clean_first_draft_is_not_restarted() -> None:
    prompt, good = _rotation("the final x_q is below 0.5", "x_q < 0.5", ranged=False)
    seen: list[str] = []
    result = asyncio.run(plan_with_nl_frontend(prompt, nl_caller=_caller([good], seen)))
    assert result["nl_report"]["formalizations"] == 1 and seen.count("nl_stage1") == 1
    seen.clear()
    with pytest.raises(FormalizationError):
        asyncio.run(plan_with_nl_frontend(prompt, nl_caller=_caller([_broken(good)], seen), max_formalizations=1))
    assert seen.count("nl_stage1") == 1


def test_a_failure_the_request_itself_causes_is_not_restarted() -> None:
    from invar_agent.research.nl_plan import _restartable
    tautology = [{"error_type": "NLBlueprintLoweringError", "error": "x", "diagnostics": []}]
    assert not _restartable(tautology)
    stiff = [{"error_type": "NLPreflightFailedError", "error": "RESOLUTION_UNRESOLVED: step cap", "diagnostics": []}]
    assert not _restartable(stiff)
    assert _restartable([{"error_type": "NLFrontendUnresolvedError", "error": "NL_FRONTEND_UNRESOLVED", "diagnostics": [{"error_code": "E_UNDEFINED_SYMBOL"}]}])


def test_customary_units_a_request_may_use_are_known_with_exact_si_factors() -> None:
    from fractions import Fraction
    from invar_agent.ir.units import parse_unit
    gallon = parse_unit("US_gallon")
    assert gallon.scale == Fraction(3785411784, 10**12) and gallon.dim[1] == 3
    assert parse_unit("miles/hour").scale == Fraction(1609344, 1000) / 3600
    assert parse_unit("kcal").scale == 4184 and parse_unit("psi").dim[0] == 1


def _search_without_a_range():
    from tests.fixtures.nl.golden_blueprints import claim, doc, eq, sym
    document = doc(
        "EXISTENTIAL", "ENGINEERING_CTRL", "Smallest decay rate.",
        [sym("t", "independent", "s", "0"), sym("x", "state", "1", "1"), sym("k", "parameter", "1/s", "")],
        [eq("eq_x", "ode", "d(x)/dt", "-k*x")],
        items=[claim("c1", "REQUESTED_QUANTITY", "x_end < 0.1", "smallest k for which x(4) is below 0.1", "boundary_threshold", "at_end", "1")],
        functionals=[{"id": "x_end", "op": "final", "target": "x", "window_low": "", "window_high": ""}],
        indep="t", lo="0", hi="4",
    )
    document["analyses"] = [{"id": "an_min_k", "kind": "min_satisfying", "states": [], "parameter": "k", "output": "x_end"}]
    return "A quantity decays as dx/dt = -k x with x(0) = 1. What is the smallest decay rate k for which x(4) is below 0.1?", document


def test_a_search_with_no_range_to_search_asks_for_the_range_instead_of_failing() -> None:
    prompt, document = _search_without_a_range()
    seen: list[str] = []
    result = asyncio.run(plan_with_nl_frontend(prompt, nl_caller=_caller([document], seen)))
    feasibility = result["feasibility"]
    assert feasibility.verdict.value == "NEEDS_CLARIFICATION" and result["blueprint"] is None
    assert any("range of k" in q for q in feasibility.questions), feasibility.questions
    assert seen.count("nl_stage1") == 1  # a question is not a failure: nothing is restarted
