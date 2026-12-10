"""The quantity a claim reads along a trajectory must be the one its cited sentence asks for (mock model)."""
from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path

from hypothesis import given, settings, strategies as st
import pytest

from invar_agent.ir.evidence import InconclusiveReasonCode
from invar_agent.llm.structured import StructuredResult
from invar_agent.nl import compile_blueprint, run_frontend
from invar_agent.nl.contracts import BlueprintPatch, blueprint_from_wire
from invar_agent.nl.repair import apply_blueprint_patch, build_diagnostic_slice
from invar_agent.research.nl_plan import plan_with_nl_frontend
from invar_agent.research.state_machine import ResearchStateMachine
from invar_agent.schemas.research import ResearchBlueprint
from tests.fixtures.nl.golden_blueprints import claim, doc, eq, sym

_CODE = "E_TEMPORAL_SCOPE_UNBOUND"
_PREAMBLE = (
    "Silt moves from a settling basin q into a polishing pond p: dq/dt = -g*q and dp/dt = g*q - w*p with q(0) = 1, "
    "p(0) = 0 and w = 0.3 per min, simulated over 8 min. The feed rate g lies between 0.1 and 3 per min. "
)


def _document(predicate: str, quote: str, op: str = "", scope: str = "none", window: tuple[str, str] = ("", ""),
              target: str = "p", quantifier: str = "forall_domain") -> dict:
    functionals = [dict(id="p_read", op=op, target=target, window_low=window[0], window_high=window[1])] if op else []
    return doc(
        "UNIVERSAL", "ENGINEERING_CTRL", "Silt transfer between two basins.",
        [sym("t", "independent", "min", "0"), sym("q", "state", "1", "1", "0", "2"), sym("p", "state", "1", "0", "-1", "2"),
         sym("g", "parameter", "1/min", "", "0.1", "3"), sym("w", "constant", "1/min", "0.3")],
        [eq("eq_q", "ode", "d(q)/dt", "-g*q"), eq("eq_s", "ode", "d(p)/dt", "g*q - w*p")],
        items=[claim("c1", "HYPOTHESIS_CLAIM", predicate, quote, quantifier, scope, "" if op == "integral" else "1")],
        functionals=functionals, ledger=[], indep="t", lo="0", hi="8",
    )


def _codes(sentence: str, **model) -> list[str]:
    quote = model.pop("quote", sentence.rstrip("."))
    predicate = model.pop("predicate", "p_read < 0.4" if model.get("op") else "p < 0.4")
    document = _document(predicate, quote, **model)
    return [d.error_code for d in compile_blueprint(document, mode="research", user_prompt=_PREAMBLE + sentence).diagnostics]


_AT_THE_END = [
    "Check that p at the end of the run is below 0.4.",
    "Check that the final p is below 0.4.",
    "Check that after 8 minutes p is below 0.4.",
    "Check that, once 8 min have passed, p(8 min) is below 0.4.",
    "Check that for every feed rate g the level p after the full 8 min is below 0.4.",
    "Check that after 480 seconds p is below 0.4 for any feed rate g.",
    "Check that p at t = 8 is always below 0.4, whatever g is.",
    "Check that p on the final time step is below 0.4.",
    "Check that after eight minutes p is below 0.4.",
]


@pytest.mark.parametrize("sentence", _AT_THE_END)
@pytest.mark.parametrize("op", ["max", "min", "peak_abs", "integral", "period"])
@pytest.mark.parametrize("scope", ["none", "at_end", "always"])
def test_an_end_value_lowered_as_a_reduction_is_refused(sentence: str, op: str, scope: str) -> None:
    assert _CODE in _codes(sentence, op=op, scope=scope)


@pytest.mark.parametrize("sentence", _AT_THE_END)
@pytest.mark.parametrize("op", ["final", ""])
def test_an_end_value_read_as_the_end_value_passes(sentence: str, op: str) -> None:
    assert _codes(sentence, op=op, scope="at_end") == []


_OVER_TIME = [
    ("Check that p stays below 0.4.", "<", "max"),
    ("Check that p never exceeds 0.4.", "<=", "max"),
    ("Check that at all times p is below 0.4.", "<", "max"),
    ("Check that throughout the run p is below 0.4.", "<", "max"),
    ("Check that the peak of p is below 0.4.", "<", "max"),
    ("Check that p remains above 0.4.", ">", "min"),
    ("Check that the lowest value of p is above 0.4.", ">", "min"),
    ("Check that p eventually exceeds 0.4.", ">", "max"),
    ("Check that at some point p is below 0.4.", "<", "min"),
    ("Check that the largest p is above 0.4.", ">", "max"),
]


@pytest.mark.parametrize("sentence, cmp, right", _OVER_TIME)
@pytest.mark.parametrize("op", ["max", "min", "final", "", "integral", "peak_abs"])
def test_only_the_asked_extremum_passes_for_a_statement_over_time(sentence: str, cmp: str, right: str, op: str) -> None:
    predicate = f"p_read {cmp} 0.4" if op else f"p {cmp} 0.4"
    codes = _codes(sentence, op=op, predicate=predicate)
    # A bare state under persistence wording is bound by normalisation to a derived extremum.
    derived = op == "" and any(word in sentence for word in ("never", "stays", "remains", "throughout", "peak", "all times"))
    if op == right:
        assert codes == []
    elif not derived:
        assert _CODE in codes


@pytest.mark.parametrize("sentence", ["Check that the peak of p is below 0.4.", "Check that p never exceeds 0.4."])
def test_an_extremum_read_as_the_declared_end_value_is_refused(sentence: str) -> None:
    assert _CODE in _codes(sentence, op="final", scope="at_end")
    assert _CODE in _codes(sentence, scope="at_end", quantifier="at_final_time")


@pytest.mark.parametrize("sentence, model, ok", [
    # one time inside the horizon
    ("Check that p after 3 min is below 0.4.", dict(op="point", window=("3", "")), True),
    ("Check that p after 3 min is below 0.4.", dict(op="final", window=("", "3")), True),
    ("Check that p after 3 min is below 0.4.", dict(op="final"), False),
    ("Check that p after 3 min is below 0.4.", dict(), False),
    ("Check that p after 3 min is below 0.4.", dict(op="max", window=("0", "3")), False),
    # a window the sentence states, and one it does not
    ("Check that during the first 3 min p is below 0.4.", dict(op="max", window=("0", "3")), True),
    ("Check that during the first 3 min p is below 0.4.", dict(op="max"), False),
    ("Check that p never exceeds 0.4.", dict(op="max", window=("0", "3")), False),
    ("Check that after 3 min p stays below 0.4.", dict(op="max", window=("3", "")), True),
    ("Check that after 3 min p stays below 0.4.", dict(op="final"), False),
    ("Check that between t = 2 and t = 5 p stays below 0.4.", dict(op="max", window=("2", "5")), True),
    ("Check that between t = 2 and t = 5 p stays below 0.4.", dict(op="max"), False),
    ("Check that for t in [0, 8] min p is below 0.4.", dict(op="max"), True),
    # extremum nouns that describe a limit or a parameter choice are not readings of the trajectory
    ("Check that p after 8 min is below the maximum allowed 0.4.", dict(op="final"), True),
    ("Check that p after 8 min is below the maximum allowed 0.4.", dict(op="max"), False),
    ("Check that for the largest feed rate g the final p is below 0.4.", dict(op="max"), False),
    # a sentence that names no time: the declared scope and the operator must agree
    ("Check that p is below 0.4.", dict(), True),
    ("Check that p is below 0.4.", dict(op="max", scope="always"), True),
    ("Check that p is below 0.4.", dict(op="max"), False),
    ("Check that p is below 0.4.", dict(op="final", scope="always"), False),
    ("Check that p is below 0.4.", dict(op="min", scope="always"), False),
    # other reductions need their own words
    ("Check that the integral of p is below 0.4.", dict(op="integral"), True),
    ("Check that the integral of p is below 0.4.", dict(op="final"), False),
    ("Check that the integral of p is below 0.4.", dict(op="max"), False),
    ("Check that the amplitude of p is below 0.4.", dict(op="peak_abs"), True),
    ("Check that p stays below 0.4.", dict(op="peak_abs"), False),
])
def test_operator_and_window_follow_the_sentence(sentence: str, model: dict, ok: bool) -> None:
    codes = _codes(sentence, **model)
    assert (codes == []) if ok else (_CODE in codes), codes


def test_a_shortened_quote_cannot_hide_the_time_phrase_of_its_sentence() -> None:
    sentence = "Check that after 8 min p is below 0.4."
    assert _CODE in _codes(sentence, quote="p is below 0.4", op="max", scope="always")


def test_two_claims_in_one_sentence_are_read_clause_by_clause() -> None:
    sentence = "Check that p never exceeds 0.9 and check that the final p is below 0.4."
    assert _CODE not in _codes(sentence, quote="the final p is below 0.4", op="final")
    assert _CODE in _codes(sentence, quote="the final p is below 0.4", op="max")
    assert _CODE in _codes(sentence, quote="p never exceeds 0.9", predicate="p_read <= 0.9", op="final")


def test_a_requested_number_is_refused_only_when_its_quote_names_another_one() -> None:
    def codes(quote: str, op: str) -> list[str]:
        document = _document("p_read", quote, op=op)
        document["question_kind"] = "COMPUTE"
        document["intent_items"][0].update(role="REQUESTED_QUANTITY", quantifier="none")
        prompt = _PREAMBLE + f"Report {quote}."
        return [d.error_code for d in compile_blueprint(document, mode="research", user_prompt=prompt).diagnostics]

    assert codes("p after 8 min", "final") == [] and codes("the peak of p", "max") == []
    assert _CODE in codes("p after 8 min", "max")
    assert _CODE in codes("the peak of p", "final") and _CODE in codes("the peak of p", "min")


_NOUNS = ("charge", "turbidity", "backlog", "moisture", "pressure head")
_HORIZONS = st.sampled_from([("min", "minutes"), ("h", "hours"), ("day", "days")])


@settings(max_examples=60, deadline=None, derandomize=True)
@given(
    name=st.sampled_from(["level", "yy", "load2", "Wm"]), noun=st.sampled_from(_NOUNS), clock=_HORIZONS,
    horizon=st.integers(2, 900), cut=st.integers(1, 899), threshold=st.integers(2, 97),
    cmp=st.sampled_from(["<", "<=", ">", ">="]),
    shape=st.sampled_from(["end", "instant", "always", "peak", "trough", "window"]),
    op=st.sampled_from(["final", "point", "max", "min", "peak_abs", "integral", "period"]),
)
def test_exactly_the_reduction_the_sentence_names_is_admitted(
    name, noun, clock, horizon, cut, threshold, cmp, shape, op,
) -> None:
    unit, plural = clock
    horizon, cut = max(horizon, 2), 1 + cut % (max(horizon, 2) - 1)
    words = {"<": "below", "<=": "at most", ">": "above", ">=": "at least"}[cmp]
    upper = cmp.startswith("<")
    bound = f"0.{threshold:02d}"
    sentence = {
        "end": f"Check that after {horizon} {plural} the {noun} {name} is {words} {bound}",
        "instant": f"Check that after {cut} {plural} the {noun} {name} is {words} {bound}",
        "always": f"Check that the {noun} {name} stays {words} {bound}",
        "peak": f"Check that the peak {noun} {name} is {words} {bound}",
        "trough": f"Check that the lowest {noun} {name} is {words} {bound}",
        "window": f"Check that during the first {cut} {plural} the {noun} {name} stays {words} {bound}",
    }[shape]
    window = {"point": (str(horizon if shape == "end" else cut), "")}.get(op, ("", ""))
    if shape == "window" and op in ("max", "min"):
        window = ("0", str(cut))
    right = {
        "end": {"final", "point"}, "instant": {"point"}, "always": {"max" if upper else "min"},
        "peak": {"max"}, "trough": {"min"}, "window": {"max" if upper else "min"},
    }[shape]
    document = doc(
        "UNIVERSAL", "ENGINEERING_CTRL", "One draining store.",
        [sym("t", "independent", unit, "0"), sym(name, "state", "1", "1", "0", "2"),
         sym("g", "parameter", f"1/{unit}", "", "0.1", "3")],
        [eq("eq_x", "ode", f"d({name})/dt", f"-g*{name}")],
        items=[claim("c1", "HYPOTHESIS_CLAIM", f"obs {cmp} {bound}", sentence, "forall_domain", "none", "")],
        functionals=[dict(id="obs", op=op, target=name, window_low=window[0], window_high=window[1])],
        ledger=[], indep="t", lo="0", hi=str(horizon),
    )
    prompt = f"d{name}/dt = -g*{name} with {name}(0) = 1 over {horizon} {plural}, g from 0.1 to 3. {sentence}."
    before = copy.deepcopy(document)
    result = compile_blueprint(document, mode="research", user_prompt=prompt)
    assert document == before
    assert (_CODE in [d.error_code for d in result.diagnostics]) is (op not in right), (sentence, op, result.diagnostics)


@settings(max_examples=40, deadline=None, derandomize=True)
@given(predicate=st.sampled_from([
    "p_read < 0.46", "p_read <= 0.45", "p_read > 0.45", "p_read + q < 0.45", "2*p_read < 0.45", "q < 0.45",
    "p_read < 0.45 or p_read > 0", "0.45 < p_read",
]))
def test_a_time_reading_repair_never_changes_what_is_claimed(predicate: str) -> None:
    blueprint = blueprint_from_wire(_wrong_document(), mode="research")
    diagnostics = compile_blueprint(blueprint, mode="research", user_prompt=_PREAMBLE + _WRONG).diagnostics
    targets = build_diagnostic_slice(blueprint, diagnostics, attempt_number=1).allowed_patch_targets
    applied = apply_blueprint_patch(
        blueprint, BlueprintPatch.model_validate(_patch(("replace", "intent_items", "c1", "predicate_expr", predicate))),
        allowed_targets=targets, mode="research", drift_allowed_claim_ids=frozenset({"c1"}),
    )
    assert not applied.ok and applied.blueprint == blueprint


def test_a_recurrence_extremum_is_not_silently_read_as_its_last_value() -> None:
    sentence = "Check that the highest value of y is below 5."
    document = doc(
        "UNIVERSAL", "ECON_COMPLEX", "A damped recurrence.",
        [sym("n", "independent", "1", "0"), sym("y", "state", "1", "9"), sym("a", "constant", "1", "0.4")],
        [eq("eq_y", "discrete_recurrence", "y[n]", "a*y[n-1]")],
        items=[claim("c1", "HYPOTHESIS_CLAIM", "y_top < 5", sentence.rstrip("."), "forall_domain", "none", "1")],
        functionals=[dict(id="y_top", op="max", target="y", window_low="", window_high="")],
        ledger=[], indep="n", lo="0", hi="12",
    )
    compiled = compile_blueprint(document, mode="research", user_prompt="y[n] = a*y[n-1], y(0) = 9, a = 0.4, 12 steps. " + sentence)
    assert not compiled.ok and _CODE in {d.error_code for d in compiled.diagnostics}


_WRONG = "Check that for every feed rate g the pond level p after 8 min is below 0.45."


def _wrong_document() -> dict:
    return _document("p_read < 0.45", _WRONG.rstrip("."), op="max", scope="at_end")


def _patch(*operations: tuple[str, str, str, str, object]) -> dict:
    return {"patch_version": "invar.patch.v1", "residual_clarification": [], "operations": [
        dict(op=o, collection=c, target_id=t, field=f, value_json=json.dumps(v)) for o, c, t, f, v in operations]}


def _caller(document: dict, patch: dict, calls: list[str]):
    async def call(stage, messages, schema):
        calls.append(stage)
        if stage == "nl_stage1":
            return StructuredResult(ok=True, raw_text="derivation")
        body = patch if stage.startswith("nl_repair") else document
        return StructuredResult(ok=True, raw_text=json.dumps(body), parsed=copy.deepcopy(body))
    return call


def _front(document: dict, patch: dict, prompt: str):
    calls: list[str] = []
    result = asyncio.run(run_frontend(prompt, mode="research", llm_caller=_caller(document, patch, calls)))
    return result, calls


def test_the_mismatch_goes_to_repair_and_only_the_operator_changes() -> None:
    fixed = _patch(("replace", "functionals", "p_read", "op", "final"))
    result, calls = _front(_wrong_document(), fixed, _PREAMBLE + _WRONG)
    assert result.ok and result.compile_repair_count == 1 and "nl_repair_1" in calls, result.diagnostics
    sealed = result.compile_result.blueprint
    assert [f.op for f in sealed.functionals] == ["final"]
    assert sealed.intent_items[0].predicate_expr == "p_read < 0.45"
    assert sealed.intent_items[0].source_quote == _WRONG.rstrip(".")


@pytest.mark.parametrize("patch", [
    _patch(),
    _patch(("replace", "functionals", "p_read", "op", "min")),
    _patch(("replace", "intent_items", "c1", "source_quote", "p after 8 min is below 0.45")),
    _patch(("replace", "intent_items", "c1", "predicate_expr", "p_read < 0.95")),
    _patch(("replace", "intent_items", "c1", "predicate_expr", "p_read > 0.45")),
    _patch(("replace", "functionals", "p_read", "target", "q")),
    _patch(("add", "functionals", "+c1_quantity", "", dict(id="q_end", op="final", target="q", window_low="", window_high="")),
           ("replace", "intent_items", "c1", "predicate_expr", "q_end < 0.45")),
], ids=["nothing", "wrong_op", "quote", "threshold", "comparator", "target", "other_state"])
def test_a_mismatch_that_persists_is_refused_with_a_typed_reason(patch: dict) -> None:
    result, _ = _front(_wrong_document(), patch, _PREAMBLE + _WRONG)
    assert not result.ok
    assert result.reason_code == InconclusiveReasonCode.CLAIM_TEMPORAL_SCOPE_UNBOUND
    assert {d.error_code for d in result.diagnostics} == {_CODE}
    claim_after = result.compile_result.blueprint.intent_items[0]
    assert (claim_after.predicate_expr, claim_after.source_quote) == ("p_read < 0.45", _WRONG.rstrip("."))


def test_a_state_read_as_end_value_can_be_repaired_to_an_extremum_of_the_same_state() -> None:
    sentence = "Check that the highest value of p is below 0.45."
    document = _document("p < 0.45", sentence.rstrip("."))
    fixed = _patch(("add", "functionals", "+c1_quantity", "", dict(id="p_top", op="max", target="p", window_low="", window_high="")),
                   ("replace", "intent_items", "c1", "predicate_expr", "p_top < 0.45"))
    result, _ = _front(document, fixed, _PREAMBLE + sentence)
    assert result.ok and result.compile_repair_count == 1, result.diagnostics
    assert result.claim_drift_log[0]["before"] == "p < 0.45"


def test_repair_is_offered_the_operator_and_never_the_quote() -> None:
    blueprint = blueprint_from_wire(_wrong_document(), mode="research")
    diagnostics = compile_blueprint(blueprint, mode="research", user_prompt=_PREAMBLE + _WRONG).diagnostics
    targets = build_diagnostic_slice(blueprint, diagnostics, attempt_number=1).allowed_patch_targets
    assert {"functionals:p_read.op", "intent_items:c1.time_scope"} <= set(targets)
    assert not {"intent_items:c1", "intent_items:c1.source_quote", "functionals:p_read", "functionals:p_read.target"} & set(targets)
    forbidden = apply_blueprint_patch(
        blueprint, BlueprintPatch.model_validate(_patch(("replace", "intent_items", "c1", "predicate_expr", "p_read < 9"))),
        allowed_targets=targets, mode="research", drift_allowed_claim_ids=frozenset({"c1"}),
    )
    assert not forbidden.ok and forbidden.error.startswith("CLAIM_LOCK_VIOLATION")


def test_a_true_end_value_claim_is_not_falsified_by_the_peak_over_time(tmp_path: Path) -> None:
    """p peaks near 0.7 for a fast feed but is below 0.45 at 8 min for every feed rate."""
    prompt = _PREAMBLE + _WRONG
    caller = _caller(_wrong_document(), _patch(("replace", "functionals", "p_read", "op", "final")), [])

    async def go():
        planned = await plan_with_nl_frontend(prompt, nl_caller=caller)
        machine = ResearchStateMachine(tmp_path / "scratch", workspace_root=tmp_path, nl_caller=caller)
        return await machine.run(ResearchBlueprint.model_validate(planned["blueprint"]), planner_result=planned)

    state = asyncio.run(go())
    print(state.status, state.reason_code)
    assert state.status != "VERIFIED_FALSIFICATION", state.report


@pytest.mark.parametrize("sentence", [
    "Check that p two minutes in is below 0.4.",
    "Check that p midway through the run is below 0.4.",
    "Check that p is below 0.4 halfway.",
])
def test_a_point_time_written_as_a_position_in_the_run_is_not_the_end_value(sentence: str) -> None:
    assert _CODE in _codes(sentence, scope="at_end")


@pytest.mark.parametrize("op, window, flagged", [("max", ("", ""), True), ("max", ("0", "8"), True), ("max", ("2", "8"), False)])
def test_a_start_time_the_sentence_gives_is_a_window_the_quantity_must_honour(op: str, window: tuple[str, str], flagged: bool) -> None:
    codes = _codes("Check that the largest p from minute 2 onward is below 0.4.", op=op, window=window, scope="always")
    assert (_CODE in codes) is flagged, codes
