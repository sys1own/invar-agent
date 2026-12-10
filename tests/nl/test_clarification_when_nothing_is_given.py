"""A computation made only of invented numbers, for a request that supplies none, becomes a question."""
from __future__ import annotations

from invar_agent.nl import compile_blueprint
from tests.fixtures.nl.golden_blueprints import asm, doc, eq, sym


def _decay(prompt: str, provenance: str = "assumed_default"):
    k = sym("k", "parameter", "1/s", "0.3")
    k["provenance"] = provenance
    start = sym("T", "state", "K", "300")
    start["provenance"] = provenance
    document = doc(
        "COMPUTE", "ENGINEERING_CTRL", "Cooling.",
        [sym("t", "independent", "s", "0", "0", "10"), start, k],
        [eq("eq_T", "ode", "d(T)/dt", "-k*T")], ledger=[asm("a1", "k", "invented rate", "prompt")], indep="t", lo="0", hi="10",
    )
    return compile_blueprint(document, mode="research", user_prompt=prompt)


def test_request_without_numbers_and_only_invented_values_asks_a_question() -> None:
    result = _decay("How long will my greenhouse take to cool down overnight?")
    assert result.early_verdict == "NEEDS_CLARIFICATION"
    assert any("k" in q for q in result.clarification_questions)


def test_request_with_numbers_is_not_turned_into_a_question() -> None:
    assert _decay("Cool from 300 K at an assumed rate for 10 s.").early_verdict is None


def test_standard_values_from_the_literature_are_not_questions() -> None:
    assert _decay("Cool a body with the standard coefficient.", provenance="literature_standard").early_verdict is None


def test_values_labelled_literature_do_not_stand_in_for_a_request_that_gave_none() -> None:
    # The model called its cooling coefficient a literature value; nothing in the request supplied or asked for one.
    k, ambient, start = sym("k", "parameter", "1/s", "0.3"), sym("T_a", "parameter", "K", "295"), sym("T", "state", "K", "350")
    k["provenance"] = "literature_standard"
    ambient["provenance"] = start["provenance"] = "assumed_default"
    document = doc(
        "COMPUTE", "ENGINEERING_CTRL", "Cooling.", [sym("t", "independent", "s", "0", "0", "10"), start, k, ambient],
        [eq("eq_T", "ode", "d(T)/dt", "-k*(T - T_a)")], ledger=[asm("a1", "T_a", "invented ambient", "prompt")], indep="t", lo="0", hi="10")
    asked = compile_blueprint(document, mode="research", user_prompt="How long will my coffee take to become drinkable?")
    assert asked.early_verdict == "NEEDS_CLARIFICATION"
    standard = compile_blueprint(document, mode="research", user_prompt="Cool it with the standard coefficient.")
    assert standard.early_verdict is None
