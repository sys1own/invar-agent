import unicodedata

from hypothesis import example, given, strategies as st

from invar_agent.research.formal_evidence import bind_obligation_provenance
from invar_agent.research.feasibility import compile_ingest_ihcg


@example(literal="-12", other="-12", origin="USER_PROMPT", kind="MIXED", span_error=0,
         comparator=True, omit_threshold=False)
@example(literal="1", other="10", origin="USER_PROMPT", kind="MIXED", span_error=0,
         comparator=True, omit_threshold=True)
@given(
    literal=st.integers(-10**8, 10**8).map(str),
    other=st.integers(-10**8, 10**8).map(str),
    origin=st.sampled_from(("USER_PROMPT", "MODEL_DEFAULT")),
    kind=st.sampled_from(("MIXED", "COMPUTE")),
    span_error=st.integers(0, 1),
    comparator=st.booleans(),
    omit_threshold=st.booleans(),
)
def test_only_verbatim_nfc_prompt_spans_with_all_numbers_are_hypotheses(
    literal, other, origin, kind, span_error, comparator, omit_threshold,
):
    quote = f"x ≥ {literal}" if comparator else f"x {literal}"
    raw_prompt = f"Cafe\u0301: {quote}; reference {other}."
    prompt = unicodedata.normalize("NFC", raw_prompt)
    start = prompt.index(quote)
    thresholds = [] if omit_threshold else [literal]
    ob = bind_obligation_provenance(raw_prompt, {
        "expression": f"x >= {other}",
        "provenance": {"origin": origin, "span": [start + span_error, start + len(quote)],
                       "quote": quote, "thresholds": thresholds},
    }, question_kind=kind)
    expected = origin == "USER_PROMPT" and kind != "COMPUTE" and comparator and literal == other
    assert (ob["obligation_class"] == "HYPOTHESIS_TARGET") is expected
    if expected:
        left, right = ob["prompt_span"]
        assert prompt[left:right] == ob["prompt_quote"] == quote
    else:
        assert ob["prompt_span"] is None and not ob["prompt_quote"]


@given(st.integers())
def test_non_substring_quote_never_certifies(literal):
    prompt = f"x >= {literal}"
    for quote in (f"X >= {literal}", f"x  >= {literal}"):
        ob = bind_obligation_provenance(prompt, {
            "expression": prompt,
            "provenance": {"origin": "USER_PROMPT", "quote": quote, "span": [0, len(prompt)]},
        }, question_kind="POLAR")
        assert ob["obligation_class"] == "AUXILIARY"
        assert ob["prompt_span"] is None


def test_first_complete_occurrence_wins_without_a_valid_hint():
    quote = "x >= 2"
    prompt = "x >= 20; x >= 2; x >= 2"
    for hint in (None, [False, 6], [17, 23]):
        ob = bind_obligation_provenance(prompt, {
            "expression": quote,
            "provenance": {"origin": "USER_PROMPT", "quote": quote, "span": hint},
        }, question_kind="POLAR")
        assert ob["prompt_span"] == ob["provenance"]["span"] == [9, 15]


def test_missing_and_malformed_provenance_cannot_inherit_a_synthetic_quote():
    for provenance in (None, {"origin": "invalid", "quote": "x >= 2"}):
        ob = bind_obligation_provenance("x >= 2", {
            "expression": "x >= 2", "obligation_class": "HYPOTHESIS_TARGET",
            "prompt_quote": "x >= 2", "provenance": provenance,
        }, question_kind="POLAR")
        assert ob["obligation_class"] == "AUXILIARY"
        assert ob["prompt_quote"] == ""


def test_legacy_ingest_cannot_certify_even_with_an_exact_legacy_quote_and_span():
    prompt = "Does x >= 2 hold?"
    graph = compile_ingest_ihcg(prompt, {
        "slots": [{"symbol": "x", "slot_idx": 0, "role": "DERIVED_OBSERVABLE", "si_dim": [0] * 7}],
        "equations": {"law": {"expression": "x/2", "si_dim": [0] * 7}},
        "environmental_assumptions": [],
        "quantifier_mode": "FORALL",
        "obligations": [{"id": "old", "expression": "x >= 2", "obligation_class": "HYPOTHESIS_TARGET",
                         "prompt_quote": "x >= 2", "prompt_span": [5, 11]}],
    }, {"x": [0, 4]}, "PARAM_SWEEP")
    assert graph.claimless
    obligation, = graph.obligations
    assert obligation.obligation_class == "AUXILIARY"
    assert obligation.provenance.origin == "MODEL_DEFAULT"
    assert obligation.prompt_span is None and not obligation.prompt_quote
