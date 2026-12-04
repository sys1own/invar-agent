"""`above`/`below` naming a reference frame is not a testable comparison (anti-gaming, Check 5)."""
from __future__ import annotations

import pytest

from invar_agent.ir.provenance import scan_quantitative_clauses
from invar_agent.nl.contracts import blueprint_from_wire
from invar_agent.nl.fidelity import check_fidelity
from tests.fixtures.nl.golden_blueprints import TRACE1, claim


def _uncovered(prompt: str, *items: dict) -> list[str]:
    """Anti-gaming diagnostics for `prompt` against a blueprint carrying only `items`."""
    doc = {**TRACE1, "intent_items": list(items)}
    result = check_fidelity(blueprint_from_wire(doc, mode="research"), user_prompt=prompt, mode="research")
    return [d.math_explanation for d in result.diagnostics if d.error_code == "E_GAMED_CLAIM_DEMOTION"]


@pytest.mark.parametrize("prompt", [
    "Let w be the brine level, measured in centimetres above the outlet lip, which starts at 45.",
    "The state e is the excess temperature in degrees above ambient and starts at 60.",
    "Let e, expressed in kelvin above the coolant, begin the run: its initial value is 25.",
    "The coordinate z is the height above the floor; initially it is 2.5.",
    "Take q, measured as the depth below the datum, with q starting from 7.",
    "The marker m is measured above the surface, and is 9 at the start.",
    "Simulate e, measured in degrees Celsius above ambient, over 120 s.",
    "A sensor located above the tank reads a value that starts at 4.",
    "The gauge height above the weir is initially 4.",
    "The probe is positioned below the waterline. Its reading begins at 4.",
])
def test_reference_frame_wording_is_not_a_testable_clause(prompt: str) -> None:
    assert _uncovered(prompt) == []


@pytest.mark.parametrize("prompt", [
    "The level w stays above 3.",
    "The level w rises above the limit of 30.",
    "Show that the load rises above the limit before t reaches 5.",
    "The level w is measured above 3.",
    "The depth below the surface stays at most 5.",
    "The level w, measured in centimetres above the outlet lip, never drops under 3.",
    "The excess e in kelvin above ambient stays under 5.",
    "The excess e in kelvin above ambient is over 5.",
    "The level w climbs 4 centimetres above the lip within 30 s.",
    "The level w stays 4 centimetres above the lip for 30 s.",
    "Check whether the excess in kelvin above ambient is 5.",
    "Claim: the height above the floor is 5.",
    "Is the height above the limit, 5, at the end?",
    "Does the excess in degrees above ambient, which must settle, end at 5?",
    "The height above the floor never reaches 5.",
    "The pressure goes above the rating, 8, during the surge.",
    "The height above the limit, i.e. 5, matters.",
    "The excess in kelvin above ambient, in this run, tops out at 80.",
    "The excess in kelvin above ambient is capped at 80.",
    "The height above the floor is no higher than 5.",
    "The height above the floor peaks at 5.",
    "The level above the weir is 5.",
    "The temperature rises above the setpoint, which is 5.",
])
def test_real_comparisons_are_still_caught(prompt: str) -> None:
    assert _uncovered(prompt), prompt


def test_definition_is_skipped_while_the_threshold_beside_it_is_caught() -> None:
    prompt = ("Let e, measured in degrees above ambient, start at 60. "
              "Find the smallest coefficient k for which e at the end of the run is at most 12.")
    found = _uncovered(prompt)
    assert len(found) == 1 and "at most 12" in found[0]
    assert [c.comparator for c in scan_quantitative_clauses(prompt)] == ["at most"]


def test_clause_quotes_stay_verbatim() -> None:
    prompt = "With the height above the floor starting at 2, the height stays above 1 throughout."
    clauses = scan_quantitative_clauses(prompt)
    assert [c.number_text for c in clauses] == ["1"]
    assert clauses[0].quote in prompt and "above the floor" not in prompt[clauses[0].start:]


def test_reference_frame_wording_does_not_set_claim_polarity() -> None:
    prompt = "the excess above ambient stays below 5."
    flipped = claim("c1", "HYPOTHESIS_CLAIM", "net_drive_half > 5", prompt, "forall_domain", "always")
    doc = {**TRACE1, "intent_items": [flipped]}
    result = check_fidelity(blueprint_from_wire(doc, mode="research"), user_prompt=prompt, mode="research")
    assert any(d.error_code == "E_PREDICATE_DRIFT" for d in result.diagnostics)
