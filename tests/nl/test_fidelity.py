"""Line 2 fidelity & Claim Lock tests (Sections 7.2–7.3, 9.2)."""
from __future__ import annotations

import copy

from invar_agent.nl.contracts import blueprint_from_wire
from invar_agent.nl.fidelity import check_fidelity, compute_claim_lock
from tests.fixtures.nl.golden_blueprints import TRACE1, TRACE1_PROMPT, TRACE2, TRACE2_PROMPT, claim


def test_casual_prose_and_trace2_pass_fidelity() -> None:
    f1 = check_fidelity(blueprint_from_wire(TRACE1, mode="research"), user_prompt=TRACE1_PROMPT, mode="research")
    assert f1.ok

    f2 = check_fidelity(blueprint_from_wire(TRACE2, mode="research"), user_prompt=TRACE2_PROMPT, mode="research")
    assert f2.ok
    assert len(f2.claim_lock) == 64


def test_invented_claim_never_certifiable() -> None:
    inv = copy.deepcopy(TRACE1)
    inv["intent_items"].append(
        claim("c_fake", "HYPOTHESIS_CLAIM", "net_drive_half < 0", TRACE1_PROMPT, "point_eval")
    )
    res = check_fidelity(blueprint_from_wire(inv, mode="research"), user_prompt=TRACE1_PROMPT, mode="research")
    assert res.ok  # demoted to REQUESTED_QUANTITY since no testable clause exists in casual prompt
    demoted = next(c for c in res.blueprint.intent_items if c.id == "c_fake")
    assert demoted.role == "REQUESTED_QUANTITY"
    assert any("not a user claim" in adv for adv in res.advisories)


def test_ungrounded_claim_with_testable_clause_emits_error() -> None:
    bad = copy.deepcopy(TRACE2)
    bad["intent_items"][0]["source_quote"] = "Claim: A(t) remains"  # omits threshold 4.0
    res = check_fidelity(blueprint_from_wire(bad, mode="research"), user_prompt=TRACE2_PROMPT, mode="research")
    assert not res.ok
    assert any(d.error_code == "E_UNGROUNDED_CLAIM" for d in res.diagnostics)


def test_flipped_comparator_emits_predicate_drift() -> None:
    flipped = copy.deepcopy(TRACE2)
    flipped["intent_items"][0]["predicate_expr"] = "A_min <= 4.0"  # prompt says >= 4.0
    res = check_fidelity(blueprint_from_wire(flipped, mode="research"), user_prompt=TRACE2_PROMPT, mode="research")
    assert not res.ok
    assert any(d.error_code == "E_PREDICATE_DRIFT" for d in res.diagnostics)


def test_numeric_literal_lost_and_dropped_regime_branch() -> None:
    dropped = copy.deepcopy(TRACE2)
    dropped["equations"] = [e for e in dropped["equations"] if e["id"] != "eq_u2"]
    res = check_fidelity(blueprint_from_wire(dropped, mode="research"), user_prompt=TRACE2_PROMPT, mode="research")
    assert not res.ok
    codes = {d.error_code for d in res.diagnostics}
    assert "E_NUMERIC_LITERAL_LOST" in codes
    assert "E_DROPPED_REGIME_BRANCH" in codes


def test_gamed_claim_demotion_detected() -> None:
    gamed = copy.deepcopy(TRACE2)
    gamed["intent_items"] = [it for it in gamed["intent_items"] if it["id"] != "claim_1"]
    res = check_fidelity(blueprint_from_wire(gamed, mode="research"), user_prompt=TRACE2_PROMPT, mode="research")
    assert not res.ok
    assert any(d.error_code == "E_GAMED_CLAIM_DEMOTION" for d in res.diagnostics)


def test_claim_lock_changes_if_symbol_unit_changes() -> None:
    bp1 = blueprint_from_wire(TRACE2, mode="research")
    bp2_d = copy.deepcopy(TRACE2)
    for s in bp2_d["symbols"]:
        if s["name"] == "A":
            s["unit"] = "mol/L"
    bp2 = blueprint_from_wire(bp2_d, mode="research")
    assert compute_claim_lock(bp1) != compute_claim_lock(bp2)
