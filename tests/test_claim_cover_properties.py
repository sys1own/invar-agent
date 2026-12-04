"""Universal claims over ODE models: what the cover of the constants may prove, refute or leave open."""
from __future__ import annotations

import math
from types import SimpleNamespace

from hypothesis import given, strategies as st
import pytest

from invar_agent.research.enclosure import ENCLOSED, FlowAnswer, evaluate_claim, widen_fidelity
from invar_agent.research.level_set import cover_domain
from invar_agent.research.meaningfulness import FidelityAudit, _parse
from tests.test_threshold_search_properties import _DECAY, _SEEDED, _SETTINGS, _graph

_ROTATION = [("x", "DYNAMIC_STATE"), ("v", "DYNAMIC_STATE"), ("w", "CONTROL_PARAM")]


def _evaluate(graph, initial, span, margin, environment=(), families={}):
    graph.environmental_assumptions = tuple(environment)
    return evaluate_claim(graph, SimpleNamespace(initial_state=initial, dt=span / 200, steps=200), families, _parse(margin))


def _cosine_range(a: float, b: float) -> tuple[float, float]:
    lo, hi = sorted((math.cos(a), math.cos(b)))
    if math.floor(b / math.tau) >= math.ceil(a / math.tau):
        hi = 1.0
    if math.floor((b - math.pi) / math.tau) >= math.ceil((a - math.pi) / math.tau):
        lo = -1.0
    return lo - 1e-12, hi + 1e-12


@_SEEDED
@given(level=st.floats(-1.3, 1.3), start=st.floats(-4.0, 4.0), width=st.floats(0.01, 12.0),
       calls=st.integers(1, 300), sign=st.sampled_from([1, -1]))
def test_a_cover_never_claims_a_sign_the_margin_does_not_have(level, start, width, calls, sign) -> None:
    def enclose(box):
        lo, hi = _cosine_range(*box["p"])
        return FlowAnswer(ENCLOSED, lo=level - hi, hi=level - lo)

    cover = cover_domain(enclose, {"p": (start, start + width)}, sign, max_calls=calls)
    samples = [sign * (level - math.cos(start + width * k / 4000)) for k in range(4001)]
    if cover.status == "COMPLETE":
        assert min(samples) > 0.0
        assert sum(box["p"][1] - box["p"][0] for box, _, _ in cover.leaves) == pytest.approx(width)
    elif cover.status == "OPPOSITE":
        assert sign * (level - math.cos(cover.witness["p"])) < 0.0
    else:
        assert cover.reason
    if calls == 300 and abs(min(samples)) > 0.05:
        assert cover.status == ("COMPLETE" if min(samples) > 0 else "OPPOSITE")


@_SETTINGS
@given(z0=st.floats(2.0, 9.0), slow=st.floats(0.05, 0.4), spread=st.floats(1.5, 4.0), span=st.floats(1.0, 5.0),
       off=st.floats(0.03, 0.5), truthful=st.booleans(), op=st.sampled_from(["final", "min"]))
def test_range_claims_on_decay_are_proved_or_refuted_by_the_closed_form(
        z0, slow, spread, span, off, truthful, op) -> None:
    graph = _graph(_DECAY, {"z": "-r * z"}, omega={"r": (slow, slow * spread)})
    if op == "final":  # the largest final value is at the slowest rate: claim `final z < level`
        extreme = z0 * math.exp(-slow * span)
        level = extreme * (1 + off if truthful else 1 - off)
        name, margin = "z", f"{level!r} - z"
        value = lambda r: level - z0 * math.exp(-r * span)
    else:  # the lowest level is reached at the fastest rate: claim `min z > level`
        extreme = z0 * math.exp(-slow * spread * span)
        level = extreme * (1 - off if truthful else 1 + off)
        graph.equations["low"] = SimpleNamespace(kind="TRAJECTORY_MIN", state_symbol="z", expression="z")
        name, margin = "low", f"low - {level!r}"
        value = lambda r: z0 * math.exp(-r * span) - level
    record = _evaluate(graph, [z0, slow], span, margin)
    assert name in margin
    if truthful:
        assert record["status"] == "PROVED_ON_DOMAIN", record
        worst = value(slow if op == "final" else slow * spread)
        assert 0.0 < record["margin"][0] <= worst + 1e-9
    else:
        assert record["status"] == "REFUTED", record
        assert value(record["witness"]["r"]) < 0.0


@_SETTINGS
@given(span=st.floats(7.5, 11.0), level=st.floats(0.9, 0.99))
def test_a_violation_inside_the_range_is_found_although_both_ends_satisfy_the_claim(span, level) -> None:
    graph = _graph(_ROTATION, {"x": "v", "v": "-w * w * x"}, omega={"w": (0.1, 1.0)})
    assert all(math.cos(w * span) < level for w in (0.1, 1.0))
    record = _evaluate(graph, [1.0, 0.0, 0.4], span, f"{level!r} - x")
    assert record["status"] == "REFUTED", record
    assert math.cos(record["witness"]["w"] * span) > level and record["margin"][1] < 0.0


def test_inadmissible_parts_of_the_range_carry_no_obligation() -> None:
    graph = _graph(_ROTATION, {"x": "v", "v": "-w * w * x"}, omega={"w": (0.1, 1.0)})
    assert _evaluate(graph, [1.0, 0.0, 0.4], 9.0, "0.99 - x")["status"] == "REFUTED"
    assert _evaluate(graph, [1.0, 0.0, 0.4], 9.0, "0.99 - x", ["w <= 0.5"])["status"] == "PROVED_ON_DOMAIN"
    nothing = _evaluate(graph, [1.0, 0.0, 0.4], 9.0, "0.99 - x", ["w >= 2"])
    assert nothing["status"] == "UNDECIDED" and nothing["reason"] == "NO_ADMISSIBLE_POINT"


def test_a_claim_the_engine_cannot_judge_stays_undecided_with_the_reason() -> None:
    switched = _graph(_DECAY, {"z": "-r * abs(z)"}, omega={"r": (0.1, 1.0)})
    assert _evaluate(switched, [6.0, 0.4], 3.0, "7 - z")["reason"] == "ENCLOSURE_UNSUPPORTED_OPERATOR"
    plain = _graph(_DECAY, {"z": "-r * z"}, omega={"r": (0.1, 1.0)})
    assert _evaluate(plain, [6.0, 0.4], 3.0, "7 - z", families=None)["reason"] == "ENCLOSURE_INPUT_UNSUPPORTED"
    field = _evaluate(plain, [6.0, 0.4], 3.0, "7 - z", families={"z": {}})
    assert field["status"] == "UNDECIDED" and field["reason"] == "ENCLOSURE_MODEL_IS_SEMIDISCRETE"
    touching = _evaluate(plain, [6.0, 0.4], 3.0, f"{6.0 * math.exp(-0.3)!r} - z")  # equality at one end
    assert touching["status"] != "PROVED_ON_DOMAIN"
    plain.claim_bounds = {"z": (5.0, 7.0), "r": (0.1, 1.0)}  # a range of initial levels that no constant carries
    skipped = _evaluate(plain, [6.0, 0.4], 3.0, "7 - z")
    assert skipped["reason"] == "ENCLOSURE_STATED_RANGE_NOT_COVERED" and skipped["detail"] == "z"
    plain.claim_bounds = {"r": (0.1, 1.0)}
    assert _evaluate(plain, [6.0, 0.4], 3.0, "7 - z")["status"] == "PROVED_ON_DOMAIN"


@_SEEDED
@given(value=st.floats(-1e6, 1e6), eps=st.floats(0.0, 1.0), below=st.floats(-3.0, 3.0), width=st.floats(0.0, 3.0))
def test_the_error_budget_only_grows_until_it_holds_the_enclosure(value, eps, below, width) -> None:
    audit = FidelityAudit(passed=True, algebraic_equiv_passed=True, si_and_semantic_tag_passed=True, convergence_passed=True,
                          physical_checks_passed=True, epsilon_disc=eps, epsilon_round=1e-9, epsilon_total=eps + 1e-9)
    answer = FlowAnswer(ENCLOSED, lo=value - below, hi=value - below + width)
    out = widen_fidelity(audit, value, answer)
    FidelityAudit.model_validate_json(out.model_dump_json())
    assert out.epsilon_total >= audit.epsilon_total
    if out.passed:
        assert value - out.epsilon_total <= answer.lo + 1e-12 * max(1.0, abs(value)) + 1e-9
        assert value + out.epsilon_total >= answer.hi - 1e-12 * max(1.0, abs(value)) - 1e-9
    else:
        assert out.failure_reason == "ENCLOSURE_EXECUTABLE_MISMATCH"
        gap = max(answer.lo - value, value - answer.hi)
        assert gap > audit.epsilon_total
    assert widen_fidelity(audit, value, FlowAnswer("ENCLOSURE_BUDGET_EXHAUSTED")) is audit


def test_a_failed_audit_is_not_revived() -> None:
    audit = FidelityAudit(passed=False, algebraic_equiv_passed=True, si_and_semantic_tag_passed=True, convergence_passed=False,
                          physical_checks_passed=True, epsilon_disc=0.0, epsilon_total=0.0, failure_reason="X")
    assert widen_fidelity(audit, 0.0, FlowAnswer(ENCLOSED, lo=0.0, hi=1.0)) is audit
