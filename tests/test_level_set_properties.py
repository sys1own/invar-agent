"""Seeded containment properties of the level-set bracket search."""
from __future__ import annotations

import math

from hypothesis import given, settings, strategies as st

from invar_agent.research.level_set import search_level_set

SEEDED = settings(max_examples=60, deadline=None, derandomize=True)


@SEEDED
@given(root=st.floats(0.05, 0.95), slope=st.floats(0.5, 40.0), noise=st.floats(0.0, 1e-3), phase=st.floats(0.0, 6.28))
def test_bracket_contains_the_root_under_bounded_noise(root, slope, noise, phase) -> None:
    def evaluate(p: float) -> tuple[float, float]:
        return slope * (p - root) + noise * math.sin(1e4 * p + phase), noise

    found = search_level_set(evaluate, p_min=0.0, p_max=1.0, comparator=">", threshold=0.0, want="min")
    assert found.status == "CERTIFIED"
    assert found.p_lo <= root <= found.p_hi


@SEEDED
@given(first=st.floats(0.1, 0.3), gap=st.floats(0.15, 0.3))
def test_multiple_crossings_are_all_reported(first, gap) -> None:
    roots = (first, first + gap, first + 2 * gap)

    def evaluate(p: float) -> tuple[float, float]:
        return (p - roots[0]) * (p - roots[1]) * (p - roots[2]), 1e-12

    for want, target in (("min", roots[0]), ("max", None)):
        found = search_level_set(evaluate, p_min=0.0, p_max=1.0, comparator=">", threshold=0.0, want=want)
        assert len(found.all_brackets) == 3
        assert all(lo <= root <= hi for (lo, hi), root in zip(found.all_brackets, roots))
        if target is not None:
            assert found.p_lo <= target <= found.p_hi


@SEEDED
@given(value=st.floats(-3.0, -0.1))
def test_no_sign_change_is_never_universal_without_a_proof(value) -> None:
    def evaluate(p: float) -> tuple[float, float]:
        return value, 0.0

    unproved = search_level_set(evaluate, p_min=0.0, p_max=1.0, comparator=">", threshold=0.0, want="min")
    assert unproved.status == "INCONCLUSIVE_UNVERIFIED"
    assert unproved.failure_reason == "NO_SIGN_CHANGE_AT_SCAN_RESOLUTION"
    proved = search_level_set(
        evaluate, p_min=0.0, p_max=1.0, comparator=">", threshold=0.0, want="min",
        interval_proof_fn=lambda lo, hi: "NOWHERE",
    )
    assert proved.status == "VERIFIED_NOWHERE"
