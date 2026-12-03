"""Seeded properties of the paired-antithetic ensemble estimator."""
from __future__ import annotations

import random
import statistics

from hypothesis import given, settings, strategies as st

from invar_agent.research.query_algebra import OnlineWelford, evaluate_ensemble_pairs

SEEDED = settings(max_examples=60, deadline=None, derandomize=True)


@SEEDED
@given(seed=st.integers(0, 10**6), offset=st.sampled_from([0.0, 1e6, 1e12]), split=st.integers(1, 499))
def test_welford_chan_matches_two_pass_variance(seed, offset, split) -> None:
    rng = random.Random(seed)
    data = [offset + rng.gauss(0.0, 3.0) for _ in range(500)]
    left, right = OnlineWelford(), OnlineWelford()
    for v in data[:split]:
        left.update(v)
    for v in data[split:]:
        right.update(v)
    centred = [v - offset for v in data]
    truth = statistics.variance(centred)
    assert abs(left.merge(right).variance() - truth) <= 1e-3 * truth


@SEEDED
@given(seed=st.integers(0, 10**6), mean=st.floats(-5.0, 5.0), sigma=st.floats(0.2, 4.0))
def test_gaussian_intervals_cover_the_truth(seed, mean, sigma) -> None:
    rng = random.Random(seed)
    pairs = []
    for _ in range(2000):
        z = rng.gauss(0.0, 1.0)
        pairs.append((mean + sigma * z, mean - sigma * z))
    for aggregator, truth, threshold in (
        ("MEAN", mean, None), ("VARIANCE", sigma**2, None), ("STD", sigma, None),
        ("PROB", 0.5, lambda v: v > mean),
    ):
        result = evaluate_ensemble_pairs(pairs, aggregator=aggregator, threshold_fn=threshold)
        assert abs(result.estimate - truth) <= result.halfwidth + 1e-9


def test_infinite_variance_samples_are_flagged_unreliable() -> None:
    flagged = 0
    for seed in range(40):
        rng = random.Random(seed)
        pairs = [(rng.paretovariate(1.05), rng.paretovariate(1.05)) for _ in range(4000)]
        flagged += not evaluate_ensemble_pairs(pairs, aggregator="VARIANCE").reliable
    assert flagged == 40


def test_too_few_pairs_is_unreliable() -> None:
    result = evaluate_ensemble_pairs([(1.0, -1.0)] * 63)
    assert not result.reliable and result.failure_reason == "STATISTICAL_ESTIMATOR_UNRELIABLE:insufficient_pairs"
