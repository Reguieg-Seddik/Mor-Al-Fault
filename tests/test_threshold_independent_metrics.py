import numpy as np

from run_threshold_independent_campaign import (
    average_precision,
    failure_probability,
    recall_at_true_prevalence,
)


def test_failure_probability_is_half_at_zero_mean() -> None:
    probability = failure_probability(np.asarray([0.0]), np.asarray([2.0]))
    assert np.allclose(probability, [0.5])


def test_average_precision_is_one_for_perfect_ranking() -> None:
    labels = np.asarray([True, False, True, False])
    scores = np.asarray([0.9, 0.2, 0.8, 0.1])
    assert average_precision(labels, scores) == 1.0


def test_recall_at_true_prevalence_uses_top_k_equal_to_positive_count() -> None:
    labels = np.asarray([True, False, True, False])
    scores = np.asarray([0.9, 0.8, 0.7, 0.1])
    assert recall_at_true_prevalence(labels, scores) == 0.5
