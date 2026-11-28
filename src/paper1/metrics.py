"""Evaluation metrics on an untouched oracle pool."""

from __future__ import annotations

import numpy as np

from .gmb import DIMENSION_ORDER


def classification_metrics(truth_margin: np.ndarray, predicted_margin: np.ndarray) -> dict[str, float]:
    truth = np.asarray(truth_margin) <= 0.0
    predicted = np.asarray(predicted_margin) <= 0.0
    true_positive = int(np.sum(truth & predicted))
    false_positive = int(np.sum(~truth & predicted))
    false_negative = int(np.sum(truth & ~predicted))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "failure_prevalence": float(np.mean(truth)),
        "predicted_failure_prevalence": float(np.mean(predicted)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pf_absolute_error": float(abs(np.mean(predicted) - np.mean(truth))),
    }


def boundary_error(
    truth_margin: np.ndarray,
    predicted_margin: np.ndarray,
    *,
    epsilon_mpa: float = 0.75,
) -> float:
    truth_margin = np.asarray(truth_margin)
    predicted_margin = np.asarray(predicted_margin)
    band = np.abs(truth_margin) <= epsilon_mpa
    if not np.any(band):
        return float("nan")
    return float(np.mean((truth_margin[band] <= 0.0) != (predicted_margin[band] <= 0.0)))


def family_discovery_metrics(
    oracle_scenarios: list[object],
    oracle_margin: np.ndarray,
    design_scenarios: list[object],
    design_margin: np.ndarray,
    *,
    minimum_oracle_failures: int = 20,
    relative_risk_threshold: float = 2.0,
) -> dict[str, float]:
    """Measure discovery separately across each predeclared family system."""

    oracle_failed = np.asarray(oracle_margin) <= 0.0
    design_failed = np.asarray(design_margin) <= 0.0
    global_prevalence = float(np.mean(oracle_failed))
    eligible = discovered_eligible = critical = discovered_critical = 0

    for dimension in DIMENSION_ORDER:
        levels = sorted({getattr(s.configuration, dimension) for s in oracle_scenarios})
        for level in levels:
            oracle_mask = np.asarray(
                [getattr(s.configuration, dimension) == level for s in oracle_scenarios]
            )
            failure_count = int(np.sum(oracle_failed & oracle_mask))
            if failure_count < minimum_oracle_failures:
                continue
            eligible += 1
            design_mask = np.asarray(
                [getattr(s.configuration, dimension) == level for s in design_scenarios]
            )
            was_discovered = bool(np.any(design_failed & design_mask))
            discovered_eligible += int(was_discovered)
            family_prevalence = float(np.mean(oracle_failed[oracle_mask]))
            if family_prevalence >= relative_risk_threshold * global_prevalence:
                critical += 1
                discovered_critical += int(was_discovered)

    return {
        "failure_bearing_family_count": float(eligible),
        "failure_bearing_family_coverage": discovered_eligible / eligible if eligible else 1.0,
        "critical_family_count": float(critical),
        "critical_families_missed": float(critical - discovered_critical),
        "critical_family_recall": discovered_critical / critical if critical else 1.0,
    }

