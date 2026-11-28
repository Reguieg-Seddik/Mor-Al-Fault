"""Deterministic active-learning acquisition rules used by Paper 1."""

from __future__ import annotations

import numpy as np

from .mixed_gp import MixedGaussianProcess


def normal_cdf(values: np.ndarray) -> np.ndarray:
    """Vectorised normal CDF using a stable rational approximation."""

    x = np.asarray(values, dtype=float)
    absolute = np.abs(x)
    t = 1.0 / (1.0 + 0.2316419 * absolute)
    density = np.exp(-0.5 * absolute**2) / np.sqrt(2.0 * np.pi)
    polynomial = t * (
        0.319381530
        + t
        * (
            -0.356563782
            + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))
        )
    )
    upper = 1.0 - density * polynomial
    return np.where(x >= 0.0, upper, 1.0 - upper)


def u_score(mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.abs(np.asarray(mean)) / (np.asarray(std) + 1.0e-9)


def select_u_exploration_batch(
    candidate_indices: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    *,
    batch_size: int,
    exploration_fraction: float = 0.2,
) -> list[int]:
    """Reserve a fixed share of a U-score batch for maximum variance."""

    candidates = np.asarray(candidate_indices, dtype=int)
    mean = np.asarray(mean, dtype=float)
    std = np.asarray(std, dtype=float)
    if not (len(candidates) == len(mean) == len(std)):
        raise ValueError("Candidates, means and standard deviations must align")
    if not 0.0 <= exploration_fraction <= 1.0:
        raise ValueError("exploration_fraction must lie in [0, 1]")
    take = min(batch_size, len(candidates))
    explore = 0 if take < 2 else max(1, int(np.ceil(exploration_fraction * take)))
    explore = min(explore, take)
    boundary_take = take - explore
    scores = u_score(mean, std)
    boundary_order = np.lexsort((candidates, scores))
    boundary_positions = boundary_order[:boundary_take]
    chosen_positions = list(map(int, boundary_positions))
    chosen_set = set(chosen_positions)
    variance_order = np.lexsort((candidates, -std))
    for position in variance_order:
        position = int(position)
        if position not in chosen_set:
            chosen_positions.append(position)
            chosen_set.add(position)
        if len(chosen_positions) == take:
            break
    return [int(candidates[position]) for position in chosen_positions]


def sur_scores(
    gp: MixedGaussianProcess,
    candidate_cont: np.ndarray,
    candidate_cat: np.ndarray,
    validation_cont: np.ndarray,
    validation_cat: np.ndarray,
    *,
    quadrature_points: int = 5,
) -> np.ndarray:
    """Approximate expected integrated classification uncertainty after one run.

    The update assumes the current GP hyperparameters remain fixed for the
    hypothetical observation. A fixed Gauss--Hermite rule integrates over that
    observation. Lower scores are preferred.
    """

    candidate_mean, candidate_std = gp.predict(
        candidate_cont, candidate_cat, return_std=True
    )
    validation_mean, validation_std = gp.predict(
        validation_cont, validation_cat, return_std=True
    )
    covariance = gp.posterior_covariance(
        validation_cont,
        validation_cat,
        candidate_cont,
        candidate_cat,
    )
    hermite_nodes, hermite_weights = np.polynomial.hermite.hermgauss(quadrature_points)
    normal_nodes = np.sqrt(2.0) * hermite_nodes
    normal_weights = hermite_weights / np.sqrt(np.pi)
    observation_variance = candidate_std**2 + gp.noise * gp.target_scale_**2
    validation_variance = validation_std**2
    scores = np.empty(len(candidate_mean), dtype=float)
    for index in range(len(candidate_mean)):
        denominator = max(float(observation_variance[index]), 1.0e-14)
        cross = covariance[:, index]
        updated_variance = np.maximum(
            validation_variance - cross**2 / denominator,
            gp.jitter * gp.target_scale_**2,
        )
        innovation = cross / np.sqrt(denominator)
        updated_mean = (
            validation_mean[:, None] + innovation[:, None] * normal_nodes[None, :]
        )
        probabilities = normal_cdf(
            -updated_mean / np.sqrt(updated_variance)[:, None]
        )
        uncertainty = probabilities * (1.0 - probabilities)
        scores[index] = float(
            np.mean(np.sum(uncertainty * normal_weights[None, :], axis=1))
        )
    return scores
