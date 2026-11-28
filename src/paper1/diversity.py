"""Pre-specified mixed distance and constrained-maximin batch selection."""

from __future__ import annotations

import numpy as np


def mixed_distance_matrix(
    x_cont: np.ndarray,
    x_cat: np.ndarray,
    y_cont: np.ndarray,
    y_cat: np.ndarray,
    *,
    alpha: float = 0.5,
) -> np.ndarray:
    """Compute weighted-Hamming plus RMS-continuous distance.

    Continuous inputs must already be scaled to their pre-specified conditional
    physical ranges. The implementation follows equations d_cat--d_mix in the
    manuscript. All current prototype variables are active in every scenario.
    """

    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between zero and one")
    x_cont = np.atleast_2d(np.asarray(x_cont, dtype=float))
    y_cont = np.atleast_2d(np.asarray(y_cont, dtype=float))
    x_cat = np.atleast_2d(np.asarray(x_cat, dtype=int))
    y_cat = np.atleast_2d(np.asarray(y_cat, dtype=int))
    if x_cont.shape[1] != y_cont.shape[1]:
        raise ValueError("Continuous input dimensions differ")
    if x_cat.shape[1] != y_cat.shape[1]:
        raise ValueError("Categorical input dimensions differ")

    continuous = np.sqrt(
        np.mean((x_cont[:, None, :] - y_cont[None, :, :]) ** 2, axis=2)
    )
    categorical = np.mean(x_cat[:, None, :] != y_cat[None, :, :], axis=2)
    return alpha * categorical + (1.0 - alpha) * continuous


def constrained_maximin_batch(
    candidate_indices: np.ndarray,
    acquisition_score: np.ndarray,
    x_cont: np.ndarray,
    x_cat: np.ndarray,
    evaluated_indices: list[int],
    *,
    batch_size: int,
    alpha: float = 0.5,
    shortlist_multiplier: int = 20,
) -> list[int]:
    """Choose a deterministic quality-constrained maximin batch.

    Lower acquisition scores are better. The first point is the best candidate;
    subsequent points maximise distance to both the evaluated design and the
    partial batch. Ties are resolved by acquisition rank, then global index.
    """

    candidate_indices = np.asarray(candidate_indices, dtype=int)
    acquisition_score = np.asarray(acquisition_score, dtype=float)
    if len(candidate_indices) != len(acquisition_score):
        raise ValueError("One acquisition score is required per candidate")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    take = min(batch_size, len(candidate_indices))
    shortlist_size = min(shortlist_multiplier * take, len(candidate_indices))
    ranked_positions = np.lexsort((candidate_indices, acquisition_score))
    shortlist = candidate_indices[ranked_positions[:shortlist_size]]
    rank = {int(index): order for order, index in enumerate(shortlist)}

    selected = [int(shortlist[0])]
    remaining = set(int(index) for index in shortlist[1:])
    reference = list(dict.fromkeys([*evaluated_indices, *selected]))

    while len(selected) < take:
        ordered_remaining = np.asarray(sorted(remaining), dtype=int)
        reference_array = np.asarray(reference, dtype=int)
        distances = mixed_distance_matrix(
            x_cont[ordered_remaining],
            x_cat[ordered_remaining],
            x_cont[reference_array],
            x_cat[reference_array],
            alpha=alpha,
        )
        minimum_distance = np.min(distances, axis=1)
        best_distance = float(np.max(minimum_distance))
        tied = ordered_remaining[np.isclose(minimum_distance, best_distance)]
        chosen = min((int(index) for index in tied), key=lambda index: (rank[index], index))
        selected.append(chosen)
        reference.append(chosen)
        remaining.remove(chosen)
    return selected

