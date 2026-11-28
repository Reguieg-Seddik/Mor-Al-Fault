"""Small deterministic NumPy random-forest comparator.

The ensemble variance is a disagreement heuristic, not a calibrated posterior
standard deviation.  This module deliberately avoids an optional scikit-learn
dependency so that the prototype remains executable with NumPy alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class _Node:
    value: float
    feature: int = -1
    threshold: float = 0.0
    left: "_Node | None" = None
    right: "_Node | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.feature < 0


def _one_hot_inputs(
    x_cont: np.ndarray,
    x_cat: np.ndarray,
    category_levels: tuple[int, ...],
) -> np.ndarray:
    x_cont = np.asarray(x_cont, dtype=float)
    x_cat = np.asarray(x_cat, dtype=int)
    if x_cont.ndim != 2 or x_cat.ndim != 2 or len(x_cont) != len(x_cat):
        raise ValueError("Continuous and categorical inputs must be aligned matrices")
    if x_cat.shape[1] != len(category_levels):
        raise ValueError("category_levels does not match the categorical matrix")
    blocks = [x_cont]
    for factor, level_count in enumerate(category_levels):
        if level_count < 1 or np.any((x_cat[:, factor] < 0) | (x_cat[:, factor] >= level_count)):
            raise ValueError(f"Invalid codes for categorical factor {factor}")
        blocks.append(np.eye(level_count, dtype=float)[x_cat[:, factor]])
    return np.concatenate(blocks, axis=1)


class RandomForestRegressor:
    """Bootstrap ensemble of randomised regression trees.

    Each split samples ``max_features`` columns and up to ``threshold_trials``
    random thresholds per column, retaining the split with minimum squared
    error.  Categorical factors are one-hot encoded to avoid artificial ordinal
    relationships.
    """

    def __init__(
        self,
        *,
        n_trees: int = 64,
        max_depth: int = 7,
        min_leaf: int = 2,
        max_features: int | None = None,
        threshold_trials: int = 4,
        random_state: int = 0,
    ) -> None:
        if n_trees < 2 or max_depth < 1 or min_leaf < 1 or threshold_trials < 1:
            raise ValueError("Invalid random-forest hyperparameters")
        self.n_trees = int(n_trees)
        self.max_depth = int(max_depth)
        self.min_leaf = int(min_leaf)
        self.max_features = max_features
        self.threshold_trials = int(threshold_trials)
        self.random_state = int(random_state)
        self.category_levels_: tuple[int, ...] | None = None
        self.trees_: list[_Node] = []

    def fit(
        self,
        x_cont: np.ndarray,
        x_cat: np.ndarray,
        targets: np.ndarray,
        *,
        category_levels: tuple[int, ...] | None = None,
    ) -> "RandomForestRegressor":
        x_cat = np.asarray(x_cat, dtype=int)
        targets = np.asarray(targets, dtype=float)
        if len(targets) < 2 or not np.all(np.isfinite(targets)):
            raise ValueError("At least two finite targets are required")
        if category_levels is None:
            category_levels = tuple(
                int(np.max(x_cat[:, factor])) + 1 for factor in range(x_cat.shape[1])
            )
        self.category_levels_ = tuple(int(value) for value in category_levels)
        features = _one_hot_inputs(x_cont, x_cat, self.category_levels_)
        if len(features) != len(targets):
            raise ValueError("Inputs and targets must have equal length")

        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        for _ in range(self.n_trees):
            bootstrap = rng.integers(0, len(features), size=len(features))
            self.trees_.append(self._grow(features[bootstrap], targets[bootstrap], 0, rng))
        return self

    def _grow(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        depth: int,
        rng: np.random.Generator,
    ) -> _Node:
        node = _Node(value=float(np.mean(targets)))
        if depth >= self.max_depth or len(targets) < 2 * self.min_leaf or np.var(targets) <= 1.0e-14:
            return node

        feature_count = features.shape[1]
        sampled_count = self.max_features or max(1, int(np.sqrt(feature_count)))
        sampled_count = min(sampled_count, feature_count)
        columns = rng.choice(feature_count, size=sampled_count, replace=False)
        best: tuple[float, int, float, np.ndarray] | None = None
        for column in columns:
            values = features[:, column]
            lower = float(np.min(values))
            upper = float(np.max(values))
            if lower == upper:
                continue
            unique = np.unique(values)
            if len(unique) <= self.threshold_trials + 1:
                thresholds = (unique[:-1] + unique[1:]) / 2.0
            else:
                thresholds = rng.uniform(lower, upper, size=self.threshold_trials)
            for threshold in thresholds:
                left = values <= threshold
                left_size = int(np.sum(left))
                if left_size < self.min_leaf or len(targets) - left_size < self.min_leaf:
                    continue
                loss = float(
                    np.sum((targets[left] - np.mean(targets[left])) ** 2)
                    + np.sum((targets[~left] - np.mean(targets[~left])) ** 2)
                )
                candidate = (loss, int(column), float(threshold), left)
                if best is None or candidate[:3] < best[:3]:
                    best = candidate
        if best is None:
            return node
        _, node.feature, node.threshold, left = best
        node.left = self._grow(features[left], targets[left], depth + 1, rng)
        node.right = self._grow(features[~left], targets[~left], depth + 1, rng)
        return node

    @staticmethod
    def _predict_tree(tree: _Node, features: np.ndarray) -> np.ndarray:
        output = np.empty(len(features), dtype=float)
        for row, values in enumerate(features):
            node = tree
            while not node.is_leaf:
                node = node.left if values[node.feature] <= node.threshold else node.right
                assert node is not None
            output[row] = node.value
        return output

    def predict(
        self,
        x_cont: np.ndarray,
        x_cat: np.ndarray,
        *,
        return_std: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        if not self.trees_ or self.category_levels_ is None:
            raise RuntimeError("The random forest has not been fitted")
        features = _one_hot_inputs(x_cont, x_cat, self.category_levels_)
        predictions = np.vstack(
            [self._predict_tree(tree, features) for tree in self.trees_]
        )
        mean = np.mean(predictions, axis=0)
        if not return_std:
            return mean
        # Tree disagreement is deliberately exposed as a heuristic only.
        std = np.std(predictions, axis=0, ddof=1)
        return mean, np.maximum(std, 1.0e-12)
