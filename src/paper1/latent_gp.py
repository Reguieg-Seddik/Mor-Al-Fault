"""Small, deterministic latent-variable GP for categorical inputs.

This implementation is deliberately budget limited. It anchors each factor's
first level at the origin and its second level on the positive first axis,
removing translation and rotation ambiguity. Hyperparameters and latent
coordinates are selected by a deterministic pattern search with the same
number of likelihood evaluations as the scalar mixed-kernel grid.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def latent_kernel(
    x_cont: np.ndarray,
    x_cat: np.ndarray,
    y_cont: np.ndarray,
    y_cat: np.ndarray,
    embeddings: tuple[np.ndarray, ...],
    *,
    lengthscale: float,
) -> np.ndarray:
    x_cont = np.atleast_2d(np.asarray(x_cont, dtype=float))
    y_cont = np.atleast_2d(np.asarray(y_cont, dtype=float))
    x_cat = np.atleast_2d(np.asarray(x_cat, dtype=int))
    y_cat = np.atleast_2d(np.asarray(y_cat, dtype=int))
    if lengthscale <= 0.0:
        raise ValueError("lengthscale must be positive")
    if len(embeddings) != x_cat.shape[1] or x_cat.shape[1] != y_cat.shape[1]:
        raise ValueError("One embedding is required per categorical factor")
    squared = np.sum(
        ((x_cont[:, None, :] - y_cont[None, :, :]) / lengthscale) ** 2,
        axis=2,
    )
    for factor, coordinates in enumerate(embeddings):
        coordinates = np.asarray(coordinates, dtype=float)
        if np.max(x_cat[:, factor]) >= len(coordinates) or np.max(y_cat[:, factor]) >= len(coordinates):
            raise ValueError("Categorical code exceeds its latent embedding")
        difference = (
            coordinates[x_cat[:, factor]][:, None, :]
            - coordinates[y_cat[:, factor]][None, :, :]
        )
        squared += np.sum(difference**2, axis=2)
    return np.exp(-0.5 * squared)


def _initial_parameters(category_levels: tuple[int, ...]) -> tuple[np.ndarray, list[tuple[str, int, int]]]:
    values = [float(np.log(0.75))]
    specification: list[tuple[str, int, int]] = [("log_lengthscale", -1, -1)]
    for factor, levels in enumerate(category_levels):
        if levels >= 2:
            values.append(0.0)
            specification.append(("log_axis", factor, 1))
        for level in range(2, levels):
            values.extend((0.5, float(np.log(0.8660254038))))
            specification.extend(
                (("x", factor, level), ("log_y", factor, level))
            )
    return np.asarray(values, dtype=float), specification


def _decode_parameters(
    parameters: np.ndarray,
    specification: list[tuple[str, int, int]],
    category_levels: tuple[int, ...],
) -> tuple[float, tuple[np.ndarray, ...]]:
    lengthscale = float(np.exp(np.clip(parameters[0], np.log(0.1), np.log(2.5))))
    embeddings = [np.zeros((levels, 2), dtype=float) for levels in category_levels]
    for value, (kind, factor, level) in zip(parameters[1:], specification[1:]):
        if kind == "log_axis":
            embeddings[factor][level, 0] = np.exp(np.clip(value, np.log(0.1), np.log(2.5)))
        elif kind == "x":
            embeddings[factor][level, 0] = np.clip(value, -2.5, 2.5)
        elif kind == "log_y":
            embeddings[factor][level, 1] = np.exp(np.clip(value, np.log(0.1), np.log(2.5)))
    return lengthscale, tuple(embeddings)


@dataclass(slots=True)
class LatentVariableGaussianProcess:
    lengthscale: float
    embeddings: tuple[np.ndarray, ...]
    noise: float = 1.0e-5
    jitter: float = 1.0e-8
    likelihood_evaluations_: int = field(default=0, init=False)
    x_cont_: np.ndarray = field(init=False, repr=False)
    x_cat_: np.ndarray = field(init=False, repr=False)
    target_mean_: float = field(init=False, repr=False)
    target_scale_: float = field(init=False, repr=False)
    cholesky_: np.ndarray = field(init=False, repr=False)
    alpha_: np.ndarray = field(init=False, repr=False)

    @classmethod
    def fit_budgeted(
        cls,
        x_cont: np.ndarray,
        x_cat: np.ndarray,
        targets: np.ndarray,
        *,
        category_levels: tuple[int, ...],
        evaluation_budget: int = 12,
        noise: float = 1.0e-5,
    ) -> "LatentVariableGaussianProcess":
        if evaluation_budget < 1:
            raise ValueError("evaluation_budget must be positive")
        parameters, specification = _initial_parameters(category_levels)
        steps = np.full(len(parameters), 0.45, dtype=float)

        def evaluate(vector: np.ndarray) -> tuple[float, LatentVariableGaussianProcess]:
            lengthscale, embeddings = _decode_parameters(
                vector, specification, category_levels
            )
            model = cls(lengthscale, embeddings, noise=noise).fit(
                x_cont, x_cat, targets
            )
            standardised = (
                np.asarray(targets, dtype=float) - model.target_mean_
            ) / model.target_scale_
            n = len(standardised)
            nll = (
                0.5 * float(standardised @ model.alpha_)
                + float(np.sum(np.log(np.diag(model.cholesky_))))
                + 0.5 * n * np.log(2.0 * np.pi)
            )
            return nll, model

        best_nll, best_model = evaluate(parameters)
        evaluations = 1
        coordinate = 0
        direction = 1.0
        while evaluations < evaluation_budget:
            proposal = parameters.copy()
            proposal[coordinate] += direction * steps[coordinate]
            nll, model = evaluate(proposal)
            evaluations += 1
            if nll < best_nll:
                parameters = proposal
                best_nll = nll
                best_model = model
            direction *= -1.0
            if direction > 0.0:
                coordinate = (coordinate + 1) % len(parameters)
                if coordinate == 0:
                    steps *= 0.7
        best_model.likelihood_evaluations_ = evaluations
        return best_model

    def fit(
        self,
        x_cont: np.ndarray,
        x_cat: np.ndarray,
        targets: np.ndarray,
    ) -> "LatentVariableGaussianProcess":
        self.x_cont_ = np.asarray(x_cont, dtype=float)
        self.x_cat_ = np.asarray(x_cat, dtype=int)
        targets = np.asarray(targets, dtype=float)
        self.target_mean_ = float(np.mean(targets))
        self.target_scale_ = max(float(np.std(targets)), 1.0e-10)
        standardised = (targets - self.target_mean_) / self.target_scale_
        covariance = latent_kernel(
            self.x_cont_,
            self.x_cat_,
            self.x_cont_,
            self.x_cat_,
            self.embeddings,
            lengthscale=self.lengthscale,
        )
        covariance.flat[:: len(covariance) + 1] += self.noise + self.jitter
        try:
            self.cholesky_ = np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError:
            covariance.flat[:: len(covariance) + 1] += 100.0 * self.jitter
            self.cholesky_ = np.linalg.cholesky(covariance)
        self.alpha_ = np.linalg.solve(
            self.cholesky_.T,
            np.linalg.solve(self.cholesky_, standardised),
        )
        return self

    def predict(
        self,
        x_cont: np.ndarray,
        x_cat: np.ndarray,
        *,
        return_std: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        cross = latent_kernel(
            x_cont,
            x_cat,
            self.x_cont_,
            self.x_cat_,
            self.embeddings,
            lengthscale=self.lengthscale,
        )
        mean = self.target_mean_ + self.target_scale_ * (cross @ self.alpha_)
        if not return_std:
            return mean
        projected = np.linalg.solve(self.cholesky_, cross.T)
        variance = np.maximum(1.0 - np.sum(projected**2, axis=0), self.jitter)
        return mean, self.target_scale_ * np.sqrt(variance)
