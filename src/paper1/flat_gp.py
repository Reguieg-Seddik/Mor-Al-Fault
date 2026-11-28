"""Standard Matern GP baselines for flat encodings of categorical geology."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def encode_flat_categories(
    x_cat: np.ndarray,
    *,
    category_levels: tuple[int, ...],
    encoding: str,
) -> np.ndarray:
    """Encode categorical factors without a learned per-factor mismatch kernel."""

    x_cat = np.atleast_2d(np.asarray(x_cat, dtype=int))
    if x_cat.shape[1] != len(category_levels):
        raise ValueError("One level count is required per categorical factor")
    for factor, levels in enumerate(category_levels):
        if levels < 1 or np.any(x_cat[:, factor] < 0) or np.any(x_cat[:, factor] >= levels):
            raise ValueError("Categorical code is outside the declared levels")

    if encoding == "factor_one_hot":
        return np.concatenate(
            [np.eye(levels, dtype=float)[x_cat[:, factor]] for factor, levels in enumerate(category_levels)],
            axis=1,
        )
    if encoding == "configuration_one_hot":
        identifiers = np.ravel_multi_index(x_cat.T, category_levels)
        return np.eye(int(np.prod(category_levels)), dtype=float)[identifiers]
    if encoding == "integer":
        denominators = np.maximum(np.asarray(category_levels, dtype=float) - 1.0, 1.0)
        return x_cat.astype(float) / denominators[None, :]
    raise ValueError(f"Unknown flat categorical encoding: {encoding!r}")


def matern52_flat_kernel(
    x_cont: np.ndarray,
    x_flat: np.ndarray,
    y_cont: np.ndarray,
    y_flat: np.ndarray,
    *,
    continuous_lengthscale: float,
    flat_lengthscale: float,
) -> np.ndarray:
    """Isotropic Matern-5/2 kernel with separate continuous/encoded scales."""

    if continuous_lengthscale <= 0.0 or flat_lengthscale <= 0.0:
        raise ValueError("Length scales must be positive")
    x_cont = np.atleast_2d(np.asarray(x_cont, dtype=float))
    y_cont = np.atleast_2d(np.asarray(y_cont, dtype=float))
    x_flat = np.atleast_2d(np.asarray(x_flat, dtype=float))
    y_flat = np.atleast_2d(np.asarray(y_flat, dtype=float))
    if x_cont.shape[1] != y_cont.shape[1] or x_flat.shape[1] != y_flat.shape[1]:
        raise ValueError("Input dimensions differ")
    squared_distance = np.sum(
        ((x_cont[:, None, :] - y_cont[None, :, :]) / continuous_lengthscale) ** 2,
        axis=2,
    )
    squared_distance += np.sum(
        ((x_flat[:, None, :] - y_flat[None, :, :]) / flat_lengthscale) ** 2,
        axis=2,
    )
    distance = np.sqrt(np.maximum(squared_distance, 0.0))
    scaled = np.sqrt(5.0) * distance
    return (1.0 + scaled + scaled**2 / 3.0) * np.exp(-scaled)


@dataclass(slots=True)
class FlatMaternGaussianProcess:
    encoding: str
    category_levels: tuple[int, ...]
    continuous_lengthscale: float
    flat_lengthscale: float
    noise: float = 1.0e-5
    jitter: float = 1.0e-8
    likelihood_evaluations_: int = field(default=0, init=False)
    x_cont_: np.ndarray = field(init=False, repr=False)
    x_flat_: np.ndarray = field(init=False, repr=False)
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
        encoding: str,
        category_levels: tuple[int, ...],
        evaluation_budget: int = 12,
        noise: float = 1.0e-5,
    ) -> "FlatMaternGaussianProcess":
        if evaluation_budget < 1:
            raise ValueError("evaluation_budget must be positive")
        parameters = np.log(np.asarray([0.75, 0.75], dtype=float))
        steps = np.asarray([0.55, 0.55], dtype=float)

        def evaluate(vector: np.ndarray) -> tuple[float, FlatMaternGaussianProcess]:
            scales = np.exp(np.clip(vector, np.log(0.08), np.log(4.0)))
            model = cls(
                encoding=encoding,
                category_levels=category_levels,
                continuous_lengthscale=float(scales[0]),
                flat_lengthscale=float(scales[1]),
                noise=noise,
            ).fit(x_cont, x_cat, targets)
            standardised = (np.asarray(targets, dtype=float) - model.target_mean_) / model.target_scale_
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
    ) -> "FlatMaternGaussianProcess":
        self.x_cont_ = np.asarray(x_cont, dtype=float)
        self.x_flat_ = encode_flat_categories(
            x_cat, category_levels=self.category_levels, encoding=self.encoding
        )
        targets = np.asarray(targets, dtype=float)
        self.target_mean_ = float(np.mean(targets))
        self.target_scale_ = max(float(np.std(targets)), 1.0e-10)
        standardised = (targets - self.target_mean_) / self.target_scale_
        covariance = matern52_flat_kernel(
            self.x_cont_, self.x_flat_, self.x_cont_, self.x_flat_,
            continuous_lengthscale=self.continuous_lengthscale,
            flat_lengthscale=self.flat_lengthscale,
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
        x_flat = encode_flat_categories(
            x_cat, category_levels=self.category_levels, encoding=self.encoding
        )
        cross = matern52_flat_kernel(
            np.asarray(x_cont, dtype=float), x_flat, self.x_cont_, self.x_flat_,
            continuous_lengthscale=self.continuous_lengthscale,
            flat_lengthscale=self.flat_lengthscale,
        )
        mean = self.target_mean_ + self.target_scale_ * (cross @ self.alpha_)
        if not return_std:
            return mean
        projected = np.linalg.solve(self.cholesky_, cross.T)
        variance = np.maximum(1.0 - np.sum(projected**2, axis=0), self.jitter)
        return mean, self.target_scale_ * np.sqrt(variance)
