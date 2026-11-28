"""Minimal NumPy implementation of a mixed-input Gaussian process."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def mixed_kernel(
    x_cont: np.ndarray,
    x_cat: np.ndarray,
    y_cont: np.ndarray,
    y_cat: np.ndarray,
    *,
    lengthscale: float = 0.35,
    category_penalty: float | np.ndarray = 0.8,
    variance: float = 1.0,
    ordinal_factors: tuple[int, ...] = (),
) -> np.ndarray:
    x_cont = np.atleast_2d(np.asarray(x_cont, dtype=float))
    y_cont = np.atleast_2d(np.asarray(y_cont, dtype=float))
    x_cat = np.atleast_2d(np.asarray(x_cat, dtype=int))
    y_cat = np.atleast_2d(np.asarray(y_cat, dtype=int))
    if x_cont.shape[1] != y_cont.shape[1]:
        raise ValueError("Continuous input dimensions differ")
    if x_cat.shape[1] != y_cat.shape[1]:
        raise ValueError("Categorical input dimensions differ")
    if lengthscale <= 0.0 or variance <= 0.0:
        raise ValueError("lengthscale and variance must be positive")

    squared_distance = np.sum(
        ((x_cont[:, None, :] - y_cont[None, :, :]) / lengthscale) ** 2,
        axis=2,
    )
    mismatch = x_cat[:, None, :] != y_cat[None, :, :]
    factor_distance = mismatch.astype(float)
    for factor in ordinal_factors:
        if factor < 0 or factor >= x_cat.shape[1]:
            raise ValueError(f"Invalid ordinal factor index: {factor}")
        factor_distance[:, :, factor] = (
            x_cat[:, None, factor] - y_cat[None, :, factor]
        ) ** 2
    penalties = np.asarray(category_penalty, dtype=float)
    if penalties.ndim == 0:
        categorical_distance = float(penalties) * np.sum(factor_distance, axis=2)
    else:
        if penalties.shape != (x_cat.shape[1],):
            raise ValueError("One category penalty is required per categorical factor")
        categorical_distance = np.sum(
            factor_distance * penalties[None, None, :], axis=2
        )
    return variance * np.exp(-0.5 * squared_distance - categorical_distance)


@dataclass(slots=True)
class MixedGaussianProcess:
    lengthscale: float = 0.35
    category_penalty: float | np.ndarray = 0.8
    noise: float = 1.0e-5
    jitter: float = 1.0e-8
    ordinal_factors: tuple[int, ...] = ()
    x_cont_: np.ndarray = field(init=False, repr=False)
    x_cat_: np.ndarray = field(init=False, repr=False)
    target_mean_: float = field(init=False, repr=False)
    target_scale_: float = field(init=False, repr=False)
    cholesky_: np.ndarray = field(init=False, repr=False)
    alpha_: np.ndarray = field(init=False, repr=False)
    likelihood_evaluations_: int = field(default=0, init=False)

    @classmethod
    def fit_grid(
        cls,
        x_cont: np.ndarray,
        x_cat: np.ndarray,
        targets: np.ndarray,
        *,
        lengthscales: tuple[float, ...] = (0.45, 0.75, 1.10, 1.50),
        category_penalties: tuple[float, ...] = (0.10, 0.35, 0.80),
        noise: float = 1.0e-5,
    ) -> "MixedGaussianProcess":
        """Select a small, fixed hyperparameter grid by marginal likelihood.

        The grid is deliberately identical across sampling methods. It is a
        smoke-test implementation, not the final hyperparameter protocol.
        """

        best_model: MixedGaussianProcess | None = None
        best_nll = float("inf")
        target_array = np.asarray(targets, dtype=float)
        for lengthscale in lengthscales:
            for category_penalty in category_penalties:
                model = cls(
                    lengthscale=lengthscale,
                    category_penalty=category_penalty,
                    noise=noise,
                ).fit(x_cont, x_cat, target_array)
                standardised = (target_array - model.target_mean_) / model.target_scale_
                n = len(target_array)
                nll = (
                    0.5 * float(standardised @ model.alpha_)
                    + float(np.sum(np.log(np.diag(model.cholesky_))))
                    + 0.5 * n * np.log(2.0 * np.pi)
                )
                if nll < best_nll:
                    best_nll = nll
                    best_model = model
        if best_model is None:
            raise RuntimeError("Hyperparameter grid was empty")
        best_model.likelihood_evaluations_ = len(lengthscales) * len(category_penalties)
        return best_model

    @classmethod
    def fit_factor_budgeted(
        cls,
        x_cont: np.ndarray,
        x_cat: np.ndarray,
        targets: np.ndarray,
        *,
        evaluation_budget: int = 12,
        noise: float = 1.0e-5,
        ordinal_factors: tuple[int, ...] = (),
    ) -> "MixedGaussianProcess":
        """Fit one mismatch penalty per categorical factor under a fixed budget."""

        if evaluation_budget < 1:
            raise ValueError("evaluation_budget must be positive")
        x_cat = np.asarray(x_cat, dtype=int)
        factor_count = x_cat.shape[1]
        active_factors = [
            factor
            for factor in range(factor_count)
            if len(np.unique(x_cat[:, factor])) > 1
        ]
        parameters = np.asarray(
            [np.log(0.75), *([np.log(0.35)] * len(active_factors))],
            dtype=float,
        )
        steps = np.full(len(parameters), 0.55, dtype=float)

        def evaluate(vector: np.ndarray) -> tuple[float, MixedGaussianProcess]:
            lengthscale = float(
                np.exp(np.clip(vector[0], np.log(0.1), np.log(2.5)))
            )
            penalties = np.zeros(factor_count, dtype=float)
            for position, factor in enumerate(active_factors, start=1):
                penalties[factor] = np.exp(
                    np.clip(vector[position], np.log(0.02), np.log(3.0))
                )
            model = cls(
                lengthscale=lengthscale,
                category_penalty=penalties,
                noise=noise,
                ordinal_factors=ordinal_factors,
            ).fit(x_cont, x_cat, targets)
            target_array = np.asarray(targets, dtype=float)
            standardised = (
                target_array - model.target_mean_
            ) / model.target_scale_
            n = len(target_array)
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
    ) -> "MixedGaussianProcess":
        self.x_cont_ = np.asarray(x_cont, dtype=float)
        self.x_cat_ = np.asarray(x_cat, dtype=int)
        targets = np.asarray(targets, dtype=float)
        self.target_mean_ = float(np.mean(targets))
        self.target_scale_ = float(np.std(targets))
        if self.target_scale_ < 1.0e-10:
            self.target_scale_ = 1.0
        standardised = (targets - self.target_mean_) / self.target_scale_
        covariance = mixed_kernel(
            self.x_cont_, self.x_cat_, self.x_cont_, self.x_cat_,
            lengthscale=self.lengthscale,
            category_penalty=self.category_penalty,
            ordinal_factors=self.ordinal_factors,
        )
        diagonal = self.noise + self.jitter
        covariance.flat[:: covariance.shape[0] + 1] += diagonal
        try:
            self.cholesky_ = np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError:
            covariance.flat[:: covariance.shape[0] + 1] += 100.0 * self.jitter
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
        cross = mixed_kernel(
            np.asarray(x_cont), np.asarray(x_cat), self.x_cont_, self.x_cat_,
            lengthscale=self.lengthscale,
            category_penalty=self.category_penalty,
            ordinal_factors=self.ordinal_factors,
        )
        mean_standardised = cross @ self.alpha_
        mean = self.target_mean_ + self.target_scale_ * mean_standardised
        if not return_std:
            return mean
        projected = np.linalg.solve(self.cholesky_, cross.T)
        variance = np.maximum(1.0 - np.sum(projected * projected, axis=0), self.jitter)
        std = self.target_scale_ * np.sqrt(variance)
        return mean, std

    def posterior_covariance(
        self,
        x_cont: np.ndarray,
        x_cat: np.ndarray,
        y_cont: np.ndarray,
        y_cat: np.ndarray,
    ) -> np.ndarray:
        """Return latent posterior covariance in the original target units."""

        x_cont = np.asarray(x_cont)
        x_cat = np.asarray(x_cat)
        y_cont = np.asarray(y_cont)
        y_cat = np.asarray(y_cat)
        prior = mixed_kernel(
            x_cont,
            x_cat,
            y_cont,
            y_cat,
            lengthscale=self.lengthscale,
            category_penalty=self.category_penalty,
            ordinal_factors=self.ordinal_factors,
        )
        cross_x = mixed_kernel(
            x_cont,
            x_cat,
            self.x_cont_,
            self.x_cat_,
            lengthscale=self.lengthscale,
            category_penalty=self.category_penalty,
            ordinal_factors=self.ordinal_factors,
        )
        cross_y = mixed_kernel(
            y_cont,
            y_cat,
            self.x_cont_,
            self.x_cat_,
            lengthscale=self.lengthscale,
            category_penalty=self.category_penalty,
            ordinal_factors=self.ordinal_factors,
        )
        projected_x = np.linalg.solve(self.cholesky_, cross_x.T)
        projected_y = np.linalg.solve(self.cholesky_, cross_y.T)
        covariance = prior - projected_x.T @ projected_y
        return self.target_scale_**2 * covariance

