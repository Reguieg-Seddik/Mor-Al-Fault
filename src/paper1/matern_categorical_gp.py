"""Matched Matern-5/2 continuous GP with alternative categorical structures."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def matern52_categorical_kernel(
    x_cont: np.ndarray,
    x_cat: np.ndarray,
    y_cont: np.ndarray,
    y_cat: np.ndarray,
    *,
    continuous_lengthscale: float,
    category_penalty: float | np.ndarray,
    mode: str,
) -> np.ndarray:
    """Product of a Matern-5/2 continuous kernel and a categorical kernel."""
    if continuous_lengthscale <= 0.0:
        raise ValueError("continuous_lengthscale must be positive")
    x_cont = np.atleast_2d(np.asarray(x_cont, dtype=float))
    y_cont = np.atleast_2d(np.asarray(y_cont, dtype=float))
    x_cat = np.atleast_2d(np.asarray(x_cat, dtype=int))
    y_cat = np.atleast_2d(np.asarray(y_cat, dtype=int))
    if x_cont.shape[1] != y_cont.shape[1] or x_cat.shape[1] != y_cat.shape[1]:
        raise ValueError("Input dimensions differ")
    distance = np.sqrt(np.sum(
        ((x_cont[:, None, :] - y_cont[None, :, :]) / continuous_lengthscale) ** 2,
        axis=2,
    ))
    scaled = np.sqrt(5.0) * distance
    continuous = (1.0 + scaled + scaled**2 / 3.0) * np.exp(-scaled)
    mismatch = x_cat[:, None, :] != y_cat[None, :, :]
    if mode == "factor_specific":
        penalties = np.asarray(category_penalty, dtype=float)
        if penalties.shape != (x_cat.shape[1],):
            raise ValueError("One penalty is required per factor")
        categorical = np.exp(-np.sum(mismatch * penalties[None, None, :], axis=2))
    elif mode in {"shared", "factor_one_hot"}:
        categorical = np.exp(-float(category_penalty) * np.sum(mismatch, axis=2))
    elif mode == "configuration":
        categorical = np.exp(-float(category_penalty) * np.any(mismatch, axis=2))
    elif mode == "independent_blocks":
        categorical = (~np.any(mismatch, axis=2)).astype(float)
    else:
        raise ValueError(f"Unknown categorical mode: {mode}")
    return continuous * categorical


@dataclass(slots=True)
class MaternCategoricalGaussianProcess:
    mode: str
    continuous_lengthscale: float
    category_penalty: float | np.ndarray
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
        mode: str,
        evaluation_budget: int = 12,
    ) -> "MaternCategoricalGaussianProcess":
        x_cat = np.asarray(x_cat, dtype=int)
        if mode == "factor_specific":
            active = [index for index in range(x_cat.shape[1]) if len(np.unique(x_cat[:, index])) > 1]
            parameters = np.asarray([np.log(0.75), *([np.log(0.35)] * len(active))])
        elif mode in {"shared", "factor_one_hot", "configuration"}:
            active = []
            parameters = np.log(np.asarray([0.75, 0.35]))
        elif mode == "independent_blocks":
            active = []
            parameters = np.log(np.asarray([0.75]))
        else:
            raise ValueError(f"Unknown categorical mode: {mode}")
        steps = np.full(len(parameters), 0.55)

        def evaluate(vector: np.ndarray) -> tuple[float, MaternCategoricalGaussianProcess]:
            lengthscale = float(np.exp(np.clip(vector[0], np.log(0.1), np.log(2.5))))
            if mode == "factor_specific":
                penalty = np.zeros(x_cat.shape[1])
                for position, factor in enumerate(active, start=1):
                    penalty[factor] = np.exp(np.clip(vector[position], np.log(0.02), np.log(3.0)))
            elif mode == "independent_blocks":
                penalty = 0.0
            else:
                penalty = float(np.exp(np.clip(vector[1], np.log(0.02), np.log(3.0))))
            model = cls(mode=mode, continuous_lengthscale=lengthscale, category_penalty=penalty).fit(
                x_cont, x_cat, targets
            )
            standardised = (np.asarray(targets) - model.target_mean_) / model.target_scale_
            nll = (
                0.5 * float(standardised @ model.alpha_)
                + float(np.sum(np.log(np.diag(model.cholesky_))))
                + 0.5 * len(standardised) * np.log(2.0 * np.pi)
            )
            return nll, model

        best_nll, best_model = evaluate(parameters)
        evaluations = 1
        coordinate, direction = 0, 1.0
        while evaluations < evaluation_budget:
            proposal = parameters.copy()
            proposal[coordinate] += direction * steps[coordinate]
            nll, model = evaluate(proposal)
            evaluations += 1
            if nll < best_nll:
                parameters, best_nll, best_model = proposal, nll, model
            direction *= -1.0
            if direction > 0.0:
                coordinate = (coordinate + 1) % len(parameters)
                if coordinate == 0:
                    steps *= 0.7
        best_model.likelihood_evaluations_ = evaluations
        return best_model

    def fit(self, x_cont: np.ndarray, x_cat: np.ndarray, targets: np.ndarray) -> "MaternCategoricalGaussianProcess":
        self.x_cont_ = np.asarray(x_cont, dtype=float)
        self.x_cat_ = np.asarray(x_cat, dtype=int)
        targets = np.asarray(targets, dtype=float)
        self.target_mean_ = float(np.mean(targets))
        self.target_scale_ = max(float(np.std(targets)), 1.0e-10)
        standardised = (targets - self.target_mean_) / self.target_scale_
        covariance = matern52_categorical_kernel(
            self.x_cont_, self.x_cat_, self.x_cont_, self.x_cat_,
            continuous_lengthscale=self.continuous_lengthscale,
            category_penalty=self.category_penalty, mode=self.mode,
        )
        covariance.flat[:: len(covariance) + 1] += self.noise + self.jitter
        try:
            self.cholesky_ = np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError:
            covariance.flat[:: len(covariance) + 1] += 100.0 * self.jitter
            self.cholesky_ = np.linalg.cholesky(covariance)
        self.alpha_ = np.linalg.solve(self.cholesky_.T, np.linalg.solve(self.cholesky_, standardised))
        return self

    def predict(self, x_cont: np.ndarray, x_cat: np.ndarray, *, return_std: bool = False):
        cross = matern52_categorical_kernel(
            np.asarray(x_cont), np.asarray(x_cat), self.x_cont_, self.x_cat_,
            continuous_lengthscale=self.continuous_lengthscale,
            category_penalty=self.category_penalty, mode=self.mode,
        )
        mean = self.target_mean_ + self.target_scale_ * (cross @ self.alpha_)
        if not return_std:
            return mean
        projected = np.linalg.solve(self.cholesky_, cross.T)
        variance = np.maximum(1.0 - np.sum(projected**2, axis=0), self.jitter)
        return mean, self.target_scale_ * np.sqrt(variance)
