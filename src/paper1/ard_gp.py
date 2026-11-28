"""Anisotropic (ARD) variant of the per-factor mixed Gaussian process.

An ARD squared-exponential kernel with length scales l_1..l_9 equals the
locked isotropic kernel with unit length scale applied to inputs rescaled as
z_j / l_j. This module therefore reuses MixedGaussianProcess unchanged and only
adds the rescaling and a pattern search over 9 log length scales plus one
log mismatch penalty per active categorical factor.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .mixed_gp import MixedGaussianProcess

LOG_LENGTHSCALE_BOUNDS = (np.log(0.1), np.log(5.0))
LOG_PENALTY_BOUNDS = (np.log(0.02), np.log(3.0))


@dataclass(slots=True)
class ArdMixedGaussianProcess:
    lengthscales: np.ndarray
    category_penalty: np.ndarray
    noise: float = 1.0e-5
    inner_: MixedGaussianProcess = field(init=False, repr=False)
    likelihood_evaluations_: int = field(default=0, init=False)
    negative_log_likelihood_: float = field(default=float("nan"), init=False)

    def _scale(self, x_cont: np.ndarray) -> np.ndarray:
        return np.asarray(x_cont, dtype=float) / self.lengthscales[None, :]

    def fit(self, x_cont: np.ndarray, x_cat: np.ndarray, targets: np.ndarray) -> "ArdMixedGaussianProcess":
        self.inner_ = MixedGaussianProcess(
            lengthscale=1.0, category_penalty=self.category_penalty, noise=self.noise
        ).fit(self._scale(x_cont), x_cat, targets)
        return self

    def predict(self, x_cont: np.ndarray, x_cat: np.ndarray, *, return_std: bool = False):
        return self.inner_.predict(self._scale(x_cont), x_cat, return_std=return_std)

    @classmethod
    def fit_budgeted(
        cls,
        x_cont: np.ndarray,
        x_cat: np.ndarray,
        targets: np.ndarray,
        *,
        evaluation_budget: int = 200,
        noise: float = 1.0e-5,
    ) -> "ArdMixedGaussianProcess":
        """Coordinate pattern search identical in form to fit_factor_budgeted."""

        if evaluation_budget < 1:
            raise ValueError("evaluation_budget must be positive")
        x_cont = np.asarray(x_cont, dtype=float)
        x_cat = np.asarray(x_cat, dtype=int)
        dimension = x_cont.shape[1]
        factor_count = x_cat.shape[1]
        active = [f for f in range(factor_count) if len(np.unique(x_cat[:, f])) > 1]
        parameters = np.asarray(
            [*([np.log(0.75)] * dimension), *([np.log(0.35)] * len(active))], dtype=float
        )
        steps = np.full(len(parameters), 0.55, dtype=float)
        target_array = np.asarray(targets, dtype=float)

        def decode(vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            lengthscales = np.exp(np.clip(vector[:dimension], *LOG_LENGTHSCALE_BOUNDS))
            penalties = np.zeros(factor_count, dtype=float)
            for position, factor in enumerate(active):
                penalties[factor] = np.exp(np.clip(vector[dimension + position], *LOG_PENALTY_BOUNDS))
            return lengthscales, penalties

        def evaluate(vector: np.ndarray) -> tuple[float, "ArdMixedGaussianProcess"]:
            lengthscales, penalties = decode(vector)
            model = cls(lengthscales=lengthscales, category_penalty=penalties, noise=noise).fit(
                x_cont, x_cat, target_array
            )
            inner = model.inner_
            standardised = (target_array - inner.target_mean_) / inner.target_scale_
            n = len(target_array)
            nll = (
                0.5 * float(standardised @ inner.alpha_)
                + float(np.sum(np.log(np.diag(inner.cholesky_))))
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
                parameters, best_nll, best_model = proposal, nll, model
            direction *= -1.0
            if direction > 0.0:
                coordinate = (coordinate + 1) % len(parameters)
                if coordinate == 0:
                    steps *= 0.7
        best_model.likelihood_evaluations_ = evaluations
        best_model.negative_log_likelihood_ = best_nll
        return best_model
