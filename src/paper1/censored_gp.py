"""Approximate GP prediction under free upper-censoring inequalities."""

from __future__ import annotations

from math import erf, exp, pi, sqrt

import numpy as np

from .mixed_gp import MixedGaussianProcess, mixed_kernel


def _normal_pdf(value: float) -> float:
    return exp(-0.5 * value * value) / sqrt(2.0 * pi)


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + erf(value / sqrt(2.0)))


def predict_with_upper_censors(
    gp: MixedGaussianProcess,
    query_cont: np.ndarray,
    query_cat: np.ndarray,
    censor_cont: np.ndarray,
    censor_cat: np.ndarray,
    upper_bounds: np.ndarray,
    *,
    return_std: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Sequential moment matching for events f(x_c) <= upper_bound.

    This is an assumed-density approximation to a truncated multivariate
    Gaussian posterior. Bounds are inequalities, not pseudo-observations.
    """
    query_cont = np.asarray(query_cont, dtype=float)
    query_cat = np.asarray(query_cat, dtype=int)
    censor_cont = np.asarray(censor_cont, dtype=float)
    censor_cat = np.asarray(censor_cat, dtype=int)
    upper_bounds = np.asarray(upper_bounds, dtype=float)
    if len(censor_cont) == 0:
        return gp.predict(query_cont, query_cat, return_std=return_std)
    if len(censor_cont) != len(upper_bounds):
        raise ValueError("One upper bound is required per censored input")

    def kernel(a_cont, a_cat, b_cont, b_cat):
        return mixed_kernel(
            a_cont, a_cat, b_cont, b_cat,
            lengthscale=gp.lengthscale,
            category_penalty=gp.category_penalty,
            ordinal_factors=gp.ordinal_factors,
        )

    train_censor = kernel(gp.x_cont_, gp.x_cat_, censor_cont, censor_cat)
    projected_censor = np.linalg.solve(gp.cholesky_, train_censor)
    censor_mean = train_censor.T @ gp.alpha_
    censor_cov = kernel(censor_cont, censor_cat, censor_cont, censor_cat) - projected_censor.T @ projected_censor
    censor_cov.flat[:: len(censor_cov) + 1] += gp.jitter

    train_query = kernel(gp.x_cont_, gp.x_cat_, query_cont, query_cat)
    projected_query = np.linalg.solve(gp.cholesky_, train_query)
    query_mean = train_query.T @ gp.alpha_
    query_var = np.maximum(1.0 - np.sum(projected_query**2, axis=0), gp.jitter)
    query_censor = kernel(query_cont, query_cat, censor_cont, censor_cat) - projected_query.T @ projected_censor
    bounds = (upper_bounds - gp.target_mean_) / gp.target_scale_

    for index in range(len(bounds)):
        variance = max(float(censor_cov[index, index]), gp.jitter)
        standard_deviation = sqrt(variance)
        alpha = float((bounds[index] - censor_mean[index]) / standard_deviation)
        probability = max(_normal_cdf(alpha), 1.0e-12)
        ratio = _normal_pdf(alpha) / probability
        conditioned_mean = float(censor_mean[index] - standard_deviation * ratio)
        conditioned_variance = max(
            variance * (1.0 - alpha * ratio - ratio * ratio), gp.jitter
        )
        mean_coefficient = (conditioned_mean - censor_mean[index]) / variance
        variance_coefficient = (variance - conditioned_variance) / (variance * variance)
        censor_column = censor_cov[:, index].copy()
        censor_row = censor_cov[index, :].copy()
        query_column = query_censor[:, index].copy()
        censor_mean += censor_column * mean_coefficient
        query_mean += query_column * mean_coefficient
        censor_cov -= np.outer(censor_column, censor_row) * variance_coefficient
        query_var -= query_column * query_column * variance_coefficient
        query_censor -= np.outer(query_column, censor_row) * variance_coefficient
        censor_cov = 0.5 * (censor_cov + censor_cov.T)

    mean = gp.target_mean_ + gp.target_scale_ * query_mean
    if not return_std:
        return mean
    std = gp.target_scale_ * np.sqrt(np.maximum(query_var, gp.jitter))
    return mean, std
