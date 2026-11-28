"""Versioned sampling of reduced benchmark instances."""

from __future__ import annotations

from typing import Mapping

import numpy as np

from .reduced_model import (
    PressureReliefFaultModel,
    ReducedFaultModel,
    StateDependentStressPathFaultModel,
)


def sample_uniform_hyperprior(
    hyperprior: Mapping[str, object], seed: int
) -> dict[str, float]:
    """Draw one reproducible parameter vector from named uniform ranges."""

    if hyperprior.get("distribution") != "independent_uniform":
        raise ValueError("Only independent_uniform hyperpriors are supported")
    ranges = hyperprior.get("ranges")
    if not isinstance(ranges, dict) or not ranges:
        raise ValueError("Hyperprior must contain a non-empty ranges mapping")
    rng = np.random.default_rng(seed)
    parameters: dict[str, float] = {}
    for name in sorted(ranges):
        bounds = ranges[name]
        if not isinstance(bounds, list) or len(bounds) != 2:
            raise ValueError(f"Invalid bounds for {name!r}")
        lower, upper = map(float, bounds)
        if not lower < upper:
            raise ValueError(f"Bounds for {name!r} must be increasing")
        parameters[name] = float(rng.uniform(lower, upper))
    return parameters


def make_benchmark_instance(
    benchmark: str,
    *,
    instance_seed: int | None = None,
    hyperprior: Mapping[str, object] | None = None,
) -> tuple[ReducedFaultModel, dict[str, float]]:
    """Construct a fixed or sampled benchmark and return its parameters."""

    name = benchmark.upper()
    if name == "M0":
        if instance_seed is not None:
            raise ValueError("M0 instance sampling is not defined yet")
        return ReducedFaultModel(), {}
    if name not in {"M1", "M2"}:
        raise ValueError(f"Unknown reduced benchmark: {benchmark!r}")
    if instance_seed is None:
        model_class = (
            PressureReliefFaultModel
            if name == "M1"
            else StateDependentStressPathFaultModel
        )
        return model_class(), {}
    if hyperprior is None:
        raise ValueError(f"{name} instance sampling requires a hyperprior")
    parameters = sample_uniform_hyperprior(hyperprior, instance_seed)
    model_class = (
        PressureReliefFaultModel
        if name == "M1"
        else StateDependentStressPathFaultModel
    )
    return model_class(**parameters), parameters
