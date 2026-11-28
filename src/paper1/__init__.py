"""Paper 1 reduced GMB prototype."""

from .gmb import Configuration, enumerate_configurations
from .latent_gp import LatentVariableGaussianProcess
from .benchmark_instances import make_benchmark_instance, sample_uniform_hyperprior
from .reduced_model import (
    ModelResult,
    PressureReliefFaultModel,
    ReducedFaultModel,
    Scenario,
    make_reduced_model,
)

__all__ = [
    "Configuration",
    "ModelResult",
    "LatentVariableGaussianProcess",
    "PressureReliefFaultModel",
    "ReducedFaultModel",
    "Scenario",
    "enumerate_configurations",
    "make_benchmark_instance",
    "make_reduced_model",
    "sample_uniform_hyperprior",
]

