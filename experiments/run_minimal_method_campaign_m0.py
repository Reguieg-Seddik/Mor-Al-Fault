"""Run the harmonized minimal-method campaign on sampled M0 instances.

Thin wrapper around run_minimal_method_campaign.py. The locked source files
are not modified: M0 instance sampling is supplied here by drawing the shared
pressure-amplitude and stress-path scales from an M0 hyperprior and passing
them to the monotone ReducedFaultModel.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import run_minimal_method_campaign as base
from paper1.benchmark_instances import make_benchmark_instance as _locked_factory
from paper1.benchmark_instances import sample_uniform_hyperprior
from paper1.reduced_model import ReducedFaultModel


def make_instance(benchmark, *, instance_seed=None, hyperprior=None):
    if str(benchmark).upper() == "M0":
        if instance_seed is None or hyperprior is None:
            raise ValueError("Sampled M0 instances require a seed and a hyperprior")
        parameters = sample_uniform_hyperprior(hyperprior, instance_seed)
        return ReducedFaultModel(**parameters), parameters
    return _locked_factory(benchmark, instance_seed=instance_seed, hyperprior=hyperprior)


base.make_benchmark_instance = make_instance

if __name__ == "__main__":
    base.main()
