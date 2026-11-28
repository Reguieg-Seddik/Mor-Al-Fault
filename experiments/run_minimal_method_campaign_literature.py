"""Run the harmonized five-method campaign on literature-based benchmarks L1-L3.

Thin wrapper around run_minimal_method_campaign.py, as for M0: the locked
runner is not modified; benchmark instances are drawn from a hyperprior and
passed to the published-formulation models of paper1.literature_models.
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
from paper1.literature_models import LITERATURE_MODELS


def make_instance(benchmark, *, instance_seed=None, hyperprior=None):
    name = str(benchmark).upper()
    if name in LITERATURE_MODELS:
        if instance_seed is None or hyperprior is None:
            raise ValueError("Literature benchmark instances require a seed and a hyperprior")
        parameters = sample_uniform_hyperprior(hyperprior, instance_seed)
        return LITERATURE_MODELS[name](**parameters), parameters
    return _locked_factory(benchmark, instance_seed=instance_seed, hyperprior=hyperprior)


base.make_benchmark_instance = make_instance

if __name__ == "__main__":
    base.main()
