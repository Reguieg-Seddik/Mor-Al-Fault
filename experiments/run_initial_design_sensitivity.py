"""Run frozen N5 initial-design sensitivity shards."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from paper1.benchmark_instances import make_benchmark_instance
from paper1.config_io import dump_json, load_yaml_compatible
from paper1.gmb import enumerate_configurations
from paper1.latent_gp import LatentVariableGaussianProcess
from paper1.metrics import classification_metrics
from paper1.mixed_gp import MixedGaussianProcess
from paper1.scenario_generator import encode_scenarios, evaluate_scenarios, generate_scenarios
from registry_lock import verify_lock
from run_factorial_ablation import random_completion
from run_pilot import active_sur_order, active_u_factor_gp_order, active_u_lvgp_order


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, default=ROOT / "experiments" / "initial_design_sensitivity_v1.yaml")
    parser.add_argument("--lock", type=Path, default=ROOT / "experiments" / "initial_design_sensitivity_v1.lock.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmarks", default="M1,M2")
    parser.add_argument("--repeat-start", type=int, default=0)
    parser.add_argument("--repeat-count", type=int)
    return parser.parse_args()


def rotated_qmc_order(configuration_count: int, per_configuration: int, offset: int) -> list[int]:
    configuration_order = [(offset + index) % configuration_count for index in range(configuration_count)]
    return [
        configuration * per_configuration + within
        for within in range(per_configuration)
        for configuration in configuration_order
    ]


def score(
    method: str, selected: list[int], candidate_cont: np.ndarray, candidate_cat: np.ndarray,
    candidate_targets: np.ndarray, oracle_cont: np.ndarray, oracle_cat: np.ndarray,
    oracle_targets: np.ndarray, absent_configurations: set[tuple[int, ...]], evaluations: int,
) -> dict[str, float | None]:
    if method == "lvgp_active_u":
        levels = tuple(int(np.max(candidate_cat[:, factor])) + 1 for factor in range(candidate_cat.shape[1]))
        gp = LatentVariableGaussianProcess.fit_budgeted(
            candidate_cont[selected], candidate_cat[selected], candidate_targets[selected],
            category_levels=levels, evaluation_budget=evaluations,
        )
    else:
        gp = MixedGaussianProcess.fit_factor_budgeted(
            candidate_cont[selected], candidate_cat[selected], candidate_targets[selected], evaluation_budget=evaluations,
        )
    prediction = gp.predict(oracle_cont, oracle_cat)
    metrics: dict[str, float | None] = classification_metrics(oracle_targets, prediction)
    if absent_configurations:
        mask = np.asarray([tuple(int(value) for value in row) in absent_configurations for row in oracle_cat])
        metrics["absent_configuration_recall"] = classification_metrics(oracle_targets[mask], prediction[mask])["recall"]
        metrics["absent_oracle_failure_count"] = int(np.sum(oracle_targets[mask] <= 0.0))
    else:
        metrics["absent_configuration_recall"] = None
        metrics["absent_oracle_failure_count"] = 0
    return metrics


def main() -> None:
    args = parse_args()
    verify_lock(args.registry, args.lock)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite frozen shard: {args.output}")
    registry = load_yaml_compatible(args.registry)
    configurations = enumerate_configurations()
    requested = {item.strip().upper() for item in args.benchmarks.split(",") if item.strip()}
    repeats = int(registry["instances_per_benchmark"])
    stop = repeats if args.repeat_count is None else min(repeats, args.repeat_start + args.repeat_count)
    budgets = [int(value) for value in registry["budgets"]]
    maximum_budget = max(budgets)
    rows = []
    for benchmark_position, spec in enumerate(registry["benchmarks"]):
        benchmark = str(spec["name"])
        if benchmark.upper() not in requested:
            continue
        hyperprior = load_yaml_compatible(args.registry.parent / spec["hyperprior"])
        for repeat in range(args.repeat_start, stop):
            global_index = benchmark_position * repeats + repeat
            model, parameters = make_benchmark_instance(
                benchmark, instance_seed=int(spec["instance_seed_base"]) + repeat, hyperprior=hyperprior,
            )
            skip = int(registry["pool_skip_base"]) + global_index * int(registry["pool_stride"])
            candidate = generate_scenarios(
                configurations, int(registry["candidate_per_configuration"]), skip=skip + 10_000,
                model=model, minimum_initial_margin_mpa=float(registry["strict_initial_margin_epsilon_mpa"]),
            )
            oracle = generate_scenarios(
                configurations, int(registry["oracle_per_configuration"]), skip=skip + 100_000,
                model=model, minimum_initial_margin_mpa=float(registry["strict_initial_margin_epsilon_mpa"]),
            )
            candidate_targets = evaluate_scenarios(model, candidate)
            oracle_targets = evaluate_scenarios(model, oracle)
            candidate_cont, candidate_cat, _ = encode_scenarios(candidate, configurations)
            oracle_cont, oracle_cat, _ = encode_scenarios(oracle, configurations)
            qmc_order = rotated_qmc_order(
                len(configurations), int(registry["candidate_per_configuration"]), global_index % len(configurations),
            )
            for d0 in registry["initial_design_sizes"]:
                d0 = int(d0)
                initial = qmc_order[:d0]
                present = {tuple(int(value) for value in candidate_cat[index]) for index in initial}
                all_configurations = {tuple(int(value) for value in row) for row in candidate_cat}
                absent = all_configurations - present
                orders = {
                    "active_u": active_u_factor_gp_order(
                        candidate_cont, candidate_cat, candidate_targets, initial, maximum_budget,
                        int(registry["batch_size"]), likelihood_evaluation_budget=int(registry["likelihood_evaluation_budget"]),
                    ),
                    "balanced_qmc": qmc_order[:maximum_budget],
                    "random_continuation": random_completion(
                        initial, len(candidate), maximum_budget, int(registry["random_seed_base"]) + global_index * 10 + d0,
                    ),
                    "lvgp_active_u": active_u_lvgp_order(
                        candidate_cont, candidate_cat, candidate_targets, initial, maximum_budget,
                        int(registry["batch_size"]), likelihood_evaluation_budget=int(registry["likelihood_evaluation_budget"]),
                    ),
                    "factor_sur": active_sur_order(
                        candidate_cont, candidate_cat, candidate_targets, initial, maximum_budget,
                        int(registry["batch_size"]), validation_size=int(registry["sur_validation_size"]),
                        factor_penalties=True, likelihood_evaluation_budget=int(registry["likelihood_evaluation_budget"]),
                    ),
                }
                for budget in budgets:
                    methods = {
                        method: score(
                            method, order[:budget], candidate_cont, candidate_cat, candidate_targets,
                            oracle_cont, oracle_cat, oracle_targets, absent,
                            int(registry["likelihood_evaluation_budget"]),
                        ) for method, order in orders.items()
                    }
                    rows.append({
                        "benchmark": benchmark, "repeat": repeat, "d0": d0, "budget": budget,
                        "absent_configuration_count": len(absent), "instance_parameters": parameters,
                        "methods": methods,
                    })
            print(f"completed {benchmark} instance {repeat + 1}/{repeats}", flush=True)
    dump_json(args.output, {"status": "complete_frozen_shard", "registry": registry, "raw_runs": rows})


if __name__ == "__main__":
    main()
