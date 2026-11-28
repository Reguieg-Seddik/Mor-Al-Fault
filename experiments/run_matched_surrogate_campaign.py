"""Run frozen N4 matched-surrogate shards."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from paper1.acquisition import u_score
from paper1.benchmark_instances import make_benchmark_instance
from paper1.config_io import dump_json, load_yaml_compatible
from paper1.gmb import enumerate_configurations
from paper1.matern_categorical_gp import MaternCategoricalGaussianProcess
from paper1.metrics import classification_metrics
from paper1.mixed_gp import MixedGaussianProcess
from paper1.scenario_generator import encode_scenarios, evaluate_scenarios, generate_scenarios
from registry_lock import verify_lock
from run_pilot import round_robin_indices


MODE = {
    "matern_factor_specific": "factor_specific",
    "matern_shared": "shared",
    "matern_configuration": "configuration",
    "matern_independent_blocks": "independent_blocks",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, default=ROOT / "experiments" / "matched_surrogate_campaign_v1.yaml")
    parser.add_argument("--lock", type=Path, default=ROOT / "experiments" / "matched_surrogate_campaign_v1.lock.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmarks", default="M1,M2")
    parser.add_argument("--repeat-start", type=int, default=0)
    parser.add_argument("--repeat-count", type=int)
    return parser.parse_args()


def fit_model(method: str, x_cont: np.ndarray, x_cat: np.ndarray, targets: np.ndarray, evaluations: int):
    if method == "gaussian_factor_bridge":
        return MixedGaussianProcess.fit_factor_budgeted(x_cont, x_cat, targets, evaluation_budget=evaluations)
    return MaternCategoricalGaussianProcess.fit_budgeted(
        x_cont, x_cat, targets, mode=MODE[method], evaluation_budget=evaluations,
    )


def active_order(method: str, x_cont: np.ndarray, x_cat: np.ndarray, targets: np.ndarray,
                 initial: list[int], budget: int, batch_size: int, evaluations: int) -> list[int]:
    selected = list(initial[:budget])
    available = np.ones(len(targets), dtype=bool)
    available[selected] = False
    while len(selected) < budget:
        gp = fit_model(method, x_cont[selected], x_cat[selected], targets[selected], evaluations)
        candidates = np.flatnonzero(available)
        mean, std = gp.predict(x_cont[candidates], x_cat[candidates], return_std=True)
        take = min(batch_size, budget - len(selected))
        chosen = candidates[np.lexsort((candidates, u_score(mean, std)))[:take]].tolist()
        selected.extend(chosen)
        available[chosen] = False
    return selected


def score(method: str, selected: list[int], candidate_cont: np.ndarray, candidate_cat: np.ndarray,
          candidate_targets: np.ndarray, oracle_cont: np.ndarray, oracle_cat: np.ndarray,
          oracle_targets: np.ndarray, evaluations: int, d0: int) -> dict[str, float]:
    gp = fit_model(method, candidate_cont[selected], candidate_cat[selected], candidate_targets[selected], evaluations)
    prediction = gp.predict(oracle_cont, oracle_cat)
    metrics = classification_metrics(oracle_targets, prediction)
    indices = np.asarray(selected)
    metrics["cumulative_failures"] = int(np.sum(candidate_targets[indices] <= 0.0))
    metrics["sequential_failure_yield"] = float(np.mean(candidate_targets[indices[d0:]] <= 0.0))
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
            d0 = int(registry["initial_design_size"])
            initial = round_robin_indices(len(configurations), int(registry["candidate_per_configuration"]))[:d0]
            orders = {
                method: active_order(
                    method, candidate_cont, candidate_cat, candidate_targets, initial, maximum_budget,
                    int(registry["batch_size"]), int(registry["likelihood_evaluation_budget"]),
                ) for method in registry["computed_methods"]
            }
            for budget in budgets:
                methods = {
                    method: score(
                        method, orders[method][:budget], candidate_cont, candidate_cat, candidate_targets,
                        oracle_cont, oracle_cat, oracle_targets,
                        int(registry["likelihood_evaluation_budget"]), d0,
                    ) for method in registry["computed_methods"]
                }
                for alias, source in registry["equivalence_alias"].items():
                    methods[alias] = dict(methods[source])
                rows.append({
                    "benchmark": benchmark, "repeat": repeat, "budget": budget,
                    "instance_parameters": parameters, "methods": methods,
                })
            print(f"completed {benchmark} instance {repeat + 1}/{repeats}", flush=True)
    dump_json(args.output, {"status": "complete_frozen_shard", "registry": registry, "raw_runs": rows})


if __name__ == "__main__":
    main()
