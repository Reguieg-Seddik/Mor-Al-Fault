"""Run shards of the frozen harmonized minimal-method campaign."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from paper1.benchmark_instances import make_benchmark_instance
from paper1.config_io import dump_json, load_yaml_compatible
from paper1.gmb import enumerate_configurations
from paper1.scenario_generator import encode_scenarios, evaluate_scenarios, generate_scenarios
from registry_lock import verify_lock
from run_factorial_ablation import mean_std, random_completion
from run_pilot import (
    active_sur_order,
    active_u_factor_gp_order,
    active_u_lvgp_order,
    evaluate_design,
    round_robin_indices,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, default=ROOT / "experiments" / "minimal_method_campaign_v1.yaml")
    parser.add_argument("--lock", type=Path, default=ROOT / "experiments" / "minimal_method_campaign_v1.lock.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmarks", default="M1,M2")
    parser.add_argument("--repeat-start", type=int, default=0)
    parser.add_argument("--repeat-count", type=int)
    return parser.parse_args()


def enrich_metrics(
    metrics: dict[str, float],
    order: list[int],
    targets: np.ndarray,
    initial_size: int,
) -> dict[str, float]:
    result = dict(metrics)
    selected = np.asarray(order, dtype=int)
    sequential = selected[initial_size:]
    result["initial_failures"] = int(np.sum(targets[selected[:initial_size]] <= 0.0))
    result["cumulative_failures"] = int(np.sum(targets[selected] <= 0.0))
    result["sequential_failure_yield"] = float(np.mean(targets[sequential] <= 0.0)) if len(sequential) else 0.0
    return result


def main() -> None:
    args = parse_args()
    verify_lock(args.registry, args.lock)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite frozen shard: {args.output}")
    registry = load_yaml_compatible(args.registry)
    configurations = enumerate_configurations()
    if len(configurations) != int(registry["configuration_count"]):
        raise RuntimeError("Configuration count mismatch")
    requested = {value.strip().upper() for value in args.benchmarks.split(",") if value.strip()}
    total_repeats = int(registry["instances_per_benchmark"])
    repeat_stop = total_repeats if args.repeat_count is None else min(total_repeats, args.repeat_start + args.repeat_count)
    if args.repeat_start < 0 or args.repeat_start >= repeat_stop:
        raise ValueError("Invalid repeat interval")
    budgets = [int(value) for value in registry["budgets"]]
    maximum_budget = max(budgets)
    raw: list[dict[str, object]] = []

    for benchmark_position, benchmark_spec in enumerate(registry["benchmarks"]):
        benchmark = str(benchmark_spec["name"])
        if benchmark.upper() not in requested:
            continue
        hyperprior = load_yaml_compatible(args.registry.parent / benchmark_spec["hyperprior"])
        for repeat in range(args.repeat_start, repeat_stop):
            global_index = benchmark_position * total_repeats + repeat
            instance_seed = int(benchmark_spec["instance_seed_base"]) + repeat
            pool_skip = int(registry["pool_skip_base"]) + global_index * int(registry["pool_stride"])
            model, parameters = make_benchmark_instance(benchmark, instance_seed=instance_seed, hyperprior=hyperprior)
            candidate = generate_scenarios(
                configurations,
                int(registry["candidate_per_configuration"]),
                skip=pool_skip + 10_000,
                model=model,
                minimum_initial_margin_mpa=float(registry["strict_initial_margin_epsilon_mpa"]),
            )
            oracle = generate_scenarios(
                configurations,
                int(registry["oracle_per_configuration"]),
                skip=pool_skip + 100_000,
                model=model,
                minimum_initial_margin_mpa=float(registry["strict_initial_margin_epsilon_mpa"]),
            )
            candidate_targets = evaluate_scenarios(model, candidate)
            oracle_targets = evaluate_scenarios(model, oracle)
            candidate_cont, candidate_cat, _ = encode_scenarios(candidate, configurations)
            oracle_cont, oracle_cat, _ = encode_scenarios(oracle, configurations)
            qmc_order = round_robin_indices(len(configurations), int(registry["candidate_per_configuration"]))
            initial = qmc_order[: int(registry["initial_design_size"])]
            orders = {
                "minimal_active_u": active_u_factor_gp_order(
                    candidate_cont, candidate_cat, candidate_targets, initial,
                    maximum_budget, int(registry["batch_size"]),
                    likelihood_evaluation_budget=int(registry["likelihood_evaluation_budget"]),
                ),
                "balanced_qmc": qmc_order[:maximum_budget],
                "random_continuation": random_completion(
                    initial, len(candidate), maximum_budget,
                    int(registry["random_seed_base"]) + global_index,
                ),
                "factor_sur": active_sur_order(
                    candidate_cont, candidate_cat, candidate_targets, initial,
                    maximum_budget, int(registry["batch_size"]),
                    validation_size=int(registry["sur_validation_size"]),
                    factor_penalties=True,
                    likelihood_evaluation_budget=int(registry["likelihood_evaluation_budget"]),
                ),
                "lvgp_active_u": active_u_lvgp_order(
                    candidate_cont, candidate_cat, candidate_targets, initial,
                    maximum_budget, int(registry["batch_size"]),
                    likelihood_evaluation_budget=int(registry["likelihood_evaluation_budget"]),
                ),
            }
            initial_hash = hashlib.sha256(np.asarray(initial, dtype=np.int64).tobytes()).hexdigest()
            for budget in budgets:
                methods: dict[str, dict[str, float]] = {}
                for method, order in orders.items():
                    surrogate = "lvgp" if method == "lvgp_active_u" else "factor_mixed"
                    metrics = evaluate_design(
                        order[:budget], candidate, candidate_cont, candidate_cat,
                        candidate_targets, oracle, oracle_cont, oracle_cat, oracle_targets,
                        surrogate=surrogate,
                        lvgp_likelihood_evaluation_budget=int(registry["likelihood_evaluation_budget"]),
                        factor_gp_likelihood_evaluation_budget=int(registry["likelihood_evaluation_budget"]),
                    )
                    methods[method] = enrich_metrics(
                        metrics, order[:budget], candidate_targets,
                        int(registry["initial_design_size"]),
                    )
                initial_counts = {int(metrics["initial_failures"]) for metrics in methods.values()}
                if len(initial_counts) != 1:
                    raise RuntimeError("Methods do not share the same initial design")
                raw.append({
                    "benchmark": benchmark,
                    "repeat": repeat,
                    "instance_seed": instance_seed,
                    "instance_parameters": parameters,
                    "pool_skip": pool_skip,
                    "budget": budget,
                    "candidate_count": len(candidate),
                    "oracle_count": len(oracle),
                    "initial_design_sha256": initial_hash,
                    "methods": methods,
                })
            print(f"completed {benchmark} instance {repeat + 1}/{total_repeats}", flush=True)

    metric_names = tuple(raw[0]["methods"]["minimal_active_u"])
    summary: dict[str, object] = {}
    for benchmark in sorted({str(run["benchmark"]) for run in raw}):
        summary[benchmark] = {}
        for budget in budgets:
            runs = [run for run in raw if run["benchmark"] == benchmark and run["budget"] == budget]
            summary[benchmark][str(budget)] = {
                method: {
                    metric: mean_std([float(run["methods"][method][metric]) for run in runs])
                    for metric in metric_names
                }
                for method in registry["methods"]
            }
    dump_json(args.output, {
        "status": "complete_harmonized_campaign_shard",
        "registry": registry,
        "summary": summary,
        "raw_runs": raw,
    })


if __name__ == "__main__":
    main()
