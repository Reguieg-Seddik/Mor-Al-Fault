"""Run score-preserving shards for threshold-independent validation."""

from __future__ import annotations

import argparse
import hashlib
import math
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
from run_pilot import active_sur_order, active_u_factor_gp_order, active_u_lvgp_order, round_robin_indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, default=ROOT / "experiments" / "threshold_independent_campaign_v1.yaml")
    parser.add_argument("--lock", type=Path, default=ROOT / "experiments" / "threshold_independent_campaign_v1.lock.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scores-output", type=Path, required=True)
    parser.add_argument("--benchmarks", default="M1,M2")
    parser.add_argument("--repeat-start", type=int, default=0)
    parser.add_argument("--repeat-count", type=int)
    return parser.parse_args()


def failure_probability(mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    scale = np.maximum(np.asarray(std, dtype=float), 1.0e-12) * math.sqrt(2.0)
    values = (float(value) for value in np.asarray(mean, dtype=float) / scale)
    return 0.5 * np.fromiter((math.erfc(value) for value in values), dtype=float, count=len(mean))


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=bool)
    positives = int(np.sum(labels))
    if positives == 0:
        return 0.0
    order = np.argsort(-np.asarray(scores, dtype=float), kind="mergesort")
    ranked = labels[order]
    cumulative = np.cumsum(ranked)
    precision = cumulative / np.arange(1, len(ranked) + 1)
    return float(np.sum(precision[ranked]) / positives)


def recall_at_true_prevalence(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=bool)
    positives = int(np.sum(labels))
    if positives == 0:
        return 0.0
    selected = np.argsort(-np.asarray(scores, dtype=float), kind="mergesort")[:positives]
    return float(np.sum(labels[selected]) / positives)


def fit_predict(
    method: str,
    indices: list[int],
    candidate_cont: np.ndarray,
    candidate_cat: np.ndarray,
    candidate_targets: np.ndarray,
    oracle_cont: np.ndarray,
    oracle_cat: np.ndarray,
    evaluation_budget: int,
) -> tuple[np.ndarray, np.ndarray]:
    if method == "lvgp_active_u":
        category_levels = tuple(int(np.max(candidate_cat[:, factor])) + 1 for factor in range(candidate_cat.shape[1]))
        gp = LatentVariableGaussianProcess.fit_budgeted(
            candidate_cont[indices],
            candidate_cat[indices],
            candidate_targets[indices],
            category_levels=category_levels,
            evaluation_budget=evaluation_budget,
        )
    else:
        gp = MixedGaussianProcess.fit_factor_budgeted(
            candidate_cont[indices],
            candidate_cat[indices],
            candidate_targets[indices],
            evaluation_budget=evaluation_budget,
        )
    return gp.predict(oracle_cont, oracle_cat, return_std=True)


def main() -> None:
    args = parse_args()
    verify_lock(args.registry, args.lock)
    if args.output.exists() or args.scores_output.exists():
        raise FileExistsError("Refusing to overwrite threshold-independent shard outputs")
    registry = load_yaml_compatible(args.registry)
    configurations = enumerate_configurations()
    requested = {value.strip().upper() for value in args.benchmarks.split(",") if value.strip()}
    repeats = int(registry["instances_per_benchmark"])
    stop = repeats if args.repeat_count is None else min(repeats, args.repeat_start + args.repeat_count)
    if args.repeat_start < 0 or args.repeat_start >= stop:
        raise ValueError("Invalid repeat interval")
    budgets = [int(value) for value in registry["budgets"]]
    maximum_budget = max(budgets)
    raw_runs: list[dict[str, object]] = []
    score_arrays: dict[str, np.ndarray] = {}

    for benchmark_position, spec in enumerate(registry["benchmarks"]):
        benchmark = str(spec["name"])
        if benchmark.upper() not in requested:
            continue
        hyperprior = load_yaml_compatible(args.registry.parent / str(spec["hyperprior"]))
        for repeat in range(args.repeat_start, stop):
            global_index = benchmark_position * repeats + repeat
            instance_seed = int(spec["instance_seed_base"]) + repeat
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
                    candidate_cont, candidate_cat, candidate_targets, initial, maximum_budget,
                    int(registry["batch_size"]), likelihood_evaluation_budget=int(registry["likelihood_evaluation_budget"]),
                ),
                "balanced_qmc": qmc_order[:maximum_budget],
                "random_continuation": random_completion(
                    initial, len(candidate), maximum_budget, int(registry["random_seed_base"]) + global_index,
                ),
                "factor_sur": active_sur_order(
                    candidate_cont, candidate_cat, candidate_targets, initial, maximum_budget,
                    int(registry["batch_size"]), validation_size=int(registry["sur_validation_size"]),
                    factor_penalties=True, likelihood_evaluation_budget=int(registry["likelihood_evaluation_budget"]),
                ),
                "lvgp_active_u": active_u_lvgp_order(
                    candidate_cont, candidate_cat, candidate_targets, initial, maximum_budget,
                    int(registry["batch_size"]), likelihood_evaluation_budget=int(registry["likelihood_evaluation_budget"]),
                ),
            }
            labels = oracle_targets <= 0.0
            base_key = f"{benchmark.lower()}_{repeat:02d}"
            score_arrays[f"{base_key}_targets"] = oracle_targets.astype(np.float32)
            score_arrays[f"{base_key}_labels"] = labels.astype(np.uint8)
            for budget in budgets:
                methods: dict[str, object] = {}
                for method, order in orders.items():
                    selected = order[:budget]
                    mean, std = fit_predict(
                        method, selected, candidate_cont, candidate_cat, candidate_targets,
                        oracle_cont, oracle_cat, int(registry["likelihood_evaluation_budget"]),
                    )
                    probability = failure_probability(mean, std)
                    physical = classification_metrics(oracle_targets, mean)
                    methods[method] = {
                        "average_precision": average_precision(labels, probability),
                        "recall_at_true_prevalence": recall_at_true_prevalence(labels, probability),
                        "physical_threshold_recall": float(physical["recall"]),
                        "physical_threshold_precision": float(physical["precision"]),
                        "physical_threshold_f1": float(physical["f1"]),
                        "predicted_failure_prevalence": float(physical["predicted_failure_prevalence"]),
                        "failure_prevalence": float(np.mean(labels)),
                        "brier_score": float(np.mean((probability - labels.astype(float)) ** 2)),
                    }
                    prefix = f"{base_key}_b{budget}_{method}"
                    score_arrays[f"{prefix}_mean"] = np.asarray(mean, dtype=np.float32)
                    score_arrays[f"{prefix}_std"] = np.asarray(std, dtype=np.float32)
                    score_arrays[f"{prefix}_failure_probability"] = np.asarray(probability, dtype=np.float32)
                    score_arrays[f"{prefix}_selected_indices"] = np.asarray(selected, dtype=np.int32)
                raw_runs.append(
                    {
                        "benchmark": benchmark,
                        "repeat": repeat,
                        "instance_seed": instance_seed,
                        "instance_parameters": parameters,
                        "pool_skip": pool_skip,
                        "budget": budget,
                        "candidate_count": len(candidate),
                        "oracle_count": len(oracle),
                        "methods": methods,
                    }
                )
            print(f"completed {benchmark} instance {repeat + 1}/{repeats}", flush=True)

    np.savez_compressed(args.scores_output, **score_arrays)
    archive_hash = hashlib.sha256(args.scores_output.read_bytes()).hexdigest()
    dump_json(
        args.output,
        {
            "status": "complete_threshold_independent_shard",
            "registry": registry,
            "score_archive": {
                "path": args.scores_output.name,
                "sha256": archive_hash,
                "array_count": len(score_arrays),
            },
            "raw_runs": raw_runs,
        },
    )
    print(f"wrote {args.output} and {args.scores_output}")


if __name__ == "__main__":
    main()
