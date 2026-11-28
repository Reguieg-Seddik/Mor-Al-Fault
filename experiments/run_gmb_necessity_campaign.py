"""Run frozen shards of the N3 GMB-necessity experiment."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from paper1.benchmark_instances import make_benchmark_instance
from paper1.config_io import dump_json, load_yaml_compatible
from paper1.gmb import enumerate_configurations
from paper1.metrics import classification_metrics
from paper1.mixed_gp import MixedGaussianProcess
from paper1.scenario_generator import encode_scenarios, evaluate_scenarios, generate_scenarios
from registry_lock import verify_lock
from run_pilot import active_u_factor_gp_order, round_robin_indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, default=ROOT / "experiments" / "gmb_necessity_campaign_v1.yaml")
    parser.add_argument("--lock", type=Path, default=ROOT / "experiments" / "gmb_necessity_campaign_v1.lock.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmarks", default="M1,M2")
    parser.add_argument("--repeat-start", type=int, default=0)
    parser.add_argument("--repeat-count", type=int)
    return parser.parse_args()


def configuration_diagnostics(scenarios: list[object], truth: np.ndarray, prediction: np.ndarray) -> dict[str, float | str]:
    identifiers = np.asarray([item.configuration.identifier for item in scenarios])
    failure_bearing = []
    true_prevalence: dict[str, float] = {}
    predicted_prevalence: dict[str, float] = {}
    recalls: list[float] = []
    zero_recalled = 0
    for identifier in sorted(set(identifiers)):
        mask = identifiers == identifier
        failed = truth[mask] <= 0.0
        predicted_failed = prediction[mask] <= 0.0
        true_prevalence[identifier] = float(np.mean(failed))
        predicted_prevalence[identifier] = float(np.mean(predicted_failed))
        if np.any(failed):
            failure_bearing.append(identifier)
            recall = float(np.sum(failed & predicted_failed) / np.sum(failed))
            recalls.append(recall)
            zero_recalled += int(recall == 0.0)
    true_maximum = max(true_prevalence.values())
    predicted_maximum = max(predicted_prevalence.values())
    true_worst = {key for key, value in true_prevalence.items() if value == true_maximum}
    predicted_worst = {key for key, value in predicted_prevalence.items() if value == predicted_maximum}
    return {
        "failure_bearing_configuration_count": len(failure_bearing),
        "zero_recalled_failure_bearing_configurations": zero_recalled,
        "worst_configuration_recall": min(recalls) if recalls else 1.0,
        "highest_risk_configuration_identified": float(bool(true_worst & predicted_worst)),
        "true_highest_risk_configuration": sorted(true_worst)[0],
        "predicted_highest_risk_configuration": sorted(predicted_worst)[0],
    }


def fit_and_score(
    selected: list[int], candidate_cont: np.ndarray, candidate_cat: np.ndarray,
    candidate_targets: np.ndarray, oracle_scenarios: list[object],
    oracle_cont: np.ndarray, oracle_cat: np.ndarray, oracle_targets: np.ndarray,
    evaluation_budget: int,
) -> dict[str, float | str]:
    start = time.perf_counter()
    gp = MixedGaussianProcess.fit_factor_budgeted(
        candidate_cont[selected], candidate_cat[selected], candidate_targets[selected],
        evaluation_budget=evaluation_budget,
    )
    prediction = gp.predict(oracle_cont, oracle_cat)
    metrics: dict[str, float | str] = classification_metrics(oracle_targets, prediction)
    metrics.update(configuration_diagnostics(oracle_scenarios, oracle_targets, prediction))
    metrics["final_fit_and_prediction_seconds"] = time.perf_counter() - start
    metrics["discovered_failures"] = int(np.sum(candidate_targets[selected] <= 0.0))
    return metrics


def single_structure_ceiling(scenarios: list[object], targets: np.ndarray, identifier: str) -> dict[str, float]:
    ids = np.asarray([item.configuration.identifier for item in scenarios])
    failed = targets <= 0.0
    inside = ids == identifier
    bearing = {ids[index] for index in np.flatnonzero(failed)}
    return {
        "global_failure_recall_ceiling": float(np.sum(failed & inside) / np.sum(failed)) if np.any(failed) else 1.0,
        "failure_bearing_configuration_count": len(bearing),
        "failure_bearing_configurations_outside_structure": len(bearing - {identifier}),
        "aggregate_failure_prevalence_if_outside_is_safe": float(np.mean(failed & inside)),
        "aggregate_failure_prevalence_absolute_error": float(abs(np.mean(failed & inside) - np.mean(failed))),
    }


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
    rows: list[dict[str, object]] = []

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
            hidden = int(registry["hidden_factor_index"])
            rng = np.random.default_rng(int(registry["decorative_seed_base"]) + global_index)
            decorative_candidate = rng.integers(0, int(registry["decorative_factor_levels"]), size=(len(candidate), 1))
            decorative_oracle = rng.integers(0, int(registry["decorative_factor_levels"]), size=(len(oracle), 1))
            representations = {
                "complete_gmb": (candidate_cat, oracle_cat),
                "continuity_omitted": (np.delete(candidate_cat, hidden, axis=1), np.delete(oracle_cat, hidden, axis=1)),
                "decorative_factor": (np.column_stack((candidate_cat, decorative_candidate)), np.column_stack((oracle_cat, decorative_oracle))),
            }
            initial = round_robin_indices(len(configurations), int(registry["candidate_per_configuration"]))[: int(registry["initial_design_size"])]
            orders: dict[str, list[int]] = {}
            order_seconds: dict[str, float] = {}
            for arm, (candidate_representation, _) in representations.items():
                start = time.perf_counter()
                orders[arm] = active_u_factor_gp_order(
                    candidate_cont, candidate_representation, candidate_targets, initial,
                    maximum_budget, int(registry["batch_size"]),
                    likelihood_evaluation_budget=int(registry["likelihood_evaluation_budget"]),
                )
                order_seconds[arm] = time.perf_counter() - start
            for budget in budgets:
                arms = {}
                for arm, (candidate_representation, oracle_representation) in representations.items():
                    metrics = fit_and_score(
                        orders[arm][:budget], candidate_cont, candidate_representation, candidate_targets,
                        oracle, oracle_cont, oracle_representation, oracle_targets,
                        int(registry["likelihood_evaluation_budget"]),
                    )
                    metrics["active_order_seconds_to_max_budget"] = order_seconds[arm]
                    arms[arm] = metrics
                rows.append({
                    "benchmark": benchmark,
                    "repeat": repeat,
                    "budget": budget,
                    "instance_parameters": parameters,
                    "arms": arms,
                    "single_structure_ceiling": single_structure_ceiling(
                        oracle, oracle_targets, str(registry["single_structure_identifier"]),
                    ),
                })
            print(f"completed {benchmark} instance {repeat + 1}/{repeats}", flush=True)
    dump_json(args.output, {"status": "complete_frozen_shard", "registry": registry, "raw_runs": rows})


if __name__ == "__main__":
    main()
