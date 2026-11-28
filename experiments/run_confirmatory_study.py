"""Execute the locked reduced-benchmark confirmatory study exactly once."""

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
from paper1.scenario_generator import encode_scenarios, evaluate_scenarios, generate_scenarios
from registry_lock import verify_lock
from run_pilot import active_u_factor_gp_order, evaluate_design, round_robin_indices


def mean_std(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(array)),
        "std": float(np.std(array, ddof=1)),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
    }


def paired_bootstrap_interval(
    differences: np.ndarray, *, resamples: int, seed: int
) -> list[float]:
    rng = np.random.default_rng(seed)
    means = np.empty(resamples, dtype=float)
    for start in range(0, resamples, 2000):
        count = min(2000, resamples - start)
        indices = rng.integers(0, len(differences), size=(count, len(differences)))
        means[start : start + count] = np.mean(differences[indices], axis=1)
    return [float(value) for value in np.quantile(means, [0.025, 0.975])]


def sign_flip_pvalue(
    differences: np.ndarray, *, permutations: int, seed: int
) -> float:
    observed = float(np.mean(differences))
    rng = np.random.default_rng(seed)
    exceedances = 0
    completed = 0
    while completed < permutations:
        count = min(5000, permutations - completed)
        signs = rng.choice((-1.0, 1.0), size=(count, len(differences)))
        permuted = np.mean(signs * differences, axis=1)
        exceedances += int(np.sum(permuted >= observed - 1.0e-15))
        completed += count
    return (exceedances + 1.0) / (permutations + 1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--registry",
        type=Path,
        default=ROOT / "experiments" / "confirmatory_registry_v1.yaml",
    )
    parser.add_argument(
        "--lock",
        type=Path,
        default=ROOT / "experiments" / "confirmatory_registry_v1.lock.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "confirmatory_v1_results.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    verify_lock(args.registry, args.lock)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite confirmatory output: {args.output}")
    registry = load_yaml_compatible(args.registry)
    configurations = enumerate_configurations(
        fixed_states=registry["fixed_categorical_states"]
    )
    if len(configurations) != int(registry["configuration_count"]):
        raise RuntimeError("Configuration registry mismatch")
    budgets = [int(value) for value in registry["budgets"]]
    maximum_budget = max(budgets)
    raw: list[dict[str, object]] = []
    global_index = 0
    for benchmark_spec in registry["benchmarks"]:
        benchmark = benchmark_spec["name"]
        hyperprior = load_yaml_compatible(
            args.registry.parent / benchmark_spec["hyperprior"]
        )
        for repeat in range(int(registry["instances_per_benchmark"])):
            instance_seed = int(benchmark_spec["instance_seed_base"]) + repeat
            pool_skip = int(registry["pool_skip_base"]) + global_index * int(
                registry["pool_stride"]
            )
            model, parameters = make_benchmark_instance(
                benchmark, instance_seed=instance_seed, hyperprior=hyperprior
            )
            candidate = generate_scenarios(
                configurations,
                int(registry["candidate_per_configuration"]),
                skip=pool_skip + 10_000,
                model=model,
            )
            oracle = generate_scenarios(
                configurations,
                int(registry["oracle_per_configuration"]),
                skip=pool_skip + 100_000,
                model=model,
            )
            candidate_targets = evaluate_scenarios(model, candidate)
            oracle_targets = evaluate_scenarios(model, oracle)
            candidate_cont, candidate_cat, _ = encode_scenarios(candidate, configurations)
            oracle_cont, oracle_cat, _ = encode_scenarios(oracle, configurations)
            qmc_order = round_robin_indices(
                len(configurations), int(registry["candidate_per_configuration"])
            )
            initial = qmc_order[: int(registry["initial_design_size"])]
            rng = np.random.default_rng(
                int(registry["random_design_seed_base"]) + global_index
            )
            random_order = rng.permutation(len(candidate)).tolist()
            start = time.perf_counter()
            active_order = active_u_factor_gp_order(
                candidate_cont,
                candidate_cat,
                candidate_targets,
                initial,
                maximum_budget,
                int(registry["batch_size"]),
                likelihood_evaluation_budget=int(
                    registry["factor_gp_likelihood_evaluation_budget"]
                ),
            )
            selection_seconds = time.perf_counter() - start
            for budget in budgets:
                designs = {
                    "active_u_factor_gp": active_order[:budget],
                    "qmc_factor_gp": qmc_order[:budget],
                    "random_factor_gp": random_order[:budget],
                }
                methods = {
                    name: evaluate_design(
                        indices,
                        candidate,
                        candidate_cont,
                        candidate_cat,
                        candidate_targets,
                        oracle,
                        oracle_cont,
                        oracle_cat,
                        oracle_targets,
                        surrogate="factor_mixed",
                        factor_gp_likelihood_evaluation_budget=int(
                            registry["factor_gp_likelihood_evaluation_budget"]
                        ),
                    )
                    for name, indices in designs.items()
                }
                raw.append(
                    {
                        "benchmark": benchmark,
                        "repeat": repeat,
                        "instance_seed": instance_seed,
                        "instance_parameters": parameters,
                        "pool_skip": pool_skip,
                        "budget": budget,
                        "rho": budget / len(configurations),
                        "oracle_failure_prevalence": float(
                            np.mean(oracle_targets <= 0.0)
                        ),
                        "active_selection_seconds_at_maximum_budget": selection_seconds,
                        "methods": methods,
                    }
                )
            global_index += 1

    metric_names = tuple(raw[0]["methods"]["active_u_factor_gp"])
    summary: dict[str, object] = {}
    for benchmark_spec in registry["benchmarks"]:
        benchmark = benchmark_spec["name"]
        summary[benchmark] = {}
        for budget in budgets:
            runs = [
                run
                for run in raw
                if run["benchmark"] == benchmark and run["budget"] == budget
            ]
            summary[benchmark][str(budget)] = {
                method: {
                    metric: mean_std(
                        [float(run["methods"][method][metric]) for run in runs]
                    )
                    for metric in metric_names
                }
                for method in registry["methods"]
            }

    primary = registry["primary_analysis"]
    primary_runs = [run for run in raw if run["budget"] == int(primary["budget"])]
    differences = np.asarray(
        [
            float(run["methods"]["active_u_factor_gp"][primary["endpoint"]])
            - float(run["methods"]["qmc_factor_gp"][primary["endpoint"]])
            for run in primary_runs
        ]
    )
    mean_difference = float(np.mean(differences))
    pvalue = sign_flip_pvalue(
        differences,
        permutations=int(primary["permutations"]),
        seed=int(primary["test_seed"]),
    )
    interval = paired_bootstrap_interval(
        differences,
        resamples=int(primary["bootstrap_resamples"]),
        seed=int(primary["bootstrap_seed"]),
    )
    success = bool(
        pvalue < float(primary["alpha"])
        and mean_difference >= float(primary["minimum_practical_mean_difference"])
    )
    output = {
        "status": "complete_locked_algorithmic_confirmatory_result",
        "registry": registry,
        "primary_result": {
            "paired_observation_count": len(differences),
            "mean_recall_difference": mean_difference,
            "paired_difference_std": float(np.std(differences, ddof=1)),
            "bootstrap_95_interval": interval,
            "one_sided_sign_flip_pvalue": pvalue,
            "minimum_practical_mean_difference": float(
                primary["minimum_practical_mean_difference"]
            ),
            "success": success,
        },
        "summary": summary,
        "raw_runs": raw,
    }
    dump_json(args.output, output)
    print(
        f"primary mean difference={mean_difference:.3f}, "
        f"95% bootstrap CI=[{interval[0]:.3f}, {interval[1]:.3f}], "
        f"one-sided p={pvalue:.6f}, success={success}"
    )


if __name__ == "__main__":
    main()
