"""Run frozen N2 censored-auxiliary shards."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from paper1.acquisition import u_score
from paper1.benchmark_instances import make_benchmark_instance
from paper1.censored_gp import predict_with_upper_censors
from paper1.config_io import dump_json, load_yaml_compatible
from paper1.gmb import enumerate_configurations
from paper1.metrics import classification_metrics
from paper1.mixed_gp import MixedGaussianProcess
from paper1.scenario_generator import encode_scenarios, generate_scenarios
from registry_lock import verify_lock
from run_factorial_ablation import stratified_initial
from run_pilot import active_u_factor_gp_order


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, default=ROOT / "experiments" / "censored_auxiliary_campaign_v1.yaml")
    parser.add_argument("--lock", type=Path, default=ROOT / "experiments" / "censored_auxiliary_campaign_v1.lock.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmarks", default="M1,M2")
    parser.add_argument("--repeat-start", type=int, default=0)
    parser.add_argument("--repeat-count", type=int)
    return parser.parse_args()


def evaluate_targets_and_initial(model: object, scenarios: list[object]) -> tuple[np.ndarray, np.ndarray]:
    results = [model.evaluate(scenario) for scenario in scenarios]
    return (
        np.asarray([result.margin_mpa for result in results]),
        np.asarray([result.initial_margin_mpa for result in results]),
    )


def balanced_censor_indices(categorical: np.ndarray, unstable: np.ndarray, maximum: int) -> np.ndarray:
    groups: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for index in np.flatnonzero(unstable):
        groups[tuple(int(value) for value in categorical[index])].append(int(index))
    selected: list[int] = []
    within = 0
    keys = sorted(groups)
    while len(selected) < maximum:
        added = False
        for key in keys:
            if within < len(groups[key]):
                selected.append(groups[key][within])
                added = True
                if len(selected) == maximum:
                    break
        if not added:
            break
        within += 1
    return np.asarray(selected, dtype=int)


def censored_active_order(
    x_cont: np.ndarray, x_cat: np.ndarray, targets: np.ndarray, initial: list[int],
    budget: int, batch_size: int, censor_cont: np.ndarray, censor_cat: np.ndarray,
    bounds: np.ndarray, evaluations: int,
) -> list[int]:
    selected = list(initial[:budget])
    available = np.ones(len(targets), dtype=bool)
    available[selected] = False
    while len(selected) < budget:
        gp = MixedGaussianProcess.fit_factor_budgeted(
            x_cont[selected], x_cat[selected], targets[selected], evaluation_budget=evaluations,
        )
        candidates = np.flatnonzero(available)
        mean, std = predict_with_upper_censors(
            gp, x_cont[candidates], x_cat[candidates], censor_cont, censor_cat, bounds, return_std=True,
        )
        take = min(batch_size, budget - len(selected))
        chosen = candidates[np.lexsort((candidates, u_score(mean, std)))[:take]].tolist()
        selected.extend(chosen)
        available[chosen] = False
    return selected


def score(
    selected: list[int], candidate_cont: np.ndarray, candidate_cat: np.ndarray,
    candidate_targets: np.ndarray, oracle_cont: np.ndarray, oracle_cat: np.ndarray,
    oracle_targets: np.ndarray, evaluations: int, censor_cont: np.ndarray | None = None,
    censor_cat: np.ndarray | None = None, bounds: np.ndarray | None = None,
) -> dict[str, float]:
    gp = MixedGaussianProcess.fit_factor_budgeted(
        candidate_cont[selected], candidate_cat[selected], candidate_targets[selected], evaluation_budget=evaluations,
    )
    if bounds is None:
        prediction = gp.predict(oracle_cont, oracle_cat)
    else:
        prediction = predict_with_upper_censors(
            gp, oracle_cont, oracle_cat, censor_cont, censor_cat, bounds,
        )
    metrics = classification_metrics(oracle_targets, prediction)
    metrics["cumulative_costed_failures"] = int(np.sum(candidate_targets[np.asarray(selected)] <= 0.0))
    metrics["free_censor_count"] = 0 if bounds is None else len(bounds)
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
    epsilon = float(registry["strict_initial_margin_epsilon_mpa"])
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
            raw_candidate = generate_scenarios(
                configurations, int(registry["raw_candidate_per_configuration"]), skip=skip + 10_000,
                admissible_only=False, model=model,
            )
            raw_oracle = generate_scenarios(
                configurations, int(registry["raw_oracle_per_configuration"]), skip=skip + 100_000,
                admissible_only=False, model=model,
            )
            raw_targets, raw_g0 = evaluate_targets_and_initial(model, raw_candidate)
            oracle_targets_all, oracle_g0 = evaluate_targets_and_initial(model, raw_oracle)
            raw_cont, raw_cat, _ = encode_scenarios(raw_candidate, configurations)
            oracle_cont_all, oracle_cat_all, _ = encode_scenarios(raw_oracle, configurations)
            strict_candidate_mask = raw_g0 > epsilon
            strict_oracle_mask = oracle_g0 > epsilon
            strict_candidate = [raw_candidate[index] for index in np.flatnonzero(strict_candidate_mask)]
            strict_cont, strict_cat = raw_cont[strict_candidate_mask], raw_cat[strict_candidate_mask]
            strict_targets = raw_targets[strict_candidate_mask]
            oracle_cont, oracle_cat = oracle_cont_all[strict_oracle_mask], oracle_cat_all[strict_oracle_mask]
            oracle_targets = oracle_targets_all[strict_oracle_mask]
            censor_indices = balanced_censor_indices(
                raw_cat, raw_g0 <= epsilon, int(registry["maximum_balanced_censors"]),
            )
            if np.any(raw_targets[censor_indices] > raw_g0[censor_indices] + 1.0e-10):
                raise RuntimeError("Censor inequality g <= g0 violated by benchmark")
            censor_cont, censor_cat, bounds = raw_cont[censor_indices], raw_cat[censor_indices], raw_g0[censor_indices]
            strict_initial = stratified_initial(strict_candidate, int(registry["initial_design_size"]))
            raw_initial = stratified_initial(raw_candidate, int(registry["initial_design_size"]))
            orders = {
                "strict_costed": active_u_factor_gp_order(
                    strict_cont, strict_cat, strict_targets, strict_initial, maximum_budget,
                    int(registry["batch_size"]), likelihood_evaluation_budget=int(registry["likelihood_evaluation_budget"]),
                ),
                "raw_costed": active_u_factor_gp_order(
                    raw_cont, raw_cat, raw_targets, raw_initial, maximum_budget,
                    int(registry["batch_size"]), likelihood_evaluation_budget=int(registry["likelihood_evaluation_budget"]),
                ),
                "strict_plus_censored_free": censored_active_order(
                    strict_cont, strict_cat, strict_targets, strict_initial, maximum_budget,
                    int(registry["batch_size"]), censor_cont, censor_cat, bounds,
                    int(registry["likelihood_evaluation_budget"]),
                ),
            }
            for budget in budgets:
                methods = {
                    "strict_costed": score(
                        orders["strict_costed"][:budget], strict_cont, strict_cat, strict_targets,
                        oracle_cont, oracle_cat, oracle_targets, int(registry["likelihood_evaluation_budget"]),
                    ),
                    "raw_costed": score(
                        orders["raw_costed"][:budget], raw_cont, raw_cat, raw_targets,
                        oracle_cont, oracle_cat, oracle_targets, int(registry["likelihood_evaluation_budget"]),
                    ),
                    "strict_plus_censored_free": score(
                        orders["strict_plus_censored_free"][:budget], strict_cont, strict_cat, strict_targets,
                        oracle_cont, oracle_cat, oracle_targets, int(registry["likelihood_evaluation_budget"]),
                        censor_cont, censor_cat, bounds,
                    ),
                }
                rows.append({
                    "benchmark": benchmark, "repeat": repeat, "budget": budget,
                    "raw_candidate_count": len(raw_candidate), "strict_candidate_count": len(strict_candidate),
                    "censor_count": len(bounds), "instance_parameters": parameters, "methods": methods,
                })
            print(f"completed {benchmark} instance {repeat + 1}/{repeats}", flush=True)
    dump_json(args.output, {"status": "complete_frozen_shard", "registry": registry, "raw_runs": rows})


if __name__ == "__main__":
    main()
