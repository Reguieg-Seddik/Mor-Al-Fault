"""Run the frozen 2 x 2 x 3 MOR-AI-Fault factorial ablation."""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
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
from run_pilot import active_u_diverse_order, active_u_factor_gp_order, evaluate_design


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--registry",
        type=Path,
        default=ROOT / "experiments" / "ablation_registry_v1.yaml",
    )
    parser.add_argument(
        "--lock",
        type=Path,
        default=ROOT / "experiments" / "ablation_registry_v1.lock.json",
    )
    parser.add_argument("--maximum-instances-per-benchmark", type=int)
    parser.add_argument("--maximum-budget", type=int)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "factorial_ablation_v1_results.json",
    )
    return parser.parse_args()


def stratified_initial(scenarios: list[object], size: int) -> list[int]:
    groups: dict[str, list[int]] = defaultdict(list)
    order: list[str] = []
    for index, scenario in enumerate(scenarios):
        key = scenario.configuration.identifier
        if key not in groups:
            order.append(key)
        groups[key].append(index)
    selected: list[int] = []
    within = 0
    while len(selected) < size:
        added = False
        for key in order:
            if within < len(groups[key]):
                selected.append(groups[key][within])
                added = True
                if len(selected) == size:
                    break
        if not added:
            raise ValueError("Not enough candidates for the stratified initial design")
        within += 1
    return selected


def random_completion(initial: list[int], total: int, budget: int, seed: int) -> list[int]:
    selected = list(initial)
    used = np.zeros(total, dtype=bool)
    used[selected] = True
    remaining = np.flatnonzero(~used)
    rng = np.random.default_rng(seed)
    selected.extend(rng.permutation(remaining).tolist())
    return selected[:budget]


def mean_std(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(array)),
        "std": float(np.std(array, ddof=1)) if len(array) > 1 else 0.0,
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
    }


def cell_name(cca: str, initial: str, selection: str) -> str:
    return f"cca={cca}|initial={initial}|selection={selection}"


def averaged_contrast(
    records: list[dict[str, object]],
    metric: str,
    factor: str,
    positive: str,
    negative: str,
) -> float:
    positive_values = [
        float(record["metrics"][metric])
        for record in records
        if record[factor] == positive
    ]
    negative_values = [
        float(record["metrics"][metric])
        for record in records
        if record[factor] == negative
    ]
    return float(np.mean(positive_values) - np.mean(negative_values))


def main() -> None:
    args = parse_args()
    verify_lock(args.registry, args.lock)
    registry = load_yaml_compatible(args.registry)
    configurations = enumerate_configurations()
    if len(configurations) != int(registry["configuration_count"]):
        raise RuntimeError("Configuration registry mismatch")

    budgets = [int(value) for value in registry["budgets"]]
    if args.maximum_budget is not None:
        budgets = [value for value in budgets if value <= args.maximum_budget]
        if not budgets:
            budgets = [args.maximum_budget]
    maximum_budget = max(budgets)
    registered_instances = int(registry["instances_per_benchmark"])
    instance_count = min(
        registered_instances,
        args.maximum_instances_per_benchmark or registered_instances,
    )
    smoke = instance_count < registered_instances or maximum_budget < max(registry["budgets"])
    metrics = tuple(registry["tracked_metrics"])
    raw_runs: list[dict[str, object]] = []
    global_index = 0

    for benchmark_spec in registry["benchmarks"]:
        benchmark = benchmark_spec["name"]
        hyperprior = load_yaml_compatible(
            args.registry.parent / benchmark_spec["hyperprior"]
        )
        for repeat in range(instance_count):
            instance_seed = int(benchmark_spec["instance_seed_base"]) + repeat
            pool_skip = int(registry["pool_skip_base"]) + global_index * int(
                registry["pool_stride"]
            )
            model, parameters = make_benchmark_instance(
                benchmark, instance_seed=instance_seed, hyperprior=hyperprior
            )
            raw_candidate = generate_scenarios(
                configurations,
                int(registry["raw_candidate_per_configuration"]),
                skip=pool_skip + 10_000,
                admissible_only=False,
                model=model,
            )
            strict_oracle = generate_scenarios(
                configurations,
                int(registry["strict_oracle_per_configuration"]),
                skip=pool_skip + 100_000,
                model=model,
                minimum_initial_margin_mpa=float(
                    registry["strict_initial_margin_epsilon_mpa"]
                ),
            )
            raw_targets = evaluate_scenarios(model, raw_candidate)
            oracle_targets = evaluate_scenarios(model, strict_oracle)
            raw_cont, raw_cat, _ = encode_scenarios(raw_candidate, configurations)
            oracle_cont, oracle_cat, _ = encode_scenarios(strict_oracle, configurations)
            initial_margins = np.asarray(
                [
                    model.evaluate(scenario.with_control(0.0)).initial_margin_mpa
                    for scenario in raw_candidate
                ]
            )

            instance_cells: list[dict[str, object]] = []
            for cca in registry["factors"]["cca"]:
                allowed = (
                    np.arange(len(raw_candidate))
                    if cca == "raw_defined_domain"
                    else np.flatnonzero(initial_margins > 0.0)
                )
                candidate = [raw_candidate[index] for index in allowed]
                candidate_targets = raw_targets[allowed]
                candidate_cont = raw_cont[allowed]
                candidate_cat = raw_cat[allowed]
                candidate_initial_margins = initial_margins[allowed]
                if len(candidate) < maximum_budget:
                    raise RuntimeError("CCA-filtered candidate pool is smaller than the budget")

                for initial_kind in registry["factors"]["initial_design"]:
                    seed = int(registry["random_seed_base"]) + global_index * 100
                    initial = (
                        stratified_initial(
                            candidate, int(registry["initial_design_size"])
                        )
                        if initial_kind == "morphology_stratified"
                        else np.random.default_rng(seed + 1)
                        .permutation(len(candidate))[: int(registry["initial_design_size"])]
                        .tolist()
                    )

                    for selection in registry["factors"]["selection"]:
                        start = time.perf_counter()
                        if selection == "random":
                            design = random_completion(
                                initial,
                                len(candidate),
                                maximum_budget,
                                seed + 2,
                            )
                        elif selection == "active_u":
                            design = active_u_factor_gp_order(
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
                        elif selection == "active_u_diversity":
                            design = active_u_diverse_order(
                                candidate_cont,
                                candidate_cat,
                                candidate_targets,
                                initial,
                                maximum_budget,
                                int(registry["batch_size"]),
                                alpha=float(
                                    registry["diversity"]["alpha_categorical_weight"]
                                ),
                                shortlist_multiplier=int(
                                    registry["diversity"]["shortlist_multiplier"]
                                ),
                                factor_penalties=True,
                                likelihood_evaluation_budget=int(
                                    registry["factor_gp_likelihood_evaluation_budget"]
                                ),
                            )
                        else:
                            raise ValueError(f"Unknown selection level: {selection}")
                        elapsed = time.perf_counter() - start

                        for budget in budgets:
                            prefix = design[:budget]
                            result = evaluate_design(
                                prefix,
                                candidate,
                                candidate_cont,
                                candidate_cat,
                                candidate_targets,
                                strict_oracle,
                                oracle_cont,
                                oracle_cat,
                                oracle_targets,
                                surrogate="factor_mixed",
                                factor_gp_likelihood_evaluation_budget=int(
                                    registry["factor_gp_likelihood_evaluation_budget"]
                                ),
                            )
                            result["selected_initially_unstable"] = int(
                                np.sum(candidate_initial_margins[prefix] <= 0.0)
                            )
                            record = {
                                "cca": cca,
                                "initial_design": initial_kind,
                                "selection": selection,
                                "cell": cell_name(cca, initial_kind, selection),
                                "budget": budget,
                                "selection_seconds_at_maximum_budget": elapsed,
                                "candidate_count": len(candidate),
                                "metrics": result,
                            }
                            raw_runs.append(
                                {
                                    "benchmark": benchmark,
                                    "repeat": repeat,
                                    "instance_seed": instance_seed,
                                    "instance_parameters": parameters,
                                    "pool_skip": pool_skip,
                                    **record,
                                }
                            )
                            instance_cells.append(record)
            global_index += 1

    summary: dict[str, object] = {}
    for benchmark_spec in registry["benchmarks"]:
        benchmark = benchmark_spec["name"]
        summary[benchmark] = {}
        for budget in budgets:
            subset = [
                run
                for run in raw_runs
                if run["benchmark"] == benchmark and run["budget"] == budget
            ]
            cells: dict[str, object] = {}
            for name in sorted({str(run["cell"]) for run in subset}):
                runs = [run for run in subset if run["cell"] == name]
                cells[name] = {
                    metric: mean_std(
                        [float(run["metrics"][metric]) for run in runs]
                    )
                    for metric in metrics
                }
                cells[name]["selected_initially_unstable"] = mean_std(
                    [float(run["metrics"]["selected_initially_unstable"]) for run in runs]
                )

            instance_contrasts: dict[str, list[float]] = defaultdict(list)
            contrast_specs = (
                ("cca_strict_minus_raw", "cca", "strict_preoperational_g0_gt_0", "raw_defined_domain"),
                ("stratified_minus_unstratified", "initial_design", "morphology_stratified", "unstratified"),
                ("active_u_minus_random", "selection", "active_u", "random"),
                ("diversity_minus_active_u", "selection", "active_u_diversity", "active_u"),
            )
            for repeat in range(instance_count):
                records = [run for run in subset if run["repeat"] == repeat]
                for contrast_name, factor, positive, negative in contrast_specs:
                    for metric in metrics:
                        instance_contrasts[f"{contrast_name}:{metric}"].append(
                            averaged_contrast(records, metric, factor, positive, negative)
                        )
            contrasts: dict[str, object] = defaultdict(dict)
            for key, values in instance_contrasts.items():
                contrast_name, metric = key.split(":", 1)
                contrasts[contrast_name][metric] = mean_std(values)
            summary[benchmark][str(budget)] = {
                "cells": cells,
                "registered_main_contrasts": dict(contrasts),
            }

    output = {
        "status": (
            "factorial_ablation_smoke_not_scientific_result"
            if smoke
            else "complete_frozen_secondary_factorial_ablation"
        ),
        "registry": str(args.registry.resolve()),
        "instances_per_benchmark": instance_count,
        "budgets": budgets,
        "common_oracle_definition": registry["common_evaluation_population"],
        "summary": summary,
        "raw_runs": raw_runs,
    }
    dump_json(args.output, output)
    print(
        f"status={output['status']}, instances={instance_count}, "
        f"budgets={budgets}, runs={len(raw_runs)}"
    )


if __name__ == "__main__":
    main()
