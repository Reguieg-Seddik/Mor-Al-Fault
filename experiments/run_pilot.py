"""Run the first 18-configuration smoke experiment."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paper1.config_io import dump_json, load_yaml_compatible
from paper1.benchmark_instances import make_benchmark_instance
from paper1.acquisition import select_u_exploration_batch, sur_scores, u_score
from paper1.diversity import constrained_maximin_batch
from paper1.gmb import enumerate_configurations
from paper1.latent_gp import LatentVariableGaussianProcess
from paper1.metrics import boundary_error, classification_metrics, family_discovery_metrics
from paper1.mixed_gp import MixedGaussianProcess
from paper1.random_forest import RandomForestRegressor
from paper1.scenario_generator import encode_scenarios, evaluate_scenarios, generate_scenarios


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=int, default=50)
    parser.add_argument("--oracle-per-config", type=int, default=64)
    parser.add_argument("--candidate-per-config", type=int, default=32)
    parser.add_argument("--initial-design", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261025)
    parser.add_argument("--skip-offset", type=int, default=0)
    parser.add_argument("--benchmark", choices=("M0", "M1", "M2"), default="M0")
    parser.add_argument("--instance-seed", type=int)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "pilot_smoke.json")
    return parser.parse_args()


def round_robin_indices(configuration_count: int, per_configuration: int) -> list[int]:
    return [
        configuration * per_configuration + within
        for within in range(per_configuration)
        for configuration in range(configuration_count)
    ]


def active_u_order(
    x_cont: np.ndarray,
    x_cat: np.ndarray,
    targets: np.ndarray,
    initial: list[int],
    budget: int,
    batch_size: int,
    *,
    factor_penalties: bool = False,
    likelihood_evaluation_budget: int = 12,
) -> list[int]:
    selected = list(initial[:budget])
    available = np.ones(len(targets), dtype=bool)
    available[selected] = False
    while len(selected) < budget:
        gp = (
            MixedGaussianProcess.fit_factor_budgeted(
                x_cont[selected],
                x_cat[selected],
                targets[selected],
                evaluation_budget=likelihood_evaluation_budget,
            )
            if factor_penalties
            else MixedGaussianProcess.fit_grid(
                x_cont[selected], x_cat[selected], targets[selected]
            )
        )
        candidates = np.flatnonzero(available)
        mean, std = gp.predict(x_cont[candidates], x_cat[candidates], return_std=True)
        score = u_score(mean, std)
        take = min(batch_size, budget - len(selected), len(candidates))
        chosen = candidates[np.argsort(score, kind="stable")[:take]].tolist()
        selected.extend(chosen)
        available[chosen] = False
    return selected


def active_u_exploration_order(
    x_cont: np.ndarray,
    x_cat: np.ndarray,
    targets: np.ndarray,
    initial: list[int],
    budget: int,
    batch_size: int,
    *,
    exploration_fraction: float = 0.2,
    factor_penalties: bool = False,
    likelihood_evaluation_budget: int = 12,
) -> list[int]:
    selected = list(initial[:budget])
    available = np.ones(len(targets), dtype=bool)
    available[selected] = False
    while len(selected) < budget:
        gp = (
            MixedGaussianProcess.fit_factor_budgeted(
                x_cont[selected],
                x_cat[selected],
                targets[selected],
                evaluation_budget=likelihood_evaluation_budget,
            )
            if factor_penalties
            else MixedGaussianProcess.fit_grid(
                x_cont[selected], x_cat[selected], targets[selected]
            )
        )
        candidates = np.flatnonzero(available)
        mean, std = gp.predict(x_cont[candidates], x_cat[candidates], return_std=True)
        take = min(batch_size, budget - len(selected), len(candidates))
        chosen = select_u_exploration_batch(
            candidates,
            mean,
            std,
            batch_size=take,
            exploration_fraction=exploration_fraction,
        )
        selected.extend(chosen)
        available[chosen] = False
    return selected


def active_sur_order(
    x_cont: np.ndarray,
    x_cat: np.ndarray,
    targets: np.ndarray,
    initial: list[int],
    budget: int,
    batch_size: int,
    *,
    validation_size: int = 128,
    factor_penalties: bool = False,
    likelihood_evaluation_budget: int = 12,
) -> list[int]:
    selected = list(initial[:budget])
    available = np.ones(len(targets), dtype=bool)
    available[selected] = False
    validation_indices = np.unique(
        np.linspace(0, len(targets) - 1, min(validation_size, len(targets)), dtype=int)
    )
    while len(selected) < budget:
        gp = (
            MixedGaussianProcess.fit_factor_budgeted(
                x_cont[selected],
                x_cat[selected],
                targets[selected],
                evaluation_budget=likelihood_evaluation_budget,
            )
            if factor_penalties
            else MixedGaussianProcess.fit_grid(
                x_cont[selected], x_cat[selected], targets[selected]
            )
        )
        candidates = np.flatnonzero(available)
        score = sur_scores(
            gp,
            x_cont[candidates],
            x_cat[candidates],
            x_cont[validation_indices],
            x_cat[validation_indices],
        )
        take = min(batch_size, budget - len(selected), len(candidates))
        order = np.lexsort((candidates, score))
        chosen = candidates[order[:take]].tolist()
        selected.extend(chosen)
        available[chosen] = False
    return selected


def active_u_lvgp_order(
    x_cont: np.ndarray,
    x_cat: np.ndarray,
    targets: np.ndarray,
    initial: list[int],
    budget: int,
    batch_size: int,
    *,
    likelihood_evaluation_budget: int = 12,
) -> list[int]:
    selected = list(initial[:budget])
    available = np.ones(len(targets), dtype=bool)
    available[selected] = False
    category_levels = tuple(int(np.max(x_cat[:, factor])) + 1 for factor in range(x_cat.shape[1]))
    while len(selected) < budget:
        gp = LatentVariableGaussianProcess.fit_budgeted(
            x_cont[selected],
            x_cat[selected],
            targets[selected],
            category_levels=category_levels,
            evaluation_budget=likelihood_evaluation_budget,
        )
        candidates = np.flatnonzero(available)
        mean, std = gp.predict(x_cont[candidates], x_cat[candidates], return_std=True)
        score = u_score(mean, std)
        take = min(batch_size, budget - len(selected), len(candidates))
        chosen = candidates[np.lexsort((candidates, score))[:take]].tolist()
        selected.extend(chosen)
        available[chosen] = False
    return selected


def active_u_factor_gp_order(
    x_cont: np.ndarray,
    x_cat: np.ndarray,
    targets: np.ndarray,
    initial: list[int],
    budget: int,
    batch_size: int,
    *,
    likelihood_evaluation_budget: int = 12,
    ordinal_factors: tuple[int, ...] = (),
) -> list[int]:
    selected = list(initial[:budget])
    available = np.ones(len(targets), dtype=bool)
    available[selected] = False
    while len(selected) < budget:
        gp = MixedGaussianProcess.fit_factor_budgeted(
            x_cont[selected],
            x_cat[selected],
            targets[selected],
            evaluation_budget=likelihood_evaluation_budget,
            ordinal_factors=ordinal_factors,
        )
        candidates = np.flatnonzero(available)
        mean, std = gp.predict(x_cont[candidates], x_cat[candidates], return_std=True)
        score = u_score(mean, std)
        take = min(batch_size, budget - len(selected), len(candidates))
        chosen = candidates[np.lexsort((candidates, score))[:take]].tolist()
        selected.extend(chosen)
        available[chosen] = False
    return selected


def active_u_random_forest_order(
    x_cont: np.ndarray,
    x_cat: np.ndarray,
    targets: np.ndarray,
    initial: list[int],
    budget: int,
    batch_size: int,
    *,
    n_trees: int = 64,
    max_depth: int = 7,
    min_leaf: int = 2,
    threshold_trials: int = 4,
    random_state: int = 0,
) -> list[int]:
    """Active margin search using heuristic inter-tree disagreement."""

    selected = list(initial[:budget])
    available = np.ones(len(targets), dtype=bool)
    available[selected] = False
    category_levels = tuple(
        int(np.max(x_cat[:, factor])) + 1 for factor in range(x_cat.shape[1])
    )
    while len(selected) < budget:
        forest = RandomForestRegressor(
            n_trees=n_trees,
            max_depth=max_depth,
            min_leaf=min_leaf,
            threshold_trials=threshold_trials,
            random_state=random_state + len(selected),
        ).fit(
            x_cont[selected],
            x_cat[selected],
            targets[selected],
            category_levels=category_levels,
        )
        candidates = np.flatnonzero(available)
        mean, disagreement = forest.predict(
            x_cont[candidates], x_cat[candidates], return_std=True
        )
        score = u_score(mean, disagreement)
        take = min(batch_size, budget - len(selected), len(candidates))
        chosen = candidates[np.lexsort((candidates, score))[:take]].tolist()
        selected.extend(chosen)
        available[chosen] = False
    return selected


def active_u_diverse_order(
    x_cont: np.ndarray,
    x_cat: np.ndarray,
    targets: np.ndarray,
    initial: list[int],
    budget: int,
    batch_size: int,
    *,
    alpha: float = 0.5,
    shortlist_multiplier: int = 20,
    factor_penalties: bool = False,
    likelihood_evaluation_budget: int = 12,
) -> list[int]:
    selected = list(initial[:budget])
    available = np.ones(len(targets), dtype=bool)
    available[selected] = False
    while len(selected) < budget:
        gp = (
            MixedGaussianProcess.fit_factor_budgeted(
                x_cont[selected],
                x_cat[selected],
                targets[selected],
                evaluation_budget=likelihood_evaluation_budget,
            )
            if factor_penalties
            else MixedGaussianProcess.fit_grid(
                x_cont[selected], x_cat[selected], targets[selected]
            )
        )
        candidates = np.flatnonzero(available)
        mean, std = gp.predict(x_cont[candidates], x_cat[candidates], return_std=True)
        score = u_score(mean, std)
        take = min(batch_size, budget - len(selected), len(candidates))
        chosen = constrained_maximin_batch(
            candidates,
            score,
            x_cont,
            x_cat,
            selected,
            batch_size=take,
            alpha=alpha,
            shortlist_multiplier=shortlist_multiplier,
        )
        selected.extend(chosen)
        available[chosen] = False
    return selected


def evaluate_design(
    indices: list[int],
    candidate_scenarios: list[object],
    candidate_cont: np.ndarray,
    candidate_cat: np.ndarray,
    candidate_targets: np.ndarray,
    oracle_scenarios: list[object],
    oracle_cont: np.ndarray,
    oracle_cat: np.ndarray,
    oracle_targets: np.ndarray,
    *,
    surrogate: str = "mixed",
    lvgp_likelihood_evaluation_budget: int = 12,
    factor_gp_likelihood_evaluation_budget: int = 12,
    ordinal_factor_indices: tuple[int, ...] = (0,),
    rf_parameters: dict[str, int] | None = None,
) -> dict[str, float]:
    if surrogate == "mixed":
        gp = MixedGaussianProcess.fit_grid(
            candidate_cont[indices], candidate_cat[indices], candidate_targets[indices]
        )
    elif surrogate == "lvgp":
        category_levels = tuple(
            int(np.max(candidate_cat[:, factor])) + 1
            for factor in range(candidate_cat.shape[1])
        )
        gp = LatentVariableGaussianProcess.fit_budgeted(
            candidate_cont[indices],
            candidate_cat[indices],
            candidate_targets[indices],
            category_levels=category_levels,
            evaluation_budget=lvgp_likelihood_evaluation_budget,
        )
    elif surrogate == "factor_mixed":
        gp = MixedGaussianProcess.fit_factor_budgeted(
            candidate_cont[indices],
            candidate_cat[indices],
            candidate_targets[indices],
            evaluation_budget=factor_gp_likelihood_evaluation_budget,
        )
    elif surrogate == "ordinal_mixed":
        gp = MixedGaussianProcess.fit_factor_budgeted(
            candidate_cont[indices],
            candidate_cat[indices],
            candidate_targets[indices],
            evaluation_budget=factor_gp_likelihood_evaluation_budget,
            ordinal_factors=ordinal_factor_indices,
        )
    elif surrogate == "random_forest":
        parameters = rf_parameters or {}
        category_levels = tuple(
            int(np.max(candidate_cat[:, factor])) + 1
            for factor in range(candidate_cat.shape[1])
        )
        gp = RandomForestRegressor(**parameters).fit(
            candidate_cont[indices],
            candidate_cat[indices],
            candidate_targets[indices],
            category_levels=category_levels,
        )
    else:
        raise ValueError(f"Unknown surrogate: {surrogate!r}")
    prediction = gp.predict(oracle_cont, oracle_cat)
    metrics = classification_metrics(oracle_targets, prediction)
    metrics["boundary_error_eps_0_75_mpa"] = boundary_error(
        oracle_targets, prediction, epsilon_mpa=0.75
    )
    metrics["discovered_failures"] = int(np.sum(candidate_targets[indices] <= 0.0))
    metrics.update(
        family_discovery_metrics(
            oracle_scenarios,
            oracle_targets,
            [candidate_scenarios[index] for index in indices],
            candidate_targets[indices],
        )
    )
    return metrics


def run_pilot_experiment(args: argparse.Namespace) -> dict[str, object]:
    if args.budget > args.candidate_per_config * 18:
        raise ValueError("Budget exceeds candidate pool")

    benchmark = getattr(args, "benchmark", "M0").upper()
    protocol_name = {
        "M0": "pilot_18_configs.yaml",
        "M1": "pilot_m1_18_configs.yaml",
        "M2": "pilot_m2_18_configs.yaml",
    }[benchmark]
    protocol = load_yaml_compatible(ROOT / "experiments" / protocol_name)
    configurations = enumerate_configurations(fixed_states=protocol["fixed_categorical_states"])
    instance_seed = getattr(args, "instance_seed", None)
    hyperprior = None
    if instance_seed is not None:
        hyperprior = load_yaml_compatible(
            ROOT / "experiments" / f"{benchmark.lower()}_hyperprior.yaml"
        )
    model, instance_parameters = make_benchmark_instance(
        benchmark,
        instance_seed=instance_seed,
        hyperprior=hyperprior,
    )
    oracle = generate_scenarios(
        configurations, args.oracle_per_config, skip=100_000 + args.skip_offset, model=model
    )
    candidate = generate_scenarios(
        configurations, args.candidate_per_config, skip=10_000 + args.skip_offset, model=model
    )
    oracle_targets = evaluate_scenarios(model, oracle)
    candidate_targets = evaluate_scenarios(model, candidate)
    oracle_cont, oracle_cat, _ = encode_scenarios(oracle, configurations)
    candidate_cont, candidate_cat, _ = encode_scenarios(candidate, configurations)

    qmc_order = round_robin_indices(len(configurations), args.candidate_per_config)
    rng = np.random.default_rng(args.seed)
    random_order = rng.permutation(len(candidate)).tolist()
    initial = qmc_order[: args.initial_design]
    selection_seconds: dict[str, float] = {
        "random_gp": 0.0,
        "qmc_gp": 0.0,
    }
    start = time.perf_counter()
    active_order = active_u_order(
        candidate_cont,
        candidate_cat,
        candidate_targets,
        initial,
        args.budget,
        args.batch_size,
    )
    selection_seconds["active_u_mixed_gp"] = time.perf_counter() - start
    start = time.perf_counter()
    diverse_order = active_u_diverse_order(
        candidate_cont,
        candidate_cat,
        candidate_targets,
        initial,
        args.budget,
        args.batch_size,
        alpha=float(protocol["diversity_alpha"]),
        shortlist_multiplier=int(protocol["diversity_shortlist_multiplier"]),
    )
    selection_seconds["active_u_diverse_gp"] = time.perf_counter() - start
    start = time.perf_counter()
    explore_order = active_u_exploration_order(
        candidate_cont,
        candidate_cat,
        candidate_targets,
        initial,
        args.budget,
        args.batch_size,
        exploration_fraction=float(protocol["exploration_fraction"]),
    )
    selection_seconds["active_u_explore_gp"] = time.perf_counter() - start
    start = time.perf_counter()
    sur_order = active_sur_order(
        candidate_cont,
        candidate_cat,
        candidate_targets,
        initial,
        args.budget,
        args.batch_size,
        validation_size=int(protocol["sur_validation_size"]),
    )
    selection_seconds["active_sur_gp"] = time.perf_counter() - start
    start = time.perf_counter()
    lvgp_order = active_u_lvgp_order(
        candidate_cont,
        candidate_cat,
        candidate_targets,
        initial,
        args.budget,
        args.batch_size,
        likelihood_evaluation_budget=int(
            protocol["lvgp_likelihood_evaluation_budget"]
        ),
    )
    selection_seconds["active_u_lvgp"] = time.perf_counter() - start
    start = time.perf_counter()
    factor_gp_order = active_u_factor_gp_order(
        candidate_cont,
        candidate_cat,
        candidate_targets,
        initial,
        args.budget,
        args.batch_size,
        likelihood_evaluation_budget=int(
            protocol["factor_gp_likelihood_evaluation_budget"]
        ),
    )
    selection_seconds["active_u_factor_gp"] = time.perf_counter() - start
    ordinal_indices = tuple(int(value) for value in protocol["ordinal_factor_indices"])
    start = time.perf_counter()
    ordinal_gp_order = active_u_factor_gp_order(
        candidate_cont,
        candidate_cat,
        candidate_targets,
        initial,
        args.budget,
        args.batch_size,
        likelihood_evaluation_budget=int(
            protocol["factor_gp_likelihood_evaluation_budget"]
        ),
        ordinal_factors=ordinal_indices,
    )
    selection_seconds["active_u_ordinal_gp"] = time.perf_counter() - start
    rf_parameters = {
        "n_trees": int(protocol["rf_n_trees"]),
        "max_depth": int(protocol["rf_max_depth"]),
        "min_leaf": int(protocol["rf_min_leaf"]),
        "threshold_trials": int(protocol["rf_threshold_trials"]),
        "random_state": int(protocol["rf_random_state"]),
    }
    start = time.perf_counter()
    rf_order = active_u_random_forest_order(
        candidate_cont,
        candidate_cat,
        candidate_targets,
        initial,
        args.budget,
        args.batch_size,
        **rf_parameters,
    )
    selection_seconds["active_u_rf"] = time.perf_counter() - start
    factor_budget = int(protocol["factor_gp_likelihood_evaluation_budget"])
    start = time.perf_counter()
    factor_diverse_order = active_u_diverse_order(
        candidate_cont,
        candidate_cat,
        candidate_targets,
        initial,
        args.budget,
        args.batch_size,
        alpha=float(protocol["diversity_alpha"]),
        shortlist_multiplier=int(protocol["diversity_shortlist_multiplier"]),
        factor_penalties=True,
        likelihood_evaluation_budget=factor_budget,
    )
    selection_seconds["active_factor_diverse_gp"] = time.perf_counter() - start
    start = time.perf_counter()
    factor_explore_order = active_u_exploration_order(
        candidate_cont,
        candidate_cat,
        candidate_targets,
        initial,
        args.budget,
        args.batch_size,
        exploration_fraction=float(protocol["exploration_fraction"]),
        factor_penalties=True,
        likelihood_evaluation_budget=factor_budget,
    )
    selection_seconds["active_factor_explore_gp"] = time.perf_counter() - start
    start = time.perf_counter()
    factor_sur_order = active_sur_order(
        candidate_cont,
        candidate_cat,
        candidate_targets,
        initial,
        args.budget,
        args.batch_size,
        validation_size=int(protocol["sur_validation_size"]),
        factor_penalties=True,
        likelihood_evaluation_budget=factor_budget,
    )
    selection_seconds["active_factor_sur_gp"] = time.perf_counter() - start

    designs = {
        "random_gp": random_order[: args.budget],
        "qmc_gp": qmc_order[: args.budget],
        "active_u_mixed_gp": active_order,
        "active_u_diverse_gp": diverse_order,
        "active_u_explore_gp": explore_order,
        "active_sur_gp": sur_order,
        "active_u_lvgp": lvgp_order,
        "active_u_factor_gp": factor_gp_order,
        "active_u_ordinal_gp": ordinal_gp_order,
        "active_u_rf": rf_order,
        "active_factor_diverse_gp": factor_diverse_order,
        "active_factor_explore_gp": factor_explore_order,
        "active_factor_sur_gp": factor_sur_order,
    }
    results = {
        "status": "smoke_test_not_protocol_result",
        "benchmark": benchmark,
        "instance_seed": instance_seed,
        "instance_parameters": instance_parameters,
        "configuration_count": len(configurations),
        "budget": args.budget,
        "oracle_size": len(oracle),
        "candidate_size": len(candidate),
        "oracle_failure_prevalence": float(np.mean(oracle_targets <= 0.0)),
        "candidate_failure_prevalence": float(np.mean(candidate_targets <= 0.0)),
        "selection_seconds": selection_seconds,
        "methods": {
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
                surrogate=(
                    "lvgp"
                    if name == "active_u_lvgp"
                    else "factor_mixed"
                    if name == "active_u_factor_gp" or name.startswith("active_factor_")
                    else "ordinal_mixed"
                    if name == "active_u_ordinal_gp"
                    else "random_forest"
                    if name == "active_u_rf"
                    else "mixed"
                ),
                lvgp_likelihood_evaluation_budget=int(
                    protocol["lvgp_likelihood_evaluation_budget"]
                ),
                factor_gp_likelihood_evaluation_budget=int(
                    protocol["factor_gp_likelihood_evaluation_budget"]
                ),
                ordinal_factor_indices=ordinal_indices,
                rf_parameters=rf_parameters,
            )
            for name, indices in designs.items()
        },
    }
    return results


def main() -> None:
    args = parse_args()
    results = run_pilot_experiment(args)
    dump_json(args.output, results)
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

