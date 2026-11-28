"""Anisotropic-kernel and deeper-optimisation campaign (harmonized design).

Arms, all on the strict domain with the common 90-point balanced-QMC design:
  iso50_active_u   per-factor isotropic GP, 50 evaluations (reference)
  iso200_active_u  per-factor isotropic GP, 200 evaluations
  ard200_active_u  per-factor ARD GP (9 length scales), 200 evaluations
  lvgp200_active_u LVGP Active-U, 200 evaluations
  qmc_ard200       balanced QMC continuation, final ARD GP (200)
  random_ard200    random continuation, final ARD GP (200)
Every arm's final prediction uses its own surrogate and allowance.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from paper1.acquisition import u_score
from paper1.ard_gp import ArdMixedGaussianProcess
from paper1.benchmark_instances import make_benchmark_instance
from paper1.config_io import dump_json, load_yaml_compatible
from paper1.gmb import enumerate_configurations
from paper1.metrics import classification_metrics
from paper1.scenario_generator import encode_scenarios, evaluate_scenarios, generate_scenarios
from registry_lock import verify_lock
from run_factorial_ablation import random_completion
from run_pilot import active_u_factor_gp_order, active_u_lvgp_order, evaluate_design, round_robin_indices


def active_u_ard_order(x_cont, x_cat, targets, initial, budget, batch_size, *, evaluations):
    selected = list(initial[:budget])
    available = np.ones(len(targets), dtype=bool)
    available[selected] = False
    while len(selected) < budget:
        gp = ArdMixedGaussianProcess.fit_budgeted(
            x_cont[selected], x_cat[selected], targets[selected], evaluation_budget=evaluations
        )
        candidates = np.flatnonzero(available)
        mean, std = gp.predict(x_cont[candidates], x_cat[candidates], return_std=True)
        score = u_score(mean, std)
        take = min(batch_size, budget - len(selected), len(candidates))
        chosen = candidates[np.lexsort((candidates, score))[:take]].tolist()
        selected.extend(chosen)
        available[chosen] = False
    return selected


def ard_metrics(indices, c_cont, c_cat, c_targets, o_cont, o_cat, o_targets, *, evaluations):
    gp = ArdMixedGaussianProcess.fit_budgeted(
        c_cont[indices], c_cat[indices], c_targets[indices], evaluation_budget=evaluations
    )
    result = classification_metrics(o_targets, gp.predict(o_cont, o_cat))
    result["final_negative_log_likelihood"] = float(gp.negative_log_likelihood_)
    result["final_lengthscales"] = [float(v) for v in gp.lengthscales]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmarks", default="M1,M2")
    parser.add_argument("--repeat-start", type=int, default=0)
    parser.add_argument("--repeat-count", type=int)
    args = parser.parse_args()
    verify_lock(args.registry.resolve(), args.lock.resolve())
    if args.output.exists():
        raise FileExistsError(args.output)
    registry = load_yaml_compatible(args.registry)
    configurations = enumerate_configurations()
    requested = {v.strip().upper() for v in args.benchmarks.split(",") if v.strip()}
    total = int(registry["instances_per_benchmark"])
    stop = total if args.repeat_count is None else min(total, args.repeat_start + args.repeat_count)
    budgets = [int(b) for b in registry["budgets"]]
    top = max(budgets)
    batch = int(registry["batch_size"])
    deep = int(registry["deep_evaluation_budget"])
    ref = int(registry["reference_evaluation_budget"])
    raw = []
    for position, spec in enumerate(registry["benchmarks"]):
        benchmark = str(spec["name"])
        if benchmark.upper() not in requested:
            continue
        hyperprior = load_yaml_compatible(args.registry.parent / spec["hyperprior"])
        for repeat in range(args.repeat_start, stop):
            g = position * total + repeat
            seed = int(spec["instance_seed_base"]) + repeat
            skip = int(registry["pool_skip_base"]) + g * int(registry["pool_stride"])
            model, parameters = make_benchmark_instance(benchmark, instance_seed=seed, hyperprior=hyperprior)
            eps = float(registry["strict_initial_margin_epsilon_mpa"])
            cand = generate_scenarios(configurations, int(registry["candidate_per_configuration"]), skip=skip + 10_000, model=model, minimum_initial_margin_mpa=eps)
            orac = generate_scenarios(configurations, int(registry["oracle_per_configuration"]), skip=skip + 100_000, model=model, minimum_initial_margin_mpa=eps)
            ct = evaluate_scenarios(model, cand)
            ot = evaluate_scenarios(model, orac)
            cc, ck, _ = encode_scenarios(cand, configurations)
            oc, ok, _ = encode_scenarios(orac, configurations)
            qmc = round_robin_indices(len(configurations), int(registry["candidate_per_configuration"]))
            initial = qmc[: int(registry["initial_design_size"])]
            orders = {
                "iso50_active_u": active_u_factor_gp_order(cc, ck, ct, initial, top, batch, likelihood_evaluation_budget=ref),
                "iso200_active_u": active_u_factor_gp_order(cc, ck, ct, initial, top, batch, likelihood_evaluation_budget=deep),
                "ard200_active_u": active_u_ard_order(cc, ck, ct, initial, top, batch, evaluations=deep),
                "lvgp200_active_u": active_u_lvgp_order(cc, ck, ct, initial, top, batch, likelihood_evaluation_budget=deep),
                "qmc_ard200": qmc[:top],
                "random_ard200": random_completion(initial, len(cand), top, int(registry["random_seed_base"]) + g),
            }
            for budget in budgets:
                methods = {}
                for name, order in orders.items():
                    idx = order[:budget]
                    if name in ("ard200_active_u", "qmc_ard200", "random_ard200"):
                        methods[name] = ard_metrics(idx, cc, ck, ct, oc, ok, ot, evaluations=deep)
                    else:
                        surrogate = "lvgp" if name.startswith("lvgp") else "factor_mixed"
                        allowance = ref if name.startswith("iso50") else deep
                        m = evaluate_design(idx, cand, cc, ck, ct, orac, oc, ok, ot, surrogate=surrogate,
                                            lvgp_likelihood_evaluation_budget=allowance,
                                            factor_gp_likelihood_evaluation_budget=allowance)
                        methods[name] = {k: m[k] for k in ("failure_prevalence", "predicted_failure_prevalence", "precision", "recall", "f1", "pf_absolute_error")}
                raw.append({"benchmark": benchmark, "repeat": repeat, "instance_seed": seed,
                            "instance_parameters": parameters, "budget": budget, "methods": methods})
            print(f"completed {benchmark} instance {repeat + 1}/{total}", flush=True)
    dump_json(args.output, {"status": "complete_ard_campaign_shard", "registry": registry, "raw_runs": raw})


if __name__ == "__main__":
    main()
