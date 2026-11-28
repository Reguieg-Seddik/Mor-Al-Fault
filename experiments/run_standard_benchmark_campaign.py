"""Five-method campaign on standard external test functions.

Uses the same selection rules, GP surrogates, tuning allowance and metrics as
run_minimal_method_campaign.py, on array-defined benchmarks
(paper1.standard_benchmarks): the four-branch series system and a mixed
borehole function.  Each instance is a different pair of disjoint QMC pools
(candidate and held-out oracle); the functions themselves are fixed.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from paper1.config_io import dump_json, load_yaml_compatible
from paper1.latent_gp import LatentVariableGaussianProcess
from paper1.metrics import classification_metrics
from paper1.mixed_gp import MixedGaussianProcess
from paper1.qmc import halton
from paper1.standard_benchmarks import FourBranch, MixedBorehole, configuration_levels
from registry_lock import verify_lock
from run_factorial_ablation import mean_std, random_completion
from run_pilot import active_sur_order, active_u_factor_gp_order, active_u_lvgp_order, round_robin_indices


def make_benchmark(spec: dict):
    if spec["name"] == "four_branch":
        return FourBranch(k=float(spec["k"]), input_sd=float(spec["input_sd"]))
    if spec["name"] == "borehole_mixed":
        return MixedBorehole(critical_flow=float(spec["critical_flow"]))
    raise ValueError(spec["name"])


def pool(benchmark, per_configuration: int, skip: int):
    levels_table = configuration_levels(benchmark)
    unit, levels = [], []
    for c, lv in enumerate(levels_table):
        block = halton(per_configuration, benchmark.continuous_dimension, skip=skip + c * (per_configuration * 7 + 97))
        unit.append(block)
        levels.append(np.repeat(lv[None, :], per_configuration, axis=0))
    unit, levels = np.vstack(unit), np.vstack(levels)
    return benchmark.encode(unit, levels), levels, benchmark.margin(unit, levels)


def fit_predict(method, xc, xk, y, idx, oc, ok, evaluations, levels):
    if method == "lvgp_active_u":
        gp = LatentVariableGaussianProcess.fit_budgeted(xc[idx], xk[idx], y[idx], category_levels=levels,
                                                        evaluation_budget=evaluations)
    else:
        gp = MixedGaussianProcess.fit_factor_budgeted(xc[idx], xk[idx], y[idx], evaluation_budget=evaluations)
    return gp.predict(oc, ok)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--registry", type=Path, required=True)
    p.add_argument("--lock", type=Path, required=True)
    p.add_argument("--benchmark", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeat-start", type=int, default=0)
    p.add_argument("--repeat-count", type=int)
    a = p.parse_args()
    verify_lock(a.registry.resolve(), a.lock.resolve())
    if a.output.exists():
        raise FileExistsError(a.output)
    reg = load_yaml_compatible(a.registry)
    spec = next(s for s in reg["benchmarks"] if s["name"] == a.benchmark)
    bench = make_benchmark(spec)
    n_rep = int(reg["instances_per_benchmark"])
    stop = n_rep if a.repeat_count is None else min(n_rep, a.repeat_start + a.repeat_count)
    budgets = [int(b) for b in spec["budgets"]]
    top, batch, init_n = max(budgets), int(spec["batch_size"]), int(spec["initial_design_size"])
    per_c, per_o = int(spec["candidate_per_configuration"]), int(spec["oracle_per_configuration"])
    ev = int(reg["likelihood_evaluation_budget"])
    methods = [m for m in reg["methods"] if m in spec["methods"]]
    raw = []
    for r in range(a.repeat_start, stop):
        skip = int(spec["pool_skip_base"]) + r * int(spec["pool_stride"])
        xc, xk, y = pool(bench, per_c, skip + 10_000)
        oc, ok, oy = pool(bench, per_o, skip + 100_000)
        levels = tuple(int(np.max(xk[:, f])) + 1 for f in range(xk.shape[1]))
        qmc = round_robin_indices(bench.configurations, per_c)
        initial = qmc[:init_n]
        orders = {
            "minimal_active_u": lambda: active_u_factor_gp_order(xc, xk, y, initial, top, batch, likelihood_evaluation_budget=ev),
            "balanced_qmc": lambda: qmc[:top],
            "random_continuation": lambda: random_completion(initial, len(y), top, int(spec["random_seed_base"]) + r),
            "factor_sur": lambda: active_sur_order(xc, xk, y, initial, top, batch, validation_size=int(reg["sur_validation_size"]),
                                                   factor_penalties=True, likelihood_evaluation_budget=ev),
            "lvgp_active_u": lambda: active_u_lvgp_order(xc, xk, y, initial, top, batch, likelihood_evaluation_budget=ev),
        }
        order = {m: orders[m]() for m in methods}
        init_hash = hashlib.sha256(np.asarray(initial, dtype=np.int64).tobytes()).hexdigest()
        for b in budgets:
            res = {}
            for m in methods:
                idx = order[m][:b]
                pred = fit_predict(m, xc, xk, y, idx, oc, ok, ev, levels)
                met = classification_metrics(oy, pred)
                met["discovered_failures"] = int(np.sum(y[idx] <= 0.0))
                met["initial_failures"] = int(np.sum(y[idx[:init_n]] <= 0.0))
                res[m] = met
            raw.append({"benchmark": a.benchmark, "repeat": r, "pool_skip": skip, "budget": b,
                        "candidate_count": len(y), "oracle_count": len(oy),
                        "candidate_prevalence": float(np.mean(y <= 0)), "initial_design_sha256": init_hash,
                        "methods": res})
        print(f"completed {a.benchmark} instance {r + 1}/{n_rep}", flush=True)
    summary = {str(b): {m: {k: mean_std([float(x["methods"][m][k]) for x in raw if x["budget"] == b])
                            for k in ("recall", "precision", "f1", "discovered_failures")}
                        for m in methods} for b in budgets}
    dump_json(a.output, {"status": "complete_standard_benchmark_shard", "registry": reg,
                         "summary": summary, "raw_runs": raw})


if __name__ == "__main__":
    main()
