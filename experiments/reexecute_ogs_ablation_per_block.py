"""Post-hoc re-execution of the locked physics-prior ablation with per-block output.

Reproduces run_ogs_physics_ablation.py exactly (same imports, orders, fits and
evaluation sets) and additionally stores, for every replicate, budget and
arm, the confusion counts on each evaluation block (the 480-run test set and
each of the eleven other pools).  These counts allow sensitivity analyses of
the overlapping extended held-out sets (crossed bootstrap, common test set,
disjoint evaluation).  The script also records, per replicate:

* a leave-one-out (LOO) comparison on the 24-run initial design of a GP with
  M0-R as prior mean, a GP with M0 as prior mean and a zero-mean GP
  (criterion for using a reduced model as prior);
* an exploratory arm with M0 (uncorrected) as prior mean, Active-U on its
  residual, to check what the criterion would have protected against.

The aggregate metrics must reproduce the registered results file; the check
is written to the output.  Nothing here is part of the registry lock.
"""

from __future__ import annotations

import argparse
import json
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
from paper1.recalibrated_model import RecalibratedFaultModel
from paper1.reduced_model import ReducedFaultModel
from paper1.scenario_generator import encode_scenarios
from build_ogs_oracle_manifests import configurations
from registry_lock import verify_lock
from run_factorial_ablation import random_completion
from run_ogs_oracle_al import load_set, residual_order
from run_ogs_physics_ablation import PRIOR_ARMS, residual_lvgp_order
from run_pilot import active_u_factor_gp_order, active_u_lvgp_order


def counts(truth, pred):
    t, p = truth <= 0.0, pred <= 0.0
    return [int(np.sum(t & p)), int(np.sum(t & ~p)), int(np.sum(~t & p)), int(np.sum(~t & ~p))]  # tp fn fp tn


def loo(xc, xk, y, prior, idx, evaluations):
    """LOO predictions on the initial design for a GP on y - prior."""
    idx = np.asarray(idx)
    r = y[idx] - prior[idx]
    mu, sd = np.zeros(len(idx)), np.zeros(len(idx))
    for i in range(len(idx)):
        keep = np.delete(np.arange(len(idx)), i)
        gp = MixedGaussianProcess.fit_factor_budgeted(xc[idx[keep]], xk[idx[keep]], r[keep], evaluation_budget=evaluations)
        m, s = gp.predict(xc[idx[[i]]], xk[idx[[i]]], return_std=True)
        mu[i], sd[i] = float(m[0]) + prior[idx[i]], max(float(s[0]), 1e-9)
    yt = y[idx]
    nlpd = float(np.mean(0.5 * np.log(2 * np.pi * sd**2) + 0.5 * ((yt - mu) / sd) ** 2))
    return {"rmse": float(np.sqrt(np.mean((yt - mu) ** 2))), "sign_agreement": float(np.mean((yt <= 0) == (mu <= 0))),
            "nlpd": nlpd}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--registry", type=Path, default=ROOT / "experiments" / "ogs_physics_ablation_v1.yaml")
    p.add_argument("--lock", type=Path, default=ROOT / "experiments" / "ogs_physics_ablation_v1.lock.json")
    p.add_argument("--root", type=Path, default=ROOT / "numerical_gate" / "ogs_oracle_v1")
    p.add_argument("--registered", type=Path, default=ROOT / "outputs" / "ogs_physics_ablation_v1_results.json")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    verify_lock(a.registry.resolve(), a.lock.resolve())
    if a.output.exists():
        raise FileExistsError(a.output)
    reg = load_yaml_compatible(a.registry)
    cal = load_yaml_compatible(ROOT / "numerical_gate" / "recalibrated_m0r_calibration.json")
    m0r = RecalibratedFaultModel(stress_path_coefficient=cal["stress_path_coefficient"], time_factor=cal["time_factor"])
    m0 = ReducedFaultModel()
    cfgs = configurations(reg)
    n_rep = int(reg["replicates"])
    sets = {"test": load_set(a.root / "test_manifest.csv", a.root / "runs", "ogs", m0r)}
    for r in range(n_rep):
        sets[f"pool_{r:02d}"] = load_set(a.root / f"pool_{r:02d}_manifest.csv", a.root / "runs", "ogs", m0r)
    enc, prior_all, m0_all = {}, {}, {}
    for name, (scen, y, ids) in sets.items():
        xc, xk, _ = encode_scenarios(scen, cfgs)
        enc[name] = (xc, xk)
        prior_all[name] = np.asarray([m0r.evaluate(s).margin_mpa for s in scen])
        m0_all[name] = np.asarray([m0.evaluate(s).margin_mpa for s in scen])
    per = int(reg["pool_per_configuration"])
    budgets = [int(b) for b in reg["budgets"]]
    top, batch, init = max(budgets), int(reg["batch_size"]), int(reg["initial_design_size"])
    ref_eval, deep_eval = int(reg["reference_evaluation_budget"]), int(reg["lvgp_evaluation_budget"])
    registered = json.loads(a.registered.read_text(encoding="utf-8"))["raw_runs"]
    rows, max_dev = [], 0.0
    for r in range(n_rep):
        own = f"pool_{r:02d}"
        pool_s, pool_y, pool_ids = sets[own]
        xc, xk = enc[own]
        prior, prior_m0 = prior_all[own], m0_all[own]
        index = {cid: i for i, cid in enumerate(pool_ids)}
        rr = [f"P{r:02d}-{c * per + w:04d}" for w in range(per) for c in range(len(cfgs))]
        qmc = [index[c] for c in rr if c in index]
        initial = qmc[:init]
        levels = tuple(int(np.max(xk[:, f])) + 1 for f in range(xk.shape[1]))
        rnd = random_completion(initial, len(pool_y), top, int(reg["random_seed_base"]) + r)
        orders = {
            "balanced_qmc": qmc[:top],
            "random_continuation": rnd,
            "mor_al_fault": active_u_factor_gp_order(xc, xk, pool_y, initial, top, batch, likelihood_evaluation_budget=ref_eval),
            "lvgp_active_u": active_u_lvgp_order(xc, xk, pool_y, initial, top, batch, likelihood_evaluation_budget=deep_eval),
            "m0r_qmc": qmc[:top],
            "m0r_random": rnd,
            "m0r_active_u": residual_order(xc, xk, pool_y, prior, initial, top, batch, ref_eval),
            "m0r_lvgp_active_u": residual_lvgp_order(xc, xk, pool_y, prior, initial, top, batch, deep_eval, levels),
            "m0_active_u_exploratory": residual_order(xc, xk, pool_y, prior_m0, initial, top, batch, ref_eval),
        }
        criterion = {"M0-R": loo(xc, xk, pool_y, prior, initial, ref_eval),
                     "M0": loo(xc, xk, pool_y, prior_m0, initial, ref_eval),
                     "zero": loo(xc, xk, pool_y, np.zeros_like(pool_y), initial, ref_eval)}
        others = [n for n in sets if n != own]
        bounds = np.cumsum([0] + [len(sets[n][1]) for n in others])
        ev_c = np.vstack([enc[n][0] for n in others])
        ev_k = np.vstack([enc[n][1] for n in others])
        ev_y = np.concatenate([sets[n][1] for n in others])
        ev_prior = np.concatenate([prior_all[n] for n in others])
        ev_m0 = np.concatenate([m0_all[n] for n in others])
        for budget in budgets:
            per_block = {}
            reg_row = next(x for x in registered if x["replicate"] == r and x["budget"] == budget)
            for name, order in orders.items():
                idx = order[:budget]
                if name == "lvgp_active_u":
                    gp = LatentVariableGaussianProcess.fit_budgeted(xc[idx], xk[idx], pool_y[idx], category_levels=levels,
                                                                    evaluation_budget=deep_eval)
                    pred = gp.predict(ev_c, ev_k)
                elif name == "m0r_lvgp_active_u":
                    gp = LatentVariableGaussianProcess.fit_budgeted(xc[idx], xk[idx], pool_y[idx] - prior[idx],
                                                                    category_levels=levels, evaluation_budget=deep_eval)
                    pred = ev_prior + gp.predict(ev_c, ev_k)
                elif name in PRIOR_ARMS:
                    gp = MixedGaussianProcess.fit_factor_budgeted(xc[idx], xk[idx], pool_y[idx] - prior[idx], evaluation_budget=ref_eval)
                    pred = ev_prior + gp.predict(ev_c, ev_k)
                elif name == "m0_active_u_exploratory":
                    gp = MixedGaussianProcess.fit_factor_budgeted(xc[idx], xk[idx], pool_y[idx] - prior_m0[idx], evaluation_budget=ref_eval)
                    pred = ev_m0 + gp.predict(ev_c, ev_k)
                else:
                    gp = MixedGaussianProcess.fit_factor_budgeted(xc[idx], xk[idx], pool_y[idx], evaluation_budget=ref_eval)
                    pred = gp.predict(ev_c, ev_k)
                per_block[name] = {n: counts(ev_y[bounds[i]:bounds[i + 1]], pred[bounds[i]:bounds[i + 1]]) for i, n in enumerate(others)}
                if name in reg_row["methods_extended"]:
                    rec = classification_metrics(ev_y, pred)["recall"]
                    max_dev = max(max_dev, abs(rec - reg_row["methods_extended"][name]["recall"]))
            for scr, vals in (("M0-R screen", ev_prior), ("M0 screen", ev_m0)):
                per_block[scr] = {n: counts(ev_y[bounds[i]:bounds[i + 1]], vals[bounds[i]:bounds[i + 1]]) for i, n in enumerate(others)}
            rows.append({"replicate": r, "budget": budget, "own_pool": own, "blocks": others, "per_block_counts": per_block})
        rows_crit = criterion
        rows[-1]["loo_criterion"] = rows_crit
        rows[-2]["loo_criterion"] = rows_crit
        print(f"replicate {r} done; max recall deviation so far {max_dev:.2e}", flush=True)
    dump_json(a.output, {"status": "post_hoc_reexecution_per_block", "count_order": ["tp", "fn", "fp", "tn"],
                         "reproduction_max_abs_recall_deviation": max_dev, "rows": rows})


if __name__ == "__main__":
    main()
