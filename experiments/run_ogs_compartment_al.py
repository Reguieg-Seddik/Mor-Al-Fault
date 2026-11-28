"""Closed-compartment campaign: active learning with OpenGeoSys as the oracle where
the frozen recalibrated model M0-R is expected to be imperfect.

The sub-GMB has 18 configurations: the 12 open-reservoir configurations of
ogs_oracle_v1 (pools and test set reused unchanged) and the 6 single-planar
closed-compartment configurations simulated for this campaign.  M0-R is frozen
(coefficients from the open-reservoir sentinels) and does not represent
compartment boundaries.

Replicate r selects from its own pool: open pool_r (360 runs) plus closed
pool_r (180 runs).  Held-out evaluation uses only the independent test set
(480 open + 240 closed runs), which no replicate sees, so evaluation sets do
not overlap between replicates.

Arms (paired within replicate; common 36-point balanced QMC start):
  balanced_qmc, random_continuation, mor_al_fault, lvgp_active_u     no prior
  m0r_qmc, m0r_random, m0r_active_u, m0r_lvgp_active_u               M0-R prior mean
  ko_active_u       Kennedy-O'Hagan-type mean rho * M0-R, rho by least squares
                    on the selected runs at every refit; Active-U on the residual
  loo_active_u      prior mean chosen on D0 by the LOO rule among {0, M0, M0-R};
                    Active-U on the residual (complete proposed workflow)
Screens without OGS runs: M0, M0-R.

Predictions (mean and standard deviation) of every arm on the test set are
stored for the secondary analyses (conservative flagging, transfer diagnostics).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from paper1.acquisition import u_score
from paper1.config_io import dump_json, load_yaml_compatible
from paper1.gmb import Configuration
from paper1.latent_gp import LatentVariableGaussianProcess
from paper1.metrics import classification_metrics
from paper1.mixed_gp import MixedGaussianProcess
from paper1.recalibrated_model import RecalibratedFaultModel
from paper1.reduced_model import ReducedFaultModel
from paper1.scenario_generator import encode_scenarios
from registry_lock import verify_lock
from run_factorial_ablation import random_completion
from run_ogs_oracle_al import load_set

ARMS = ("balanced_qmc", "random_continuation", "mor_al_fault", "lvgp_active_u",
        "m0r_qmc", "m0r_random", "m0r_active_u", "m0r_lvgp_active_u", "ko_active_u", "loo_active_u")


def configurations18(reg: dict) -> list[Configuration]:
    sub = reg["sub_gmb"]
    return [Configuration(a, w, "single_planar", s) for a in sub["fault_hydraulic_architecture"]
            for w in sub["well_fault_relation"] for s in sub["stress_regime"]]


def fit_factor(xc, xk, r, ev):
    return MixedGaussianProcess.fit_factor_budgeted(xc, xk, r, evaluation_budget=ev)


def fit_lvgp(xc, xk, r, ev, levels):
    return LatentVariableGaussianProcess.fit_budgeted(xc, xk, r, category_levels=levels, evaluation_budget=ev)


def rho_ls(y, low):
    d = float(np.dot(low, low))
    return float(np.dot(low, y) / d) if d > 0 else 0.0


def active_order(xc, xk, y, low, initial, budget, batch, fit, scaled=False):
    """Active-U on y - mean, mean = low (or rho * low when scaled)."""
    selected = list(initial[:budget])
    available = np.ones(len(y), dtype=bool)
    available[selected] = False
    while len(selected) < budget:
        rho = rho_ls(y[selected], low[selected]) if scaled else 1.0
        mean_all = rho * low
        gp = fit(xc[selected], xk[selected], y[selected] - mean_all[selected])
        cand = np.flatnonzero(available)
        mu, sd = gp.predict(xc[cand], xk[cand], return_std=True)
        score = u_score(mean_all[cand] + mu, sd)
        take = min(batch, budget - len(selected), len(cand))
        chosen = cand[np.lexsort((cand, score))[:take]].tolist()
        selected.extend(chosen)
        available[chosen] = False
    return selected


def loo_rmse(xc, xk, y, low, idx, ev):
    idx = np.asarray(idx)
    r = y[idx] - low[idx]
    pred = np.empty(len(idx))
    for i in range(len(idx)):
        keep = np.delete(np.arange(len(idx)), i)
        gp = fit_factor(xc[idx[keep]], xk[idx[keep]], r[keep], ev)
        pred[i] = float(gp.predict(xc[idx[[i]]], xk[idx[[i]]])[0]) + low[idx[i]]
    return float(np.sqrt(np.mean((y[idx] - pred) ** 2)))


def combine(a, b):
    scen = a[0] + b[0]
    return scen, np.concatenate([a[1], b[1]]), a[2] + b[2]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--registry", type=Path, default=ROOT / "experiments" / "ogs_compartment_campaign_v1.yaml")
    p.add_argument("--lock", type=Path, default=ROOT / "experiments" / "ogs_compartment_campaign_v1.lock.json")
    p.add_argument("--labels", choices=("ogs", "m0r_development"), default="ogs")
    p.add_argument("--replicates", type=int, help="development only: fewer replicates")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    verify_lock(a.registry.resolve(), a.lock.resolve())
    if a.output.exists():
        raise FileExistsError(a.output)
    if a.labels == "ogs" and a.replicates is not None:
        raise ValueError("--replicates is for development labels only")
    reg = load_yaml_compatible(a.registry)
    cal = load_yaml_compatible(ROOT / "numerical_gate" / "recalibrated_m0r_calibration.json")
    m0r = RecalibratedFaultModel(stress_path_coefficient=cal["stress_path_coefficient"], time_factor=cal["time_factor"])
    m0 = ReducedFaultModel()
    cfgs = configurations18(reg)
    open_root = ROOT / "numerical_gate" / "ogs_oracle_v1"
    closed_root = ROOT / "numerical_gate" / "ogs_compartment_v1"
    n_rep = int(reg["replicates"]) if a.replicates is None else a.replicates
    lab = a.labels
    test = combine(load_set(open_root / "test_manifest.csv", open_root / "runs", lab, m0r),
                   load_set(closed_root / "test_manifest.csv", closed_root / "runs", lab, m0r))
    t_c, t_k, _ = encode_scenarios(test[0], cfgs)
    t_y = test[1]
    t_m0r = np.asarray([m0r.evaluate(s).margin_mpa for s in test[0]])
    t_m0 = np.asarray([m0.evaluate(s).margin_mpa for s in test[0]])
    t_closed = np.asarray([s.configuration.well_fault_relation == "closed_compartment" for s in test[0]])
    per = int(reg["pool_per_configuration"])
    budgets = [int(b) for b in reg["budgets"]]
    top, batch, init = max(budgets), int(reg["batch_size"]), int(reg["initial_design_size"])
    ref_eval, deep_eval = int(reg["reference_evaluation_budget"]), int(reg["lvgp_evaluation_budget"])
    missing = {"test": int(reg["test_per_configuration_open"]) * 12 + int(reg["test_per_configuration"]) * 6 - len(t_y)}
    raw = []
    for r in range(n_rep):
        pool = combine(load_set(open_root / f"pool_{r:02d}_manifest.csv", open_root / "runs", lab, m0r),
                       load_set(closed_root / f"pool_{r:02d}_manifest.csv", closed_root / "runs", lab, m0r))
        scen, y, ids = pool
        missing[f"pool_{r:02d}"] = per * 18 - len(y)
        xc, xk, _ = encode_scenarios(scen, cfgs)
        low_m0r = np.asarray([m0r.evaluate(s).margin_mpa for s in scen])
        low_m0 = np.asarray([m0.evaluate(s).margin_mpa for s in scen])
        # balanced round-robin over the 18 configurations, manifest order within a configuration
        by_cfg = {c.identifier: [] for c in cfgs}
        for i, s in enumerate(scen):
            by_cfg[s.configuration.identifier].append(i)
        qmc = [by_cfg[c.identifier][w] for w in range(per) for c in cfgs if w < len(by_cfg[c.identifier])]
        initial = qmc[:init]
        levels = tuple(int(np.max(xk[:, f])) + 1 for f in range(xk.shape[1]))
        rnd = random_completion(initial, len(y), top, int(reg["random_seed_base"]) + r)
        zero = np.zeros_like(y)
        ff = lambda c, k, t: fit_factor(c, k, t, ref_eval)
        fl = lambda c, k, t: fit_lvgp(c, k, t, deep_eval, levels)
        loo = {"zero": loo_rmse(xc, xk, y, zero, initial, ref_eval),
               "M0": loo_rmse(xc, xk, y, low_m0, initial, ref_eval),
               "M0-R": loo_rmse(xc, xk, y, low_m0r, initial, ref_eval)}
        chosen_prior = min(loo, key=loo.get)
        low_loo = {"zero": zero, "M0": low_m0, "M0-R": low_m0r}[chosen_prior]
        orders = {
            "balanced_qmc": qmc[:top], "random_continuation": rnd,
            "mor_al_fault": active_order(xc, xk, y, zero, initial, top, batch, ff),
            "lvgp_active_u": active_order(xc, xk, y, zero, initial, top, batch, fl),
            "m0r_qmc": qmc[:top], "m0r_random": rnd,
            "m0r_active_u": active_order(xc, xk, y, low_m0r, initial, top, batch, ff),
            "m0r_lvgp_active_u": active_order(xc, xk, y, low_m0r, initial, top, batch, fl),
            "ko_active_u": active_order(xc, xk, y, low_m0r, initial, top, batch, ff, scaled=True),
            "loo_active_u": active_order(xc, xk, y, low_loo, initial, top, batch, ff),
        }
        mean_of = {"balanced_qmc": (zero, None), "random_continuation": (zero, None), "mor_al_fault": (zero, None),
                   "lvgp_active_u": (zero, None), "m0r_qmc": (low_m0r, t_m0r), "m0r_random": (low_m0r, t_m0r),
                   "m0r_active_u": (low_m0r, t_m0r), "m0r_lvgp_active_u": (low_m0r, t_m0r),
                   "ko_active_u": (low_m0r, t_m0r),
                   "loo_active_u": (low_loo, {"zero": None, "M0": t_m0, "M0-R": t_m0r}[chosen_prior])}
        for budget in budgets:
            methods, preds = {}, {}
            for name, order in orders.items():
                idx = order[:budget]
                low_pool, low_test = mean_of[name]
                rho = rho_ls(y[idx], low_pool[idx]) if name == "ko_active_u" else 1.0
                fit = fl if "lvgp" in name else ff
                gp = fit(xc[idx], xk[idx], y[idx] - rho * low_pool[idx])
                mu, sd = gp.predict(t_c, t_k, return_std=True)
                pred = mu + (0.0 if low_test is None else rho * low_test)
                m = {"all": classification_metrics(t_y, pred),
                     "closed": classification_metrics(t_y[t_closed], pred[t_closed]),
                     "open": classification_metrics(t_y[~t_closed], pred[~t_closed]),
                     "selected_failures": int(np.sum(y[idx] <= 0.0)),
                     "selected_closed": int(sum(scen[i].configuration.well_fault_relation == "closed_compartment" for i in idx)),
                     "rmse_margin_mpa": float(np.sqrt(np.mean((pred - t_y) ** 2)))}
                if name == "ko_active_u":
                    m["rho"] = rho
                methods[name] = m
                preds[name] = {"mean": np.round(pred, 4).tolist(), "std": np.round(sd, 4).tolist()}
            screens = {}
            for sname, v in (("M0", t_m0), ("M0-R", t_m0r)):
                screens[sname] = {"all": classification_metrics(t_y, v), "closed": classification_metrics(t_y[t_closed], v[t_closed]),
                                  "open": classification_metrics(t_y[~t_closed], v[~t_closed])}
            raw.append({"replicate": r, "budget": budget, "pool_size": int(len(y)),
                        "pool_prevalence": float(np.mean(y <= 0.0)), "loo_rmse_on_d0": loo, "loo_choice": chosen_prior,
                        "methods": methods, "screens_without_ogs": screens, "test_predictions": preds,
                        "selected_case_ids": {n: [ids[i] for i in o[:budget]] for n, o in orders.items()}})
        print(f"replicate {r} done; LOO choice {chosen_prior}", flush=True)
    dump_json(a.output, {"status": "ogs_compartment_campaign_v1", "labels": lab, "missing_runs": missing,
                         "test_case_ids": test[2], "test_truth": np.round(t_y, 4).tolist(),
                         "test_closed": t_closed.tolist(), "test_m0r": np.round(t_m0r, 4).tolist(),
                         "raw_runs": raw})


if __name__ == "__main__":
    main()
