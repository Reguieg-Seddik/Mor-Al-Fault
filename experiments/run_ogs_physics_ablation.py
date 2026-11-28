"""Physics-prior ablation with OpenGeoSys as the oracle.

All four physics-informed arms use M0-R as the GP prior mean and learn the
residual OGS - M0-R; they differ only in how OGS runs are selected (or, for
LVGP, also in the categorical kernel). The four data-driven arms of the v1
campaign and the M0-R screen without OGS runs are evaluated alongside.

Each replicate r selects from its own pool (360 fully simulated candidates;
OGS is deterministic, so pool-based selection equals on-demand simulation).
Held-out evaluation uses (i) the extended set = 480-run test set plus every
other pool, none of which the method has seen, and (ii) the 480-run test set.

Arms (paired within replicate; common 24-point balanced QMC start):
  balanced_qmc, random_continuation, mor_al_fault, lvgp_active_u   (no prior)
  m0r_qmc            QMC continuation, per-factor GP on the residual
  m0r_random         random continuation, per-factor GP on the residual
  m0r_active_u       Active-U on M0-R + per-factor GP residual (proposed)
  m0r_lvgp_active_u  Active-U on M0-R + LVGP residual (200 evaluations)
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
from run_pilot import active_u_factor_gp_order, active_u_lvgp_order

PRIOR_ARMS = ("m0r_qmc", "m0r_random", "m0r_active_u", "m0r_lvgp_active_u")


def residual_lvgp_order(xc, xk, y, prior, initial, budget, batch, evaluations, levels):
    selected = list(initial[:budget])
    available = np.ones(len(y), dtype=bool)
    available[selected] = False
    resid = y - prior
    while len(selected) < budget:
        gp = LatentVariableGaussianProcess.fit_budgeted(xc[selected], xk[selected], resid[selected],
                                                        category_levels=levels, evaluation_budget=evaluations)
        cand = np.flatnonzero(available)
        mean, std = gp.predict(xc[cand], xk[cand], return_std=True)
        score = u_score(prior[cand] + mean, std)
        take = min(batch, budget - len(selected), len(cand))
        chosen = cand[np.lexsort((cand, score))[:take]].tolist()
        selected.extend(chosen)
        available[chosen] = False
    return selected


def metrics(truth, pred, selected_y):
    m = classification_metrics(truth, pred)
    m["selected_failures"] = int(np.sum(selected_y <= 0.0))
    m["rmse_margin_mpa"] = float(np.sqrt(np.mean((pred - truth) ** 2)))
    return m


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--registry", type=Path, default=ROOT / "experiments" / "ogs_physics_ablation_v1.yaml")
    p.add_argument("--lock", type=Path, default=ROOT / "experiments" / "ogs_physics_ablation_v1.lock.json")
    p.add_argument("--root", type=Path, default=ROOT / "numerical_gate" / "ogs_oracle_v1")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    verify_lock(a.registry.resolve(), a.lock.resolve())
    if a.output.exists():
        raise FileExistsError(a.output)
    reg = load_yaml_compatible(a.registry)
    cal = load_yaml_compatible(ROOT / "numerical_gate" / "recalibrated_m0r_calibration.json")
    m0r = RecalibratedFaultModel(stress_path_coefficient=cal["stress_path_coefficient"],
                                 time_factor=cal["time_factor"])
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
    missing = {"test": int(reg["test_per_configuration"]) * len(cfgs) - len(sets["test"][1])}
    budgets = [int(b) for b in reg["budgets"]]
    top, batch, init = max(budgets), int(reg["batch_size"]), int(reg["initial_design_size"])
    ref_eval, deep_eval = int(reg["reference_evaluation_budget"]), int(reg["lvgp_evaluation_budget"])
    raw = []
    for r in range(n_rep):
        own = f"pool_{r:02d}"
        pool_s, pool_y, pool_ids = sets[own]
        missing[own] = per * len(cfgs) - len(pool_y)
        xc, xk = enc[own]
        prior = prior_all[own]
        index = {cid: i for i, cid in enumerate(pool_ids)}
        rr = [f"P{r:02d}-{c * per + w:04d}" for w in range(per) for c in range(len(cfgs))]
        qmc = [index[c] for c in rr if c in index]
        initial = qmc[:init]
        levels = tuple(int(np.max(xk[:, f])) + 1 for f in range(xk.shape[1]))  # as in v1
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
        }
        others = [n for n in sets if n != own]
        ev_c = np.vstack([enc[n][0] for n in others])
        ev_k = np.vstack([enc[n][1] for n in others])
        ev_y = np.concatenate([sets[n][1] for n in others])
        ev_prior = np.concatenate([prior_all[n] for n in others])
        ev_m0 = np.concatenate([m0_all[n] for n in others])
        n_test = len(sets["test"][1])  # "test" is first in `others`
        for budget in budgets:
            methods_ext, methods_test = {}, {}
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
                    gp = MixedGaussianProcess.fit_factor_budgeted(xc[idx], xk[idx], pool_y[idx] - prior[idx],
                                                                  evaluation_budget=ref_eval)
                    pred = ev_prior + gp.predict(ev_c, ev_k)
                else:
                    gp = MixedGaussianProcess.fit_factor_budgeted(xc[idx], xk[idx], pool_y[idx], evaluation_budget=ref_eval)
                    pred = gp.predict(ev_c, ev_k)
                methods_ext[name] = metrics(ev_y, pred, pool_y[idx])
                methods_test[name] = metrics(ev_y[:n_test], pred[:n_test], pool_y[idx])
            screens = {"extended": {"M0": classification_metrics(ev_y, ev_m0), "M0-R": classification_metrics(ev_y, ev_prior)},
                       "test": {"M0": classification_metrics(ev_y[:n_test], ev_m0[:n_test]),
                                "M0-R": classification_metrics(ev_y[:n_test], ev_prior[:n_test])}}
            for scope in screens.values():
                for s in scope.values():
                    s["selected_failures"] = 0
            raw.append({"replicate": r, "budget": budget, "pool_size": len(pool_y),
                        "pool_prevalence": float(np.mean(pool_y <= 0.0)),
                        "extended_size": int(len(ev_y)), "extended_failures": int(np.sum(ev_y <= 0.0)),
                        "methods_extended": methods_ext, "methods_test": methods_test,
                        "screens_without_ogs": screens,
                        "selected_case_ids": {n: [pool_ids[i] for i in o[:budget]] for n, o in orders.items()}})
        print(f"replicate {r} done", flush=True)
    dump_json(a.output, {"status": "ogs_physics_prior_ablation", "registry": reg, "missing_runs": missing,
                         "raw_runs": raw})


if __name__ == "__main__":
    main()
