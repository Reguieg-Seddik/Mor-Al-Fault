"""Smeaheia site campaign: active learning with OpenGeoSys as the oracle.

16 site configurations; replicate r selects from its own pool (400 runs);
evaluation on the independent test set (1,600 runs).  Arms are paired within a
replicate and share the 32-point balanced QMC start (2 per configuration).
"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "site"), str(ROOT / "experiments")]
from paper1.config_io import dump_json
from paper1.gmb import Configuration, category_codebook, DIMENSION_ORDER
from paper1.metrics import classification_metrics
from paper1.reduced_model import Scenario
from registry_lock import verify_lock
from run_factorial_ablation import random_completion
from run_ogs_compartment_al import active_order, fit_factor, fit_lvgp, loo_rmse
from run_site_batch import REG, LOCK
from site_gmb import NAMES, configurations, ranges
from site_m0r import generic_m0r, site_m0r


def load(manifest, root, labels, model):
    scen, y, ids = [], [], []
    for row in csv.DictReader(manifest.open(encoding="utf-8")):
        c = Configuration(row["fault_hydraulic_architecture"], row["well_fault_relation"], row["structural_continuity"], "normal")
        s = Scenario(configuration=c, **{n: float(row[n]) for n in NAMES})
        if labels == "ogs":
            p = root / row["case_id"] / "result.json"
            r = json.loads(p.read_text()) if p.exists() else None
            if not r or not r.get("ogs_final"):
                continue
            v = float(r["ogs_final"]["patch100_minimum_margin_mpa"])
        else:
            v = model.evaluate(s).margin_mpa
        scen.append(s); y.append(v); ids.append(row["case_id"])
    return scen, np.asarray(y), ids


def encode(scen, cfgs):
    book = category_codebook(cfgs)
    xc = np.zeros((len(scen), len(NAMES)))
    xk = np.zeros((len(scen), len(DIMENSION_ORDER)), dtype=int)
    for i, s in enumerate(scen):
        rg = ranges(s.configuration)
        for j, n in enumerate(NAMES):
            lo, hi = rg[n]
            xc[i, j] = 0.0 if hi == lo else (getattr(s, n) - lo) / (hi - lo)
        xk[i] = [book[n][getattr(s.configuration, n)] for n in DIMENSION_ORDER]
    return xc, xk


def physics_order(low, initial, budget):
    sel = list(initial[:budget])
    rest = [i for i in np.argsort(np.abs(low), kind="stable") if i not in set(sel)]
    return (sel + rest)[:budget]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labels", choices=("ogs", "m0r_development"), default="ogs")
    p.add_argument("--replicates", type=int)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    verify_lock(REG, LOCK)
    if a.output.exists():
        raise FileExistsError(a.output)
    reg = json.loads(REG.read_text())
    gen = generic_m0r()
    site = site_m0r() if a.labels == "ogs" else gen
    cfgs = configurations()
    M = ROOT / "site" / "manifests"
    runs = ROOT / "site" / "runs"
    n_rep = int(reg["replicates"]) if a.replicates is None else a.replicates
    t_s, t_y, t_ids = load(M / "test_manifest.csv", runs, a.labels, gen)
    t_c, t_k = encode(t_s, cfgs)
    t_site = np.array([site.evaluate(s).margin_mpa for s in t_s])
    t_gen = np.array([gen.evaluate(s).margin_mpa for s in t_s])
    t_bnd = np.array([s.configuration.well_fault_relation == "bounding" for s in t_s])
    per, budgets = int(reg["pool_per_configuration"]), [int(b) for b in reg["budgets"]]
    top, batch, init = max(budgets), int(reg["batch_size"]), int(reg["initial_design_size"])
    ref_eval, deep_eval = int(reg["reference_evaluation_budget"]), int(reg["lvgp_evaluation_budget"])
    missing = {"test": int(reg["test_per_configuration"]) * len(cfgs) - len(t_y)}
    raw = []
    for r in range(n_rep):
        scen, y, ids = load(M / f"pool_{r:02d}_manifest.csv", runs, a.labels, gen)
        missing[f"pool_{r:02d}"] = per * len(cfgs) - len(y)
        xc, xk = encode(scen, cfgs)
        low_site = np.array([site.evaluate(s).margin_mpa for s in scen])
        low_gen = np.array([gen.evaluate(s).margin_mpa for s in scen])
        zero = np.zeros_like(y)
        by = {c.identifier: [] for c in cfgs}
        for i, s in enumerate(scen):
            by[s.configuration.identifier].append(i)
        qmc = [by[c.identifier][w] for w in range(per) for c in cfgs if w < len(by[c.identifier])]
        initial = qmc[:init]
        levels = tuple(int(np.max(np.concatenate([xk[:, f], t_k[:, f]]))) + 1 for f in range(xk.shape[1]))
        rnd = random_completion(initial, len(y), top, int(reg["random_seed_base"]) + r)
        ff = lambda c, k, t: fit_factor(c, k, t, ref_eval)
        fl = lambda c, k, t: fit_lvgp(c, k, t, deep_eval, levels)
        loo = {"zero": loo_rmse(xc, xk, y, zero, initial, ref_eval),
               "generic M0-R": loo_rmse(xc, xk, y, low_gen, initial, ref_eval),
               "site M0-R": loo_rmse(xc, xk, y, low_site, initial, ref_eval)}
        choice = min(loo, key=loo.get)
        low_loo, t_loo = {"zero": (zero, None), "generic M0-R": (low_gen, t_gen), "site M0-R": (low_site, t_site)}[choice]
        orders = {"balanced_qmc": qmc[:top], "random_continuation": rnd,
                  "mor_al_fault": active_order(xc, xk, y, zero, initial, top, batch, ff),
                  "m0r_qmc": qmc[:top], "m0r_random": rnd,
                  "m0r_active_u": active_order(xc, xk, y, low_site, initial, top, batch, ff),
                  "m0r_physics_only": physics_order(low_site, initial, top),
                  "m0r_generic_active_u": active_order(xc, xk, y, low_gen, initial, top, batch, ff),
                  "m0r_lvgp_active_u": active_order(xc, xk, y, low_site, initial, top, batch, fl),
                  "loo_active_u": active_order(xc, xk, y, low_loo, initial, top, batch, ff)}
        means = {"balanced_qmc": (zero, None), "random_continuation": (zero, None), "mor_al_fault": (zero, None),
                 "m0r_generic_active_u": (low_gen, t_gen), "loo_active_u": (low_loo, t_loo)}
        for b in budgets:
            methods, preds = {}, {}
            for name, order in orders.items():
                idx = order[:b]
                lp, lt = means.get(name, (low_site, t_site))
                gp = (fl if "lvgp" in name else ff)(xc[idx], xk[idx], y[idx] - lp[idx])
                mu, sd = gp.predict(t_c, t_k, return_std=True)
                pred = mu + (0.0 if lt is None else lt)
                methods[name] = {"all": classification_metrics(t_y, pred),
                                 "bounding": classification_metrics(t_y[t_bnd], pred[t_bnd]),
                                 "self_juxtaposed": classification_metrics(t_y[~t_bnd], pred[~t_bnd]),
                                 "selected_failures": int(np.sum(y[idx] <= 0)),
                                 "selected_bounding": int(sum(scen[i].configuration.well_fault_relation == "bounding" for i in idx)),
                                 "rmse_margin_mpa": float(np.sqrt(np.mean((pred - t_y) ** 2)))}
                preds[name] = {"mean": np.round(pred, 4).tolist(), "std": np.round(sd, 4).tolist()}
            screens = {n: {"all": classification_metrics(t_y, v), "bounding": classification_metrics(t_y[t_bnd], v[t_bnd]),
                           "self_juxtaposed": classification_metrics(t_y[~t_bnd], v[~t_bnd])}
                       for n, v in (("site M0-R", t_site), ("generic M0-R", t_gen))}
            raw.append({"replicate": r, "budget": b, "pool_size": int(len(y)), "pool_failures": int(np.sum(y <= 0)),
                        "loo_rmse_on_d0": loo, "loo_choice": choice, "methods": methods, "screens_without_ogs": screens,
                        "test_predictions": preds, "selected_case_ids": {n: [ids[i] for i in o[:b]] for n, o in orders.items()}})
        print(f"replicate {r} done; LOO {choice}", flush=True)
    dump_json(a.output, {"status": "smeaheia_site_campaign_v1", "labels": a.labels, "missing_runs": missing,
                         "test_case_ids": t_ids, "test_truth": np.round(t_y, 4).tolist(), "test_bounding": t_bnd.tolist(),
                         "test_site_m0r": np.round(t_site, 4).tolist(), "test_generic_m0r": np.round(t_gen, 4).tolist(),
                         "raw_runs": raw})


if __name__ == "__main__":
    main()
