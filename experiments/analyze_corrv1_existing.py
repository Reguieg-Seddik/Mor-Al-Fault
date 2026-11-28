"""Post-hoc analyses of the existing open-reservoir OpenGeoSys runs (review corrV1, part D).

Never overwrites; no new simulation.  Uses the 480-run test set and the twelve
360-run pools of ogs_oracle_v1 (all completed runs).

  conservative   M0-R screen with flagging thresholds g <= t, t in {0, 0.25, 0.5, 1}
  metric         reactivation states and M0-R recall under element / 50 m / 100 m
  fsp            plain FSP-type screen (literature benchmark L1: Theis pressure with
                 image wells, pore-pressure-only Coulomb, no poroelastic stress) and M0
  time_factor    M0-R recall, precision and margin RMSE over a grid of lambda and gamma
  nn             large-design reference: classifiers trained on 11 pools (about 3960
                 runs), tested on the 480 test runs (MLP and gradient boosting)
  cost           wall-clock of OGS runs and of one GP fit + Active-U scoring at n = 72
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from paper1.config_io import dump_json, load_yaml_compatible
from paper1.gmb import Configuration
from paper1.latent_gp import LatentVariableGaussianProcess
from paper1.literature_models import FSPTypeFaultModel
from paper1.metrics import classification_metrics
from paper1.mixed_gp import MixedGaussianProcess
from paper1.recalibrated_model import RecalibratedFaultModel
from paper1.reduced_model import ReducedFaultModel, Scenario
from paper1.scenario_generator import CONTINUOUS_NAMES, encode_scenarios
from paper1.acquisition import u_score

OUT = ROOT / "numerical_gate" / "corrv1_existing_analyses.json"
BASE = ROOT / "numerical_gate" / "ogs_oracle_v1"


def load(manifest: Path):
    recs = []
    for row in csv.DictReader(manifest.open(encoding="utf-8")):
        p = BASE / "runs" / row["case_id"] / "result.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        if not r.get("ogs_final"):
            continue
        cfg = Configuration(row["fault_hydraulic_architecture"], row["well_fault_relation"],
                            row["structural_continuity"], row["stress_regime"])
        s = Scenario(configuration=cfg, **{k: float(row[k]) for k in CONTINUOUS_NAMES})
        recs.append((row["case_id"], s, r))
    return recs


def rates(truth, pred_fail):
    t = truth <= 0
    tp, fn = int(np.sum(t & pred_fail)), int(np.sum(t & ~pred_fail))
    fp, tn = int(np.sum(~t & pred_fail)), int(np.sum(~t & ~pred_fail))
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "recall": tp / max(tp + fn, 1),
            "precision": tp / max(tp + fp, 1), "flagged": tp + fp, "flagged_fraction": (tp + fp) / len(truth)}


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    cal = load_yaml_compatible(ROOT / "numerical_gate" / "recalibrated_m0r_calibration.json")
    gamma, lam = cal["stress_path_coefficient"], cal["time_factor"]
    m0r = RecalibratedFaultModel(stress_path_coefficient=gamma, time_factor=lam)
    test = load(BASE / "test_manifest.csv")
    pools = {r: load(BASE / f"pool_{r:02d}_manifest.csv") for r in range(12)}
    allr = test + [x for r in range(12) for x in pools[r]]
    scen = [s for _, s, _ in allr]
    y = np.asarray([r["ogs_final"]["patch100_minimum_margin_mpa"] for _, _, r in allr])
    y50 = np.asarray([r["ogs_final"]["patch50_minimum_margin_mpa"] for _, _, r in allr])
    yel = np.asarray([r["ogs_final"]["element_minimum_margin_mpa"] for _, _, r in allr])
    g_m0r = np.asarray([m0r.evaluate(s).margin_mpa for s in scen])
    g_m0 = np.asarray([ReducedFaultModel().evaluate(s).margin_mpa for s in scen])
    g_fsp = np.asarray([FSPTypeFaultModel().evaluate(s).margin_mpa for s in scen])
    out = {"n_runs": int(len(y)), "n_reactivations_patch100": int(np.sum(y <= 0))}

    # conservative flagging
    out["conservative"] = {f"{t:g}": rates(y, g_m0r <= t) for t in (0.0, 0.25, 0.5, 1.0, 1.5)}
    miss = (y <= 0) & (g_m0r > 0)
    out["m0r_miss_margins"] = {"count": int(miss.sum()), "m0r_margin_max": float(g_m0r[miss].max()) if miss.any() else None,
                               "ogs_margin_min": float(y[miss].min()) if miss.any() else None}

    # failure metric
    out["metric"] = {}
    for name, yy in (("element", yel), ("patch50", y50), ("patch100", y)):
        out["metric"][name] = {"reactivations": int(np.sum(yy <= 0)), "m0r_screen": rates(yy, g_m0r <= 0),
                               "agreement_with_patch100": float(np.mean((yy <= 0) == (y <= 0))),
                               "mean_minus_patch100_mpa": float(np.mean(yy - y))}

    # FSP-type and M0 screens
    out["screens"] = {}
    for name, g in (("FSP-type (L1)", g_fsp), ("M0", g_m0), ("M0-R", g_m0r)):
        rr = rates(y, g <= 0)
        rr["rmse_margin_mpa"] = float(np.sqrt(np.mean((g - y) ** 2)))
        out["screens"][name] = rr
    regime = np.asarray([s.configuration.stress_regime for s in scen])
    out["screens_by_regime"] = {reg: {name: rates(y[regime == reg], g[regime == reg] <= 0)
                                      for name, g in (("FSP-type (L1)", g_fsp), ("M0", g_m0), ("M0-R", g_m0r))}
                                for reg in ("normal", "reverse")}

    # time factor / stress path sensitivity
    grid = []
    for lam_i in (0.2, 0.3, 0.42, 0.5, 0.6, 0.75, 1.0):
        for gam in (0.5, 0.66, 0.75):
            mod = RecalibratedFaultModel(stress_path_coefficient=gam, time_factor=lam_i)
            g = np.asarray([mod.evaluate(s).margin_mpa for s in scen])
            rr = rates(y, g <= 0)
            grid.append({"time_factor": lam_i, "gamma": gam, "recall": rr["recall"], "precision": rr["precision"],
                         "rmse": float(np.sqrt(np.mean((g - y) ** 2)))})
    out["m0r_coefficient_grid"] = grid

    # large-design classifier reference
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    cfgs = sorted({s.configuration for s in scen}, key=lambda c: c.identifier)

    def feats(recs, fit=None):
        xc, xk, _ = encode_scenarios([s for _, s, _ in recs], cfgs)
        return xc, xk
    nn = []
    for r in range(12):
        train = [x for k in range(12) if k != r for x in pools[k]]
        xc, xk = feats(train)
        tc, tk = feats(test)
        ytr = np.asarray([x[2]["ogs_final"]["patch100_minimum_margin_mpa"] <= 0 for x in train])
        yte = np.asarray([x[2]["ogs_final"]["patch100_minimum_margin_mpa"] for x in test])
        enc = OneHotEncoder(sparse_output=False).fit(np.vstack([xk, tk]))
        sc = StandardScaler().fit(xc)
        Xtr = np.hstack([sc.transform(xc), enc.transform(xk)])
        Xte = np.hstack([sc.transform(tc), enc.transform(tk)])
        mlp = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=2000, random_state=r).fit(Xtr, ytr)
        hgb = HistGradientBoostingClassifier(random_state=r).fit(Xtr, ytr)
        nn.append({"held_out_pool": r, "train_runs": int(len(ytr)), "train_failures": int(ytr.sum()),
                   "mlp": rates(yte, mlp.predict(Xte).astype(bool)), "hgb": rates(yte, hgb.predict(Xte).astype(bool))})
    out["large_design_classifiers"] = {
        "runs": nn,
        "mean": {m: {k: float(np.mean([x[m][k] for x in nn])) for k in ("recall", "precision")} for m in ("mlp", "hgb")}}

    # cost
    rt = np.asarray([r["runtime_seconds"] for _, _, r in allr])
    sent = []
    for p in (ROOT / "numerical_gate" / "sentinel_campaign_v1").glob("*/result.json"):
        d = json.loads(p.read_text())
        if "runtime_seconds" in d:
            sent.append(d["runtime_seconds"])
    xc, xk, _ = encode_scenarios([s for _, s, _ in pools[0]], cfgs)
    yy = np.asarray([x[2]["ogs_final"]["patch100_minimum_margin_mpa"] for x in pools[0]])
    idx = np.arange(72)
    timing = {}
    for name in ("per_factor_50", "lvgp_200"):
        t0 = time.time()
        if name == "per_factor_50":
            gp = MixedGaussianProcess.fit_factor_budgeted(xc[idx], xk[idx], yy[idx], evaluation_budget=50)
        else:
            lv = tuple(int(np.max(xk[:, f])) + 1 for f in range(xk.shape[1]))
            gp = LatentVariableGaussianProcess.fit_budgeted(xc[idx], xk[idx], yy[idx], category_levels=lv, evaluation_budget=200)
        t1 = time.time()
        mu, sd = gp.predict(xc, xk, return_std=True)
        u_score(mu, sd)
        timing[name] = {"fit_s": t1 - t0, "predict_and_score_360_s": time.time() - t1}
    out["cost"] = {"ogs_screening_runtime_s": {"median": float(np.median(rt)), "p90": float(np.percentile(rt, 90)),
                                               "total_hours": float(rt.sum() / 3600)},
                   "ogs_production_sentinel_runtime_s": {"median": float(np.median(sent)) if sent else None, "n": len(sent)},
                   "gp_n72": timing}
    dump_json(OUT, out)
    print(json.dumps({k: out[k] for k in ("n_runs", "n_reactivations_patch100", "conservative", "screens", "metric")}, indent=1))
    print(json.dumps(out["large_design_classifiers"]["mean"], indent=1))
    print(json.dumps(out["cost"], indent=1))
    for g in grid:
        print(g)


if __name__ == "__main__":
    main()
