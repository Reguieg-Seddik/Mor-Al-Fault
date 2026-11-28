"""Pool-based active learning with OpenGeoSys as the oracle (v1).

Each candidate in a replicate pool and each independent test point has been
simulated with OGS at the locked screening fidelity.  Because OGS is
deterministic, selecting from a fully simulated pool is equivalent to
simulating each selected point on demand; the labels hidden from a method are
exactly those it has not selected.

Arms (paired within replicate, common 24-point balanced QMC start):
  balanced_qmc         round-robin QMC continuation, final per-factor GP
  random_continuation  random continuation, final per-factor GP
  mor_al_fault         per-factor GP Active-U (Mor-AL-Fault)
  lvgp_active_u        LVGP Active-U (200 likelihood evaluations)
  mor_al_fault_m0r     Mor-AL-Fault on the residual OGS - M0-R (physics mean)
Reference screens without OGS runs: M0 and M0-R margins on the test set.
"""

from __future__ import annotations

import argparse
import csv
import json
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
from paper1.reduced_model import ReducedFaultModel, Scenario
from paper1.scenario_generator import CONTINUOUS_NAMES, encode_scenarios
from build_ogs_oracle_manifests import configurations
from registry_lock import verify_lock
from run_factorial_ablation import random_completion
from run_pilot import active_u_factor_gp_order, active_u_lvgp_order, round_robin_indices


def load_set(manifest: Path, results_root: Path, labels: str, m0r: RecalibratedFaultModel):
    scen, y, ids = [], [], []
    for row in csv.DictReader(manifest.open(encoding="utf-8")):
        cfg = Configuration(row["fault_hydraulic_architecture"], row["well_fault_relation"],
                            row["structural_continuity"], row["stress_regime"])
        s = Scenario(configuration=cfg, **{k: float(row[k]) for k in CONTINUOUS_NAMES})
        if labels == "ogs":
            path = results_root / row["case_id"] / "result.json"
            r = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
            if not r or not r.get("ogs_final"):
                continue  # failed runs are counted and reported, never imputed
            value = float(r["ogs_final"]["patch100_minimum_margin_mpa"])
        else:  # development labels only
            value = m0r.evaluate(s).margin_mpa
        scen.append(s); y.append(value); ids.append(row["case_id"])
    return scen, np.asarray(y), ids


def residual_order(xc, xk, y, prior, initial, budget, batch, evaluations):
    selected = list(initial[:budget])
    available = np.ones(len(y), dtype=bool)
    available[selected] = False
    resid = y - prior
    while len(selected) < budget:
        gp = MixedGaussianProcess.fit_factor_budgeted(xc[selected], xk[selected], resid[selected],
                                                      evaluation_budget=evaluations)
        cand = np.flatnonzero(available)
        mean, std = gp.predict(xc[cand], xk[cand], return_std=True)
        score = u_score(prior[cand] + mean, std)
        take = min(batch, budget - len(selected), len(cand))
        chosen = cand[np.lexsort((cand, score))[:take]].tolist()
        selected.extend(chosen)
        available[chosen] = False
    return selected


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--registry", type=Path, default=ROOT / "experiments" / "ogs_oracle_campaign_v1.yaml")
    p.add_argument("--lock", type=Path, default=ROOT / "experiments" / "ogs_oracle_campaign_v1.lock.json")
    p.add_argument("--root", type=Path, default=ROOT / "numerical_gate" / "ogs_oracle_v1")
    p.add_argument("--labels", choices=("ogs", "m0r_development"), default="ogs")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    verify_lock(a.registry.resolve(), a.lock.resolve())
    if a.output.exists():
        raise FileExistsError(a.output)
    reg = load_yaml_compatible(a.registry)
    cal = json.loads((ROOT / "numerical_gate" / "recalibrated_m0r_calibration.json").read_text())
    m0r = RecalibratedFaultModel(stress_path_coefficient=cal["stress_path_coefficient"],
                                 time_factor=cal["time_factor"])
    m0 = ReducedFaultModel()
    cfgs = configurations(reg)
    test_s, test_y, test_ids = load_set(a.root / "test_manifest.csv", a.root / "runs", a.labels, m0r)
    tc, tk, _ = encode_scenarios(test_s, cfgs)
    m0_test = np.asarray([m0.evaluate(s).margin_mpa for s in test_s])
    m0r_test = np.asarray([m0r.evaluate(s).margin_mpa for s in test_s])
    reference = {"M0": classification_metrics(test_y, m0_test), "M0-R": classification_metrics(test_y, m0r_test)}
    budgets = [int(b) for b in reg["budgets"]]
    top, batch, init = max(budgets), int(reg["batch_size"]), int(reg["initial_design_size"])
    ref_eval, deep_eval = int(reg["reference_evaluation_budget"]), int(reg["lvgp_evaluation_budget"])
    per = int(reg["pool_per_configuration"])
    raw, missing = [], {"test": int(reg["test_per_configuration"]) * len(cfgs) - len(test_y)}
    for r in range(int(reg["replicates"])):
        pool_s, pool_y, pool_ids = load_set(a.root / f"pool_{r:02d}_manifest.csv", a.root / "runs", a.labels, m0r)
        missing[f"pool_{r:02d}"] = per * len(cfgs) - len(pool_y)
        xc, xk, _ = encode_scenarios(pool_s, cfgs)
        index = {cid: i for i, cid in enumerate(pool_ids)}
        rr = [f"P{r:02d}-{c * per + w:04d}" for w in range(per) for c in range(len(cfgs))]
        qmc = [index[c] for c in rr if c in index]
        initial = qmc[:init]
        prior = np.asarray([m0r.evaluate(s).margin_mpa for s in pool_s])
        orders = {
            "balanced_qmc": qmc[:top],
            "random_continuation": random_completion(initial, len(pool_y), top, int(reg["random_seed_base"]) + r),
            "mor_al_fault": active_u_factor_gp_order(xc, xk, pool_y, initial, top, batch, likelihood_evaluation_budget=ref_eval),
            "lvgp_active_u": active_u_lvgp_order(xc, xk, pool_y, initial, top, batch, likelihood_evaluation_budget=deep_eval),
            "mor_al_fault_m0r": residual_order(xc, xk, pool_y, prior, initial, top, batch, ref_eval),
        }
        levels = tuple(int(np.max(xk[:, f])) + 1 for f in range(xk.shape[1]))
        for budget in budgets:
            methods = {}
            for name, order in orders.items():
                idx = order[:budget]
                if name == "lvgp_active_u":
                    gp = LatentVariableGaussianProcess.fit_budgeted(xc[idx], xk[idx], pool_y[idx], category_levels=levels,
                                                                    evaluation_budget=deep_eval)
                    pred = gp.predict(tc, tk)
                elif name == "mor_al_fault_m0r":
                    gp = MixedGaussianProcess.fit_factor_budgeted(xc[idx], xk[idx], pool_y[idx] - prior[idx],
                                                                  evaluation_budget=ref_eval)
                    pred = m0r_test + gp.predict(tc, tk)
                else:
                    gp = MixedGaussianProcess.fit_factor_budgeted(xc[idx], xk[idx], pool_y[idx], evaluation_budget=ref_eval)
                    pred = gp.predict(tc, tk)
                m = classification_metrics(test_y, pred)
                m["selected_failures"] = int(np.sum(pool_y[idx] <= 0.0))
                m["rmse_margin_mpa"] = float(np.sqrt(np.mean((pred - test_y) ** 2)))
                methods[name] = m
            raw.append({"replicate": r, "budget": budget, "pool_size": len(pool_y),
                        "pool_prevalence": float(np.mean(pool_y <= 0.0)), "methods": methods,
                        "selected_case_ids": {n: [pool_ids[i] for i in o[:budget]] for n, o in orders.items()}})
        print(f"replicate {r} done", flush=True)
    dump_json(a.output, {"status": f"ogs_oracle_al_{a.labels}", "registry": reg, "labels": a.labels,
                         "test_size": len(test_y), "test_prevalence": float(np.mean(test_y <= 0.0)),
                         "missing_runs": missing, "reference_screens_without_ogs": reference, "raw_runs": raw})


if __name__ == "__main__":
    main()
