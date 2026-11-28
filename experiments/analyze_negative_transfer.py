"""Negative-transfer diagnostic on the open-reservoir OpenGeoSys runs (post hoc).

For each pool r (12) the training design is the balanced QMC prefix of 72 runs
(6 per configuration).  For every configuration c and every surrogate
(per-factor GP, LVGP; zero mean or M0-R mean), three fits are compared on the
40 test runs of c:
  shared     all 72 runs (the setting used by the method);
  local      only the 6 runs of c (no transfer);
  transfer   the 66 runs of the other configurations (pure transfer).
Negative transfer for c: the shared fit has more missed reactivations (false
negatives) or a larger margin RMSE on c than the local fit.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from paper1.config_io import dump_json, load_yaml_compatible
from paper1.latent_gp import LatentVariableGaussianProcess
from paper1.mixed_gp import MixedGaussianProcess
from paper1.recalibrated_model import RecalibratedFaultModel
from paper1.scenario_generator import encode_scenarios
from build_ogs_oracle_manifests import configurations
from run_ogs_oracle_al import load_set

OUT = ROOT / "numerical_gate" / "negative_transfer_diagnostic_open.json"


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    reg = load_yaml_compatible(ROOT / "experiments" / "ogs_physics_ablation_v1.yaml")
    cal = load_yaml_compatible(ROOT / "numerical_gate" / "recalibrated_m0r_calibration.json")
    m0r = RecalibratedFaultModel(stress_path_coefficient=cal["stress_path_coefficient"], time_factor=cal["time_factor"])
    cfgs = configurations(reg)
    base = ROOT / "numerical_gate" / "ogs_oracle_v1"
    ts, ty, _ = load_set(base / "test_manifest.csv", base / "runs", "ogs", m0r)
    tc, tk, _ = encode_scenarios(ts, cfgs)
    tprior = np.asarray([m0r.evaluate(s).margin_mpa for s in ts])
    tcfg = np.asarray([s.configuration.identifier for s in ts])
    per = int(reg["pool_per_configuration"])
    rows = []
    for r in range(12):
        ps, py, pids = load_set(base / f"pool_{r:02d}_manifest.csv", base / "runs", "ogs", m0r)
        xc, xk, _ = encode_scenarios(ps, cfgs)
        prior = np.asarray([m0r.evaluate(s).margin_mpa for s in ps])
        index = {cid: i for i, cid in enumerate(pids)}
        order = [index[f"P{r:02d}-{c * per + w:04d}"] for w in range(per) for c in range(len(cfgs))
                 if f"P{r:02d}-{c * per + w:04d}" in index][:72]
        order = np.asarray(order)
        pcfg = np.asarray([ps[i].configuration.identifier for i in order])
        levels = tuple(int(np.max(xk[:, f])) + 1 for f in range(xk.shape[1]))
        for c in cfgs:
            cid = c.identifier
            te = tcfg == cid
            yt = ty[te]
            sets = {"shared": order, "local": order[pcfg == cid], "transfer": order[pcfg != cid]}
            rec = {"replicate": r, "configuration": cid, "test_n": int(te.sum()), "test_failures": int(np.sum(yt <= 0)),
                   "train_failures_in_c": int(np.sum(py[sets["local"]] <= 0))}
            for kern in ("factor", "lvgp"):
                for mean in ("zero", "m0r"):
                    for sname, idx in sets.items():
                        target = py[idx] - (prior[idx] if mean == "m0r" else 0.0)
                        if kern == "factor":
                            gp = MixedGaussianProcess.fit_factor_budgeted(xc[idx], xk[idx], target, evaluation_budget=50)
                        else:
                            gp = LatentVariableGaussianProcess.fit_budgeted(xc[idx], xk[idx], target, category_levels=levels,
                                                                            evaluation_budget=200)
                        pred = gp.predict(tc[te], tk[te]) + (tprior[te] if mean == "m0r" else 0.0)
                        t, pf = yt <= 0, pred <= 0
                        rec[f"{kern}_{mean}_{sname}"] = {"fn": int(np.sum(t & ~pf)), "tp": int(np.sum(t & pf)),
                                                         "fp": int(np.sum(~t & pf)),
                                                         "rmse": float(np.sqrt(np.mean((pred - yt) ** 2)))}
            rows.append(rec)
        print("replicate", r, flush=True)
    summary = {}
    for kern in ("factor", "lvgp"):
        for mean in ("zero", "m0r"):
            k = f"{kern}_{mean}"
            fn = {s: int(sum(x[f"{k}_{s}"]["fn"] for x in rows)) for s in ("shared", "local", "transfer")}
            fp = {s: int(sum(x[f"{k}_{s}"]["fp"] for x in rows)) for s in ("shared", "local", "transfer")}
            rm = {s: float(np.mean([x[f"{k}_{s}"]["rmse"] for x in rows])) for s in ("shared", "local", "transfer")}
            nt_fn = [x[f"{k}_shared"]["fn"] - x[f"{k}_local"]["fn"] for x in rows if x["test_failures"] > 0]
            nt_rmse = [x[f"{k}_shared"]["rmse"] - x[f"{k}_local"]["rmse"] for x in rows]
            by_cfg = {}
            for c in cfgs:
                sel = [x for x in rows if x["configuration"] == c.identifier]
                by_cfg[c.identifier] = {s: int(sum(x[f"{k}_{s}"]["fn"] for x in sel)) for s in ("shared", "local", "transfer")}
                by_cfg[c.identifier]["failures"] = int(sum(x["test_failures"] for x in sel))
            summary[k] = {"total_failures": int(sum(x["test_failures"] for x in rows)), "fn": fn, "fp": fp, "mean_rmse": rm,
                          "cells_with_failures": len(nt_fn),
                          "cells_negative_transfer_fn": int(sum(v > 0 for v in nt_fn)),
                          "cells_positive_transfer_fn": int(sum(v < 0 for v in nt_fn)),
                          "cells_negative_transfer_rmse": int(sum(v > 0 for v in nt_rmse)), "cells": len(nt_rmse),
                          "by_configuration_fn": by_cfg}
    dump_json(OUT, {"status": "negative_transfer_diagnostic_open", "rows": rows, "summary": summary})
    for k, v in summary.items():
        print(k, "failures", v["total_failures"], "FN", v["fn"], "FP", v["fp"], "RMSE", {s: round(x, 2) for s, x in v["mean_rmse"].items()},
              "NT(fn) cells", v["cells_negative_transfer_fn"], "/", v["cells_with_failures"], "PT(fn)", v["cells_positive_transfer_fn"],
              "NT(rmse)", v["cells_negative_transfer_rmse"], "/", v["cells"])


if __name__ == "__main__":
    main()
