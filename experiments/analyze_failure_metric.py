"""Failure-metric sensitivity (review corrV1, part D).

The 480 open-reservoir test runs of ogs_oracle_v1 were re-run (same manifest,
same screening fidelity, registered in ogs_compartment_campaign_v1) with the
runner that also stores the 200 m patch.  This script reports, for the element,
50 m, 100 m and 200 m patch metrics: the number of reactivations, the agreement
of the reactivation state with the registered 100 m metric, and the recall and
precision of the frozen M0-R screen.  It also checks that the rerun reproduces
the registered 100 m margins (reproducibility of the solver set-up).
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

from paper1.gmb import Configuration
from paper1.recalibrated_model import RecalibratedFaultModel
from paper1.reduced_model import Scenario
from paper1.scenario_generator import CONTINUOUS_NAMES

MANIFEST = ROOT / "numerical_gate" / "ogs_oracle_v1" / "test_manifest.csv"
V1 = ROOT / "numerical_gate" / "ogs_oracle_v1" / "runs"
RERUN = ROOT / "numerical_gate" / "ogs_compartment_v1" / "open_test_patch200"
METRICS = ("element_minimum_margin_mpa", "patch50_minimum_margin_mpa", "patch100_minimum_margin_mpa",
           "patch200_minimum_margin_mpa")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=ROOT / "numerical_gate" / "failure_metric_sensitivity.json")
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    cal = json.loads((ROOT / "numerical_gate" / "recalibrated_m0r_calibration.json").read_text())
    m0r = RecalibratedFaultModel(stress_path_coefficient=cal["stress_path_coefficient"], time_factor=cal["time_factor"])
    rows, g = [], {k: [] for k in METRICS}
    v1_100, mr, regime = [], [], []
    for row in csv.DictReader(MANIFEST.open(encoding="utf-8")):
        f_new, f_old = RERUN / row["case_id"] / "result.json", V1 / row["case_id"] / "result.json"
        if not (f_new.exists() and f_old.exists()):
            continue
        new, old = json.loads(f_new.read_text()), json.loads(f_old.read_text())
        if not (new.get("ogs_final") and old.get("ogs_final")):
            continue
        cfg = Configuration(row["fault_hydraulic_architecture"], row["well_fault_relation"],
                            row["structural_continuity"], row["stress_regime"])
        s = Scenario(configuration=cfg, **{k: float(row[k]) for k in CONTINUOUS_NAMES})
        for k in METRICS:
            g[k].append(new["ogs_final"][k])
        v1_100.append(old["ogs_final"]["patch100_minimum_margin_mpa"])
        mr.append(m0r.evaluate(s).margin_mpa)
        regime.append(row["stress_regime"])
        rows.append(row["case_id"])
    g = {k: np.asarray(v) for k, v in g.items()}
    v1_100, mr, regime = np.asarray(v1_100), np.asarray(mr), np.asarray(regime)
    ref = g["patch100_minimum_margin_mpa"] <= 0
    flag = mr <= 0
    out = {"n_runs": len(rows),
           "rerun_vs_registered_patch100": {
               "max_abs_difference_mpa": float(np.max(np.abs(g["patch100_minimum_margin_mpa"] - v1_100))),
               "state_agreement": float(np.mean((v1_100 <= 0) == ref))},
           "metrics": {}}
    for k in METRICS:
        t = g[k] <= 0
        out["metrics"][k.replace("_minimum_margin_mpa", "")] = {
            "reactivations": int(t.sum()),
            "reactivations_normal": int((t & (regime == "normal")).sum()),
            "state_agreement_with_patch100": float(np.mean(t == ref)),
            "m0r_recall": float(np.sum(flag & t) / max(t.sum(), 1)),
            "m0r_precision": float(np.sum(flag & t) / max(flag.sum(), 1)),
            "m0r_rmse_mpa": float(np.sqrt(np.mean((mr - g[k]) ** 2))),
            "median_minus_patch100_mpa": float(np.median(g[k] - g["patch100_minimum_margin_mpa"]))}
    a.output.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
