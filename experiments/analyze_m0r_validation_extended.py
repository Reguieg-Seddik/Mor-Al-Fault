"""M0 and M0-R against all screening-fidelity OGS runs (v1 + ablation pools). Post-hoc; never overwrites."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]

import analyze_ogs_oracle_v1 as A
from paper1.config_io import dump_json
from paper1.recalibrated_model import RecalibratedFaultModel
from paper1.reduced_model import ReducedFaultModel

OUT = ROOT / "numerical_gate" / "ogs_physics_ablation_v1_m0r_validation.json"


def evaluate(manifests, m0, m0r):
    o, a, b, failed = [], [], [], []
    for man in manifests:
        for row in csv.DictReader(man.open()):
            p = A.CAMPAIGN / "runs" / row["case_id"] / "result.json"
            r = json.loads(p.read_text()) if p.exists() else None
            if not r or not r.get("ogs_final"):
                failed.append(row["case_id"])
                continue
            s = A.scenario(row)
            o.append(r["ogs_final"]["patch100_minimum_margin_mpa"])
            a.append(m0.evaluate(s).margin_mpa)
            b.append(m0r.evaluate(s).margin_mpa)
    o, a, b = map(np.asarray, (o, a, b))
    return {"n_runs": int(len(o)), "ogs_failures": int(np.sum(o <= 0)), "failed_runs": failed,
            "M0": A.screen_stats(o, a), "M0-R": A.screen_stats(o, b),
            "M0-R_abs_error_q95_mpa": float(np.quantile(np.abs(b - o), 0.95)),
            "M0-R_abs_error_max_mpa": float(np.max(np.abs(b - o)))}


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    cal = json.loads((A.GATE / "recalibrated_m0r_calibration.json").read_text())
    m0r = RecalibratedFaultModel(stress_path_coefficient=cal["stress_path_coefficient"], time_factor=cal["time_factor"])
    m0 = ReducedFaultModel()
    c = A.CAMPAIGN
    new = [c / f"pool_{r:02d}_manifest.csv" for r in range(6, 12)]
    allm = [c / "test_manifest.csv"] + [c / f"pool_{r:02d}_manifest.csv" for r in range(12)]
    res = {"new_pools_06_11": evaluate(new, m0, m0r), "all_4800": evaluate(allm, m0, m0r)}
    dump_json(OUT, {"status": "m0r_validation_extended", "result": res})
    print(json.dumps({k: {m: v[m] for m in ("n_runs", "ogs_failures", "failed_runs")} for k, v in res.items()}))


if __name__ == "__main__":
    main()
