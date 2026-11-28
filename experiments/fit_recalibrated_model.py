"""Fit the two M0-R coefficients on the twelve production-mesh sentinel runs.

time_factor is fitted to the OGS maximum fault pressure increase; the
stress-path coefficient is then fitted to the OGS minimum Coulomb margin
using the model's own pressure.  Writes a frozen calibration file.
"""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paper1.gmb import Configuration
from paper1.recalibrated_model import RecalibratedFaultModel
from paper1.reduced_model import Scenario

KEYS = ("fault_dip_deg", "friction_coefficient", "cohesion_mpa", "reservoir_log10_permeability_m2",
        "fault_log10_transmissivity_m2", "initial_pressure_mpa", "horizontal_vertical_stress_ratio",
        "well_fault_distance_m")


def scenario(row: dict, q: float) -> Scenario:
    cfg = Configuration(*(row[k] for k in ("fault_hydraulic_architecture", "well_fault_relation",
                                           "structural_continuity", "stress_regime")))
    return Scenario(configuration=cfg, injection_intensity_mpa=q, **{k: float(row[k]) for k in KEYS})


def main() -> None:
    out = ROOT / "numerical_gate" / "recalibrated_m0r_calibration.json"
    if out.exists():
        raise FileExistsError(out)
    rows = {r["case_id"]: r for r in csv.DictReader((ROOT / "numerical_gate" / "ogs_sentinel_manifest.csv").open())}
    runs = json.loads((ROOT / "numerical_gate" / "ogs_sentinel_campaign_v1_patch_metric.json").read_text())["runs"]
    for r in runs:  # primary OGS metric: 100 m patch-averaged margin
        r["ogs_margin_mpa"] = r["patch100_minimum_margin_mpa"]
        r["ogs_pressure_increase_mpa"] = r["maximum_fault_pressure_increase_mpa"]
    data = [(scenario(rows[r["case_id"]], r["injection_intensity_mpa"]), r) for r in runs]
    base = RecalibratedFaultModel()

    def p_loss(tf):
        m = replace(base, time_factor=tf)
        return sum((m.evaluate(s).maximum_pressure_increase_mpa - r["ogs_pressure_increase_mpa"]) ** 2 for s, r in data)

    tf = minimize_scalar(p_loss, bounds=(0.05, 3.0), method="bounded").x
    m1 = replace(base, time_factor=tf)

    def m_loss(g):
        m = replace(m1, stress_path_coefficient=g)
        return sum((m.evaluate(s).margin_mpa - r["ogs_margin_mpa"]) ** 2 for s, r in data)

    g = minimize_scalar(m_loss, bounds=(0.0, 1.0), method="bounded").x
    model = replace(m1, stress_path_coefficient=g)
    pred = [model.evaluate(s) for s, _ in data]
    ogs = np.asarray([r["ogs_margin_mpa"] for _, r in data])
    mr = np.asarray([p.margin_mpa for p in pred])
    m0 = np.asarray([r["m0_margin_mpa"] for _, r in data])
    rank = lambda v: np.argsort(np.argsort(v))
    report = {
        "status": "frozen_m0r_calibration",
        "calibration_data": "12 production-mesh OGS sentinel runs (ogs_sentinel_campaign_v1), 100 m patch-averaged margin",
        "time_factor": float(tf), "stress_path_coefficient": float(g),
        "poroelastic_reference_gamma": "alpha (1-2 nu)/(1-nu) = 0.72 for nu = 0.22, alpha = 1",
        "in_sample": {
            "m0r_rmse_margin_mpa": float(np.sqrt(np.mean((mr - ogs) ** 2))),
            "m0_rmse_margin_mpa": float(np.sqrt(np.mean((m0 - ogs) ** 2))),
            "m0r_sign_agreement": float(np.mean((mr <= 0) == (ogs <= 0))),
            "m0_sign_agreement": float(np.mean((m0 <= 0) == (ogs <= 0))),
            "m0r_spearman": float(np.corrcoef(rank(mr), rank(ogs))[0, 1]),
            "m0_spearman": float(np.corrcoef(rank(m0), rank(ogs))[0, 1]),
        },
        "runs": [{"case_id": r["case_id"], "level": r["level"], "ogs_margin": r["ogs_margin_mpa"],
                  "m0r_margin": p.margin_mpa, "m0_margin": r["m0_margin_mpa"],
                  "ogs_dp": r["ogs_pressure_increase_mpa"], "m0r_dp": p.maximum_pressure_increase_mpa,
                  "m0_dp": r["m0_pressure_increase_mpa"]} for (s, r), p in zip(data, pred)],
    }
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("time_factor", "stress_path_coefficient", "in_sample")}, indent=1))
    for x in report["runs"]:
        print(x["case_id"], x["level"][:3], *(round(x[k], 2) for k in ("ogs_margin", "m0r_margin", "m0_margin", "ogs_dp", "m0r_dp", "m0_dp")))


if __name__ == "__main__":
    main()
