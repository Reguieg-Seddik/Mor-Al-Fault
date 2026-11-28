"""Closed-compartment sentinels: M0 / frozen M0-R diagnosis and screening-fidelity gate.

Implements stage_1_sentinels of ogs_compartment_campaign_v1.yaml.  Exit code 3
if the fidelity gate fails (the run queue stops before any test or pool run).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from paper1.config_io import dump_json, load_yaml_compatible
from paper1.gmb import Configuration
from paper1.recalibrated_model import RecalibratedFaultModel
from paper1.reduced_model import ReducedFaultModel, Scenario
from paper1.scenario_generator import CONTINUOUS_NAMES


def main() -> None:
    reg = load_yaml_compatible(ROOT / "experiments" / "ogs_compartment_campaign_v1.yaml")
    base = ROOT / "numerical_gate" / "ogs_compartment_v1"
    cal = load_yaml_compatible(ROOT / "numerical_gate" / "recalibrated_m0r_calibration.json")
    m0r = RecalibratedFaultModel(stress_path_coefficient=cal["stress_path_coefficient"], time_factor=cal["time_factor"])
    m0 = ReducedFaultModel()
    rows = list(csv.DictReader((base / "sentinel_manifest.csv").open(encoding="utf-8")))
    out, gate_ok, max_diff = [], True, 0.0
    for row in rows:
        cfg = Configuration(row["fault_hydraulic_architecture"], row["well_fault_relation"],
                            row["structural_continuity"], row["stress_regime"])
        for level in ("nominal", "upper"):
            q = float(reg["upper_injection_mpa"]) if level == "upper" else float(row["injection_intensity_mpa"])
            vals = {k: float(row[k]) for k in CONTINUOUS_NAMES}
            vals["injection_intensity_mpa"] = q
            s = Scenario(configuration=cfg, **vals)
            rec = {"case": row["case_id"], "configuration": row["configuration_id"], "level": level, "q_mpa": q,
                   "M0_margin": m0.evaluate(s).margin_mpa, "M0R_margin": m0r.evaluate(s).margin_mpa,
                   "M0R_dp": m0r.evaluate(s).maximum_pressure_increase_mpa}
            for fid in ("production", "screening"):
                r = json.loads((base / f"sentinels_{fid}" / f"{row['case_id']}_{level}" / "result.json").read_text())
                f = r["ogs_final"]
                rec[f"ogs_{fid}"] = None if f is None else {k: f[k] for k in (
                    "maximum_fault_pressure_increase_mpa", "element_minimum_margin_mpa", "patch50_minimum_margin_mpa",
                    "patch100_minimum_margin_mpa", "patch200_minimum_margin_mpa")}
                rec[f"runtime_{fid}_s"] = r["runtime_seconds"]
            pr, sc = rec["ogs_production"], rec["ogs_screening"]
            if pr is None or sc is None:
                gate_ok = False
            else:
                d = abs(pr["patch100_minimum_margin_mpa"] - sc["patch100_minimum_margin_mpa"])
                max_diff = max(max_diff, d)
                same = (pr["patch100_minimum_margin_mpa"] <= 0) == (sc["patch100_minimum_margin_mpa"] <= 0)
                gate_ok &= d <= 0.5 and same
                rec["M0R_error_vs_production"] = rec["M0R_margin"] - pr["patch100_minimum_margin_mpa"]
                rec["M0R_dp_error_vs_production"] = rec["M0R_dp"] - pr["maximum_fault_pressure_increase_mpa"]
            out.append(rec)
    payload = {"status": "ogs_compartment_sentinels_v1", "fidelity_gate_passed": bool(gate_ok),
               "max_abs_patch100_difference_mpa": max_diff, "runs": out}
    dump_json(base.parent / "ogs_compartment_v1_sentinels.json", payload)
    for rec in out:
        pr = rec["ogs_production"] or {}
        print(rec["case"], rec["level"], f"q={rec['q_mpa']:.1f}", f"M0={rec['M0_margin']:.2f}", f"M0R={rec['M0R_margin']:.2f}",
              f"OGS={pr.get('patch100_minimum_margin_mpa', float('nan')):.2f}",
              f"dp M0R={rec['M0R_dp']:.2f} OGS={pr.get('maximum_fault_pressure_increase_mpa', float('nan')):.2f}")
    print("gate", gate_ok, "max diff", round(max_diff, 3))
    sys.exit(0 if gate_ok else 3)


if __name__ == "__main__":
    main()
