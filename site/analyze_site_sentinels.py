"""Stage 2 at the site: fidelity gate, diagnosis of the generic M0-R, site recalibration.

Exit code 3 if the fidelity gate fails (the queue then stops before any test or pool run).
"""
from __future__ import annotations
import csv, json, sys
from dataclasses import replace
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "site"), str(ROOT / "experiments")]
from registry_lock import verify_lock
from paper1.gmb import Configuration
from paper1.reduced_model import Scenario
from site_gmb import NAMES
from site_m0r import generic_m0r
from run_site_batch import upper_q, REG, LOCK

OUT = ROOT / "site" / "outputs"


def scenario(row, q):
    c = Configuration(row["fault_hydraulic_architecture"], row["well_fault_relation"], row["structural_continuity"], "normal")
    x = {n: float(row[n]) for n in NAMES}
    x["injection_intensity_mpa"] = q
    return Scenario(configuration=c, **x)


def main():
    verify_lock(REG, LOCK)
    out = OUT / "site_m0r_calibration.json"
    if out.exists():
        raise FileExistsError(out)
    rows = list(csv.DictReader((ROOT / "site" / "manifests" / "sentinel_manifest.csv").open()))
    runs = []
    for row in rows:
        for lvl in ("nominal", "upper"):
            q = upper_q(row) if lvl == "upper" else float(row["injection_intensity_mpa"])
            rec = {"case_id": row["case_id"], "level": lvl, "q": q, "configuration_id": row["configuration_id"]}
            for fid in ("production", "screening"):
                r = json.loads((ROOT / "site" / f"sentinels_{fid}" / f"{row['case_id']}_{lvl}" / "result.json").read_text())
                f = r["ogs_final"]
                rec[f"{fid}_margin"] = None if f is None else f["patch100_minimum_margin_mpa"]
                rec[f"{fid}_dp"] = None if f is None else f["maximum_fault_pressure_increase_mpa"]
            rec["scenario"] = scenario(row, q)
            runs.append(rec)
    ok = all(r["production_margin"] is not None and r["screening_margin"] is not None for r in runs)
    diffs = [abs(r["production_margin"] - r["screening_margin"]) for r in runs] if ok else []
    same = ok and all((r["production_margin"] <= 0) == (r["screening_margin"] <= 0) for r in runs)
    gate = bool(ok and max(diffs) <= 0.5 and same)
    gen = generic_m0r()
    for r in runs:
        r["generic_m0r_margin"] = gen.evaluate(r["scenario"]).margin_mpa
        r["generic_m0r_dp"] = gen.evaluate(r["scenario"]).maximum_pressure_increase_mpa
    data = [(r["scenario"], r) for r in runs]
    tf = minimize_scalar(lambda t: sum((replace(gen, time_factor=t).evaluate(s).maximum_pressure_increase_mpa - r["production_dp"]) ** 2
                                       for s, r in data), bounds=(0.05, 3.0), method="bounded").x
    m1 = replace(gen, time_factor=tf)
    g = minimize_scalar(lambda v: sum((replace(m1, stress_path_coefficient=v).evaluate(s).margin_mpa - r["production_margin"]) ** 2
                                      for s, r in data), bounds=(0.0, 1.0), method="bounded").x
    site = replace(m1, stress_path_coefficient=g)
    for r in runs:
        r["site_m0r_margin"] = site.evaluate(r["scenario"]).margin_mpa
    ogs = np.array([r["production_margin"] for r in runs])
    def summ(key, mask=None):
        e = np.array([r[key] for r in runs]) - ogs
        if mask is not None:
            e = e[mask]
        return {"mean_error_mpa": float(e.mean()), "rmse_mpa": float(np.sqrt((e ** 2).mean())), "max_error_mpa": float(e.max())}
    bnd = np.array(["bounding" in r["configuration_id"] for r in runs])
    rep = {"status": "frozen_site_m0r_calibration", "fidelity_gate_passed": gate,
           "max_abs_screening_minus_production_mpa": max(diffs) if diffs else None, "same_states": same,
           "time_factor": float(tf), "stress_path_coefficient": float(g),
           "generic": {"all": summ("generic_m0r_margin"), "bounding": summ("generic_m0r_margin", bnd), "self_juxtaposed": summ("generic_m0r_margin", ~bnd)},
           "site": {"all": summ("site_m0r_margin"), "bounding": summ("site_m0r_margin", bnd), "self_juxtaposed": summ("site_m0r_margin", ~bnd)},
           "runs": [{k: v for k, v in r.items() if k != "scenario"} for r in runs]}
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps({k: rep[k] for k in ("fidelity_gate_passed", "max_abs_screening_minus_production_mpa", "time_factor", "stress_path_coefficient", "generic", "site")}, indent=1))
    if not gate:
        sys.exit(3)


if __name__ == "__main__":
    main()
