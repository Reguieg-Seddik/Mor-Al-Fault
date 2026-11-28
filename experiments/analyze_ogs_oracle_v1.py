"""Analyses of the OGS-oracle campaign v1.

  fidelity    screening fidelity versus the 12 production-mesh sentinel runs
  validation  M0 and M0-R versus all independent screening-fidelity runs
  al          paired contrasts of the pool-based active-learning campaign
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from paper1.config_io import dump_json, load_yaml_compatible
from paper1.gmb import Configuration
from paper1.recalibrated_model import RecalibratedFaultModel
from paper1.reduced_model import ReducedFaultModel, Scenario
from paper1.scenario_generator import CONTINUOUS_NAMES
from registry_lock import verify_lock
from run_confirmatory_study import paired_bootstrap_interval

GATE = ROOT / "numerical_gate"
CAMPAIGN = GATE / "ogs_oracle_v1"


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def fidelity() -> dict:
    sentinel = json.loads((GATE / "ogs_sentinel_campaign_v1_patch_metric.json").read_text())["runs"]
    for r in sentinel:
        r["ogs_margin_mpa"] = r["patch100_minimum_margin_mpa"]
        r["ogs_pressure_increase_mpa"] = r["maximum_fault_pressure_increase_mpa"]
        r["runtime_seconds"] = next(x["runtime_seconds"] for x in json.loads((GATE / "ogs_sentinel_campaign_v1_analysis.json").read_text())["runs"] if x["case_id"] == r["case_id"] and x["level"] == r["level"])
    rows = []
    for r in sentinel:
        f = json.loads((CAMPAIGN / "fidelity" / f"{r['case_id']}_{r['level']}" / "result.json").read_text())
        rows.append({"case_id": r["case_id"], "level": r["level"],
                     "production_margin_mpa": r["ogs_margin_mpa"],
                     "screening_margin_mpa": f["ogs_final"]["patch100_minimum_margin_mpa"],
                     "screening_element_margin_mpa": f["ogs_final"]["minimum_coulomb_margin_mpa"],
                     "production_pressure_mpa": r["ogs_pressure_increase_mpa"],
                     "screening_pressure_mpa": f["ogs_final"]["maximum_fault_pressure_increase_mpa"],
                     "production_runtime_s": r["runtime_seconds"], "screening_runtime_s": f["runtime_seconds"]})
    dm = np.asarray([x["screening_margin_mpa"] - x["production_margin_mpa"] for x in rows])
    same = all((x["screening_margin_mpa"] <= 0) == (x["production_margin_mpa"] <= 0) for x in rows)
    return {"runs": rows, "max_abs_margin_difference_mpa": float(np.max(np.abs(dm))),
            "mean_margin_difference_mpa": float(np.mean(dm)),
            "max_abs_pressure_difference_mpa": float(max(abs(x["screening_pressure_mpa"] - x["production_pressure_mpa"]) for x in rows)),
            "identical_reactivation_state": same,
            "median_runtime_ratio": float(np.median([x["production_runtime_s"] / x["screening_runtime_s"] for x in rows])),
            "accepted": bool(np.max(np.abs(dm)) <= 0.5 and same)}


def scenario(row):
    cfg = Configuration(row["fault_hydraulic_architecture"], row["well_fault_relation"],
                        row["structural_continuity"], row["stress_regime"])
    return Scenario(configuration=cfg, **{k: float(row[k]) for k in CONTINUOUS_NAMES})


def screen_stats(ogs, pred):
    t, p = ogs <= 0, pred <= 0
    tp = int(np.sum(t & p)); fn = int(np.sum(t & ~p)); fp = int(np.sum(~t & p))
    return {"rmse_margin_mpa": float(np.sqrt(np.mean((pred - ogs) ** 2))),
            "mean_error_mpa": float(np.mean(pred - ogs)),
            "sign_agreement": float(np.mean(t == p)), "spearman": spearman(ogs, pred),
            "recall_of_ogs_reactivations": tp / (tp + fn) if tp + fn else float("nan"),
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "confusion": {"both": tp, "ogs_only": fn, "model_only": fp, "neither": int(np.sum(~t & ~p))}}


def validation(reg) -> dict:
    cal = json.loads((GATE / "recalibrated_m0r_calibration.json").read_text())
    m0r = RecalibratedFaultModel(stress_path_coefficient=cal["stress_path_coefficient"], time_factor=cal["time_factor"])
    m0 = ReducedFaultModel()
    recs, failed = [], []
    manifests = [CAMPAIGN / "test_manifest.csv"] + sorted(CAMPAIGN.glob("pool_*_manifest.csv"))
    for man in manifests:
        for row in csv.DictReader(man.open()):
            path = CAMPAIGN / "runs" / row["case_id"] / "result.json"
            res = json.loads(path.read_text()) if path.exists() else None
            if not res or not res.get("ogs_final"):
                failed.append(row["case_id"]); continue
            s = scenario(row)
            recs.append({"case_id": row["case_id"], "configuration_id": row["configuration_id"],
                         "regime": row["stress_regime"], "architecture": row["fault_hydraulic_architecture"],
                         "relation": row["well_fault_relation"],
                         "ogs": res["ogs_final"]["patch100_minimum_margin_mpa"],
                         "ogs_element": res["ogs_final"]["minimum_coulomb_margin_mpa"],
                         "ogs_dp": res["ogs_final"]["maximum_fault_pressure_increase_mpa"],
                         "m0": m0.evaluate(s).margin_mpa, "m0r": m0r.evaluate(s).margin_mpa,
                         "m0_dp": m0.evaluate(s).maximum_pressure_increase_mpa,
                         "m0r_dp": m0r.evaluate(s).maximum_pressure_increase_mpa,
                         "runtime_s": res["runtime_seconds"]})
    ogs = np.asarray([r["ogs"] for r in recs])
    out = {"n_runs": len(recs), "failed_runs": failed, "ogs_prevalence": float(np.mean(ogs <= 0)),
           "M0": screen_stats(ogs, np.asarray([r["m0"] for r in recs])),
           "M0-R": screen_stats(ogs, np.asarray([r["m0r"] for r in recs])),
           "by_cell": {}, "runtime_median_s": float(np.median([r["runtime_s"] for r in recs]))}
    for reg_, arch in itertools.product(("normal", "reverse"), ("sealing", "intermediate", "conductive")):
        sub = [r for r in recs if r["regime"] == reg_ and r["architecture"] == arch]
        o = np.asarray([r["ogs"] for r in sub])
        out["by_cell"][f"{arch}_{reg_}"] = {
            "n": len(sub), "ogs_prevalence": float(np.mean(o <= 0)),
            "M0": screen_stats(o, np.asarray([r["m0"] for r in sub])),
            "M0-R": screen_stats(o, np.asarray([r["m0r"] for r in sub])),
            "pressure_ratio_ogs_over_m0r": float(np.median([r["ogs_dp"] / max(r["m0r_dp"], 1e-9) for r in sub if r["m0r_dp"] > 0.5])),
            "pressure_ratio_ogs_over_m0": float(np.median([r["ogs_dp"] / max(r["m0_dp"], 1e-9) for r in sub if r["m0_dp"] > 0.5]))}
    out["records"] = recs
    return out


def sign_flip_p(d):
    d = np.asarray(d); n = len(d)
    obs = abs(d.mean()); count = 0
    for signs in itertools.product((1, -1), repeat=n):
        count += abs((d * np.asarray(signs)).mean()) >= obs - 1e-15
    return count / 2 ** n


def al(results: Path, reg) -> dict:
    d = json.loads(results.read_text())
    seed = int(reg["analysis"]["bootstrap_seed"])
    contrasts = [("mor_al_fault", "balanced_qmc"), ("mor_al_fault", "random_continuation"),
                 ("mor_al_fault", "lvgp_active_u"), ("mor_al_fault_m0r", "mor_al_fault"),
                 ("mor_al_fault_m0r", "balanced_qmc")]
    out = {"test_size": d["test_size"], "test_prevalence": d["test_prevalence"], "missing_runs": d["missing_runs"],
           "reference_screens_without_ogs": d["reference_screens_without_ogs"], "budgets": {}}
    for b in reg["budgets"]:
        rows = [r for r in d["raw_runs"] if r["budget"] == b]
        block = {"mean": {m: {k: float(np.mean([r["methods"][m][k] for r in rows]))
                              for k in ("recall", "precision", "f1", "rmse_margin_mpa", "selected_failures")}
                          for m in reg["arms"]},
                 "pool_prevalence": float(np.mean([r["pool_prevalence"] for r in rows])), "contrasts": {}}
        for a, c in contrasts:
            for metric in ("recall", "f1"):
                diff = np.asarray([r["methods"][a][metric] - r["methods"][c][metric] for r in rows])
                block["contrasts"][f"{a}_minus_{c}_{metric}"] = {
                    "mean": float(diff.mean()), "per_replicate": diff.tolist(),
                    "paired_bootstrap_95": paired_bootstrap_interval(diff, resamples=int(5e4), seed=seed),
                    "exact_sign_flip_p": sign_flip_p(diff)}
                seed += 1
        out["budgets"][str(b)] = block
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("fidelity", "validation", "al"))
    p.add_argument("--registry", type=Path, default=ROOT / "experiments" / "ogs_oracle_campaign_v1.yaml")
    p.add_argument("--lock", type=Path, default=ROOT / "experiments" / "ogs_oracle_campaign_v1.lock.json")
    p.add_argument("--al-results", type=Path, default=ROOT / "outputs" / "ogs_oracle_al_v1_results.json")
    a = p.parse_args()
    verify_lock(a.registry.resolve(), a.lock.resolve())
    reg = load_yaml_compatible(a.registry)
    out = GATE / f"ogs_oracle_v1_{a.part}_analysis.json"
    if out.exists():
        raise FileExistsError(out)
    result = {"fidelity": fidelity, "validation": lambda: validation(reg), "al": lambda: al(a.al_results, reg)}[a.part]()
    dump_json(out, {"status": f"ogs_oracle_v1_{a.part}", "result": result})
    printable = {k: v for k, v in result.items() if k not in ("records", "runs")}
    print(json.dumps(printable, indent=1)[:6000])


if __name__ == "__main__":
    main()
