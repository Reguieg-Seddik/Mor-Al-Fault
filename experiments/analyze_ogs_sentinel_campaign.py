"""Summarise the six-case OGS sentinel campaign against the reduced M0 model."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from paper1.config_io import dump_json, load_yaml_compatible
from registry_lock import verify_lock


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, default=ROOT / "experiments" / "ogs_sentinel_campaign_v1.yaml")
    parser.add_argument("--lock", type=Path, default=ROOT / "experiments" / "ogs_sentinel_campaign_v1.lock.json")
    parser.add_argument("--root", type=Path, default=ROOT / "numerical_gate" / "sentinel_campaign_v1")
    parser.add_argument("--reference", type=Path, default=ROOT / "numerical_gate" / "ogs_s1_025_long_horizon_production_report.json")
    parser.add_argument("--output", type=Path, default=ROOT / "numerical_gate" / "ogs_sentinel_campaign_v1_analysis.json")
    args = parser.parse_args()
    verify_lock(args.registry.resolve(), args.lock.resolve())
    if args.output.exists():
        raise FileExistsError(args.output)
    registry = load_yaml_compatible(args.registry)
    runs, sources = [], {}
    for case in registry["cases"]:
        for level in registry["levels"]:
            path = args.root / f"{case}_{level}" / "result.json"
            sources[f"{case}_{level}"] = hashlib.sha256(path.read_bytes()).hexdigest()
            r = json.loads(path.read_text(encoding="utf-8"))
            runs.append({
                "case_id": case, "level": level, "configuration_id": r["configuration_id"],
                "injection_intensity_mpa": r["injection_intensity_mpa"],
                "solver_completed": r["solver"]["completed"],
                "accepted_steps": r["solver"]["accepted_steps"],
                "rejected_steps": r["solver"]["rejected_steps"],
                "runtime_seconds": r["runtime_seconds"],
                "ogs_margin_mpa": r["ogs_final"]["minimum_coulomb_margin_mpa"],
                "ogs_pressure_increase_mpa": r["ogs_final"]["maximum_fault_pressure_increase_mpa"],
                "ogs_reactivated": r["ogs_reactivated"],
                "m0_margin_mpa": r["reduced_m0"]["margin_mpa"],
                "m0_pressure_increase_mpa": r["reduced_m0"]["maximum_pressure_increase_mpa"],
                "m0_initial_margin_mpa": r["reduced_m0"]["initial_margin_mpa"],
                "m0_failed": r["reduced_m0"]["failed"],
                "ogs_series": r["ogs_series"],
            })
    ogs = np.asarray([r["ogs_margin_mpa"] for r in runs])
    m0 = np.asarray([r["m0_margin_mpa"] for r in runs])
    agree = [r["ogs_reactivated"] == r["m0_failed"] for r in runs]
    tp = sum(r["ogs_reactivated"] and r["m0_failed"] for r in runs)
    fn = sum(r["ogs_reactivated"] and not r["m0_failed"] for r in runs)
    fp = sum((not r["ogs_reactivated"]) and r["m0_failed"] for r in runs)
    summary = {
        "n_runs": len(runs),
        "all_solvers_completed": all(r["solver_completed"] for r in runs),
        "ogs_reactivated_count": int(sum(r["ogs_reactivated"] for r in runs)),
        "m0_failed_count": int(sum(r["m0_failed"] for r in runs)),
        "sign_agreement_fraction": float(np.mean(agree)),
        "confusion_ogs_as_truth": {"both_reactivated": int(tp), "ogs_only": int(fn), "m0_only": int(fp),
                                   "both_stable": int(len(runs) - tp - fn - fp)},
        "spearman_margin": spearman(ogs, m0),
        "mean_ogs_minus_m0_margin_mpa": float(np.mean(ogs - m0)),
        "range_ogs_minus_m0_margin_mpa": [float(np.min(ogs - m0)), float(np.max(ogs - m0))],
    }
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    ref = {round(m["time_years"], 6): m for m in reference["production_metrics"]}
    s1025 = next(r for r in runs if r["case_id"] == "S1-025" and r["level"] == "nominal")
    checks = []
    for point in s1025["ogs_series"]:
        key = round(point["time_years"], 6)
        if key in ref:
            checks.append({
                "time_years": point["time_years"],
                "campaign_margin_mpa": point["minimum_coulomb_margin_mpa"],
                "production_margin_mpa": ref[key]["minimum_coulomb_margin_pa"] / 1e6,
                "campaign_pressure_mpa": point["maximum_fault_pressure_increase_mpa"],
                "production_pressure_mpa": ref[key]["maximum_fault_pressure_increase_pa"] / 1e6,
            })
    summary["time_grid_reference_check_s1_025"] = checks
    dump_json(args.output, {"status": "descriptive_ogs_sentinel_comparison", "registry": registry,
                            "sources_sha256": sources, "summary": summary, "runs": runs})
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
