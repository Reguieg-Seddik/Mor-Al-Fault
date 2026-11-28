"""Merge and analyse frozen N4 matched-surrogate shards."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from paper1.config_io import dump_json, load_yaml_compatible
from registry_lock import verify_lock
from run_confirmatory_study import paired_bootstrap_interval, sign_flip_pvalue
from run_factorial_ablation import mean_std


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--registry", type=Path, default=ROOT / "experiments" / "matched_surrogate_campaign_v1.yaml")
    parser.add_argument("--lock", type=Path, default=ROOT / "experiments" / "matched_surrogate_campaign_v1.lock.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "matched_surrogate_campaign_v1_results.json")
    args = parser.parse_args()
    verify_lock(args.registry, args.lock)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite frozen output: {args.output}")
    registry = load_yaml_compatible(args.registry)
    rows = []
    for path in args.inputs:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["registry"] != registry:
            raise RuntimeError(f"Registry mismatch in {path}")
        rows.extend(payload["raw_runs"])
    keys = [(row["benchmark"], row["repeat"], row["budget"]) for row in rows]
    expected = 2 * int(registry["instances_per_benchmark"]) * len(registry["budgets"])
    if len(keys) != expected or len(set(keys)) != expected:
        raise RuntimeError(f"Expected {expected} unique rows, got {len(keys)}")
    rows.sort(key=lambda row: (row["benchmark"], row["repeat"], row["budget"]))
    metric_names = list(rows[0]["methods"][registry["methods"][0]])
    summary = {}
    for benchmark in ("M1", "M2"):
        summary[benchmark] = {}
        for budget in registry["budgets"]:
            subset = [row for row in rows if row["benchmark"] == benchmark and row["budget"] == budget]
            summary[benchmark][str(budget)] = {
                method: {metric: mean_std([float(row["methods"][method][metric]) for row in subset]) for metric in metric_names}
                for method in registry["methods"]
            }
    contrasts = {}
    seed = int(registry["analysis"]["bootstrap_seed"])
    for budget in registry["budgets"]:
        subset = [row for row in rows if row["budget"] == budget]
        for comparator in registry["methods"][1:]:
            differences = np.asarray([
                float(row["methods"]["matern_factor_specific"]["recall"])
                - float(row["methods"][comparator]["recall"])
                for row in subset
            ])
            key = f"B{budget}_factor_specific_minus_{comparator}_recall"
            contrasts[key] = {
                "n": len(differences), "mean_difference": float(np.mean(differences)),
                "paired_std": float(np.std(differences, ddof=1)),
                "bootstrap_95_interval": paired_bootstrap_interval(differences, resamples=50000, seed=seed),
                "one_sided_positive_sign_flip_pvalue": sign_flip_pvalue(differences, permutations=200000, seed=seed + 1),
            }
            seed += 2
    dump_json(args.output, {
        "status": "complete_frozen_matched_surrogate_campaign", "registry": registry,
        "contrasts": contrasts, "summary": summary, "raw_runs": rows,
    })


if __name__ == "__main__":
    main()
