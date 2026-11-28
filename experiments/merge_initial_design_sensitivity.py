"""Merge and analyse frozen N5 shards."""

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
    parser.add_argument("--registry", type=Path, default=ROOT / "experiments" / "initial_design_sensitivity_v1.yaml")
    parser.add_argument("--lock", type=Path, default=ROOT / "experiments" / "initial_design_sensitivity_v1.lock.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "initial_design_sensitivity_v1_results.json")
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
    keys = [(row["benchmark"], row["repeat"], row["d0"], row["budget"]) for row in rows]
    expected = 2 * int(registry["instances_per_benchmark"]) * len(registry["initial_design_sizes"]) * len(registry["budgets"])
    if len(keys) != expected or len(set(keys)) != expected:
        raise RuntimeError(f"Expected {expected} unique rows, got {len(keys)}")
    rows.sort(key=lambda row: (row["benchmark"], row["repeat"], row["d0"], row["budget"]))
    summary, contrasts = {}, {}
    seed = int(registry["analysis"]["bootstrap_seed"])
    for d0 in registry["initial_design_sizes"]:
        summary[str(d0)] = {}
        for budget in registry["budgets"]:
            subset = [row for row in rows if row["d0"] == d0 and row["budget"] == budget]
            summary[str(d0)][str(budget)] = {}
            for method in registry["methods"]:
                metrics = {}
                for metric in subset[0]["methods"][method]:
                    values = [row["methods"][method][metric] for row in subset]
                    numeric = [float(value) for value in values if value is not None]
                    metrics[metric] = mean_std(numeric) if numeric else None
                summary[str(d0)][str(budget)][method] = metrics
            for comparator in registry["methods"][1:]:
                differences = np.asarray([
                    float(row["methods"]["active_u"]["recall"]) - float(row["methods"][comparator]["recall"])
                    for row in subset
                ])
                key = f"D0_{d0}_B{budget}_active_u_minus_{comparator}_recall"
                contrasts[key] = {
                    "n": len(differences), "mean_difference": float(np.mean(differences)),
                    "bootstrap_95_interval": paired_bootstrap_interval(differences, resamples=50000, seed=seed),
                    "one_sided_positive_sign_flip_pvalue": sign_flip_pvalue(differences, permutations=200000, seed=seed + 1),
                }
                seed += 2
    dump_json(args.output, {
        "status": "complete_frozen_initial_design_sensitivity", "registry": registry,
        "contrasts": contrasts, "summary": summary, "raw_runs": rows,
    })


if __name__ == "__main__":
    main()
