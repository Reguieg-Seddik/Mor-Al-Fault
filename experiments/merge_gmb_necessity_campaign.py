"""Merge and analyse frozen N3 GMB-necessity shards."""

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
    parser.add_argument("--registry", type=Path, default=ROOT / "experiments" / "gmb_necessity_campaign_v1.yaml")
    parser.add_argument("--lock", type=Path, default=ROOT / "experiments" / "gmb_necessity_campaign_v1.lock.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "gmb_necessity_campaign_v1_results.json")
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
        raise RuntimeError(f"Expected {expected} unique rows, received {len(keys)}")
    rows.sort(key=lambda row: (row["benchmark"], row["repeat"], row["budget"]))
    numeric_metrics = [
        key for key, value in rows[0]["arms"]["complete_gmb"].items()
        if isinstance(value, (int, float))
    ]
    summary = {}
    for benchmark in ("M1", "M2"):
        summary[benchmark] = {}
        for budget in registry["budgets"]:
            subset = [row for row in rows if row["benchmark"] == benchmark and row["budget"] == budget]
            summary[benchmark][str(budget)] = {
                arm: {metric: mean_std([float(row["arms"][arm][metric]) for row in subset]) for metric in numeric_metrics}
                for arm in registry["arms"]
            }
    analysis = registry["analysis"]
    primary_rows = [row for row in rows if row["budget"] == int(analysis["primary_budget"])]
    differences = np.asarray([
        float(row["arms"]["complete_gmb"]["recall"])
        - float(row["arms"]["continuity_omitted"]["recall"])
        for row in primary_rows
    ])
    single_keys = list(rows[0]["single_structure_ceiling"])
    single_summary = {
        key: mean_std([float(row["single_structure_ceiling"][key]) for row in primary_rows])
        for key in single_keys
    }
    dump_json(args.output, {
        "status": "complete_frozen_gmb_necessity_campaign",
        "registry": registry,
        "primary_result": {
            "n": len(differences),
            "mean_difference": float(np.mean(differences)),
            "paired_std": float(np.std(differences, ddof=1)),
            "bootstrap_95_interval": paired_bootstrap_interval(
                differences, resamples=int(analysis["bootstrap_resamples"]), seed=int(analysis["bootstrap_seed"]),
            ),
            "one_sided_sign_flip_pvalue": sign_flip_pvalue(
                differences, permutations=int(analysis["sign_flip_permutations"]), seed=int(analysis["test_seed"]),
            ),
        },
        "single_structure_ceiling": single_summary,
        "summary": summary,
        "raw_runs": rows,
    })


if __name__ == "__main__":
    main()
