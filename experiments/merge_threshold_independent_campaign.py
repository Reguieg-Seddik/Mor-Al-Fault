"""Merge and analyse threshold-independent campaign shards."""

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

from analyze_factorial_ablation import holm_adjust
from paper1.config_io import dump_json, load_yaml_compatible
from registry_lock import verify_lock
from run_confirmatory_study import paired_bootstrap_interval, sign_flip_pvalue
from run_factorial_ablation import mean_std


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--registry", type=Path, default=ROOT / "experiments" / "threshold_independent_campaign_v1.yaml")
    parser.add_argument("--lock", type=Path, default=ROOT / "experiments" / "threshold_independent_campaign_v1.lock.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "threshold_independent_campaign_v1_results.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    verify_lock(args.registry, args.lock)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite result: {args.output}")
    registry = load_yaml_compatible(args.registry)
    raw: list[dict[str, object]] = []
    archives: list[dict[str, object]] = []
    for path in args.inputs:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["registry"] != registry:
            raise RuntimeError(f"Registry mismatch in {path}")
        archive_path = path.parent / str(payload["score_archive"]["path"])
        archive_hash = hashlib.sha256(archive_path.read_bytes()).hexdigest()
        if archive_hash != payload["score_archive"]["sha256"]:
            raise RuntimeError(f"Score archive hash mismatch: {archive_path}")
        archives.append({**payload["score_archive"], "json_shard": path.name})
        raw.extend(payload["raw_runs"])
    keys = [(row["benchmark"], row["repeat"], row["budget"]) for row in raw]
    expected = 2 * int(registry["instances_per_benchmark"]) * len(registry["budgets"])
    if len(keys) != expected or len(set(keys)) != expected:
        raise RuntimeError(f"Expected {expected} unique rows, received {len(keys)}")
    raw.sort(key=lambda row: (str(row["benchmark"]), int(row["repeat"]), int(row["budget"])))

    metrics = tuple(raw[0]["methods"]["minimal_active_u"])
    summary: dict[str, object] = {}
    for scope in ("M1", "M2", "pooled"):
        summary[scope] = {}
        for budget in registry["budgets"]:
            subset = [row for row in raw if row["budget"] == budget and (scope == "pooled" or row["benchmark"] == scope)]
            summary[scope][str(budget)] = {
                method: {
                    metric: mean_std([float(row["methods"][method][metric]) for row in subset])
                    for metric in metrics
                }
                for method in registry["methods"]
            }

    contrasts: dict[str, object] = {}
    pvalues: dict[str, float] = {}
    seed = int(registry["analysis"]["bootstrap_seed"])
    comparators = [method for method in registry["methods"] if method != "minimal_active_u"]
    for budget in registry["budgets"]:
        subset = [row for row in raw if row["budget"] == budget]
        for comparator in comparators:
            for metric in ("average_precision", "recall_at_true_prevalence", "physical_threshold_recall"):
                differences = np.asarray([
                    float(row["methods"]["minimal_active_u"][metric])
                    - float(row["methods"][comparator][metric])
                    for row in subset
                ])
                key = f"B{budget}_minimal_active_u_minus_{comparator}_{metric}"
                pvalue = sign_flip_pvalue(
                    differences,
                    permutations=int(registry["analysis"]["sign_flip_permutations"]),
                    seed=int(registry["analysis"]["test_seed"]) + seed,
                )
                contrasts[key] = {
                    "n": len(differences),
                    "mean_difference": float(np.mean(differences)),
                    "paired_std": float(np.std(differences, ddof=1)),
                    "paired_bootstrap_95_interval": paired_bootstrap_interval(
                        differences,
                        resamples=int(registry["analysis"]["bootstrap_resamples"]),
                        seed=seed,
                    ),
                    "two_sided_sign_flip_pvalue": pvalue,
                }
                if metric == "average_precision":
                    pvalues[key] = pvalue
                seed += 1
    adjusted = holm_adjust(pvalues)
    for key, value in adjusted.items():
        contrasts[key]["holm_adjusted_pvalue_across_eight_average_precision_tests"] = value

    dump_json(
        args.output,
        {
            "status": "complete_threshold_independent_campaign",
            "registry": registry,
            "score_archives": archives,
            "summary": summary,
            "contrasts": contrasts,
            "raw_runs": raw,
        },
    )
    print(f"merged {len(raw)} rows into {args.output}")


if __name__ == "__main__":
    main()
