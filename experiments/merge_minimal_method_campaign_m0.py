"""M0 variant: benchmark list taken from the registry; otherwise identical to merge_minimal_method_campaign.py.
Merge and analyse all shards of the harmonized minimal-method campaign."""

from __future__ import annotations

import argparse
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--registry", type=Path, default=ROOT / "experiments" / "minimal_method_campaign_m0_tuning50.yaml")
    parser.add_argument("--lock", type=Path, default=ROOT / "experiments" / "minimal_method_campaign_m0_tuning50.lock.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "minimal_method_campaign_m0_tuning50_results.json")
    args = parser.parse_args()
    verify_lock(args.registry, args.lock)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite frozen output: {args.output}")
    registry = load_yaml_compatible(args.registry)
    raw: list[dict[str, object]] = []
    for path in args.inputs:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["registry"] != registry:
            raise RuntimeError(f"Registry mismatch in {path}")
        raw.extend(payload["raw_runs"])
    keys = [(run["benchmark"], run["repeat"], run["budget"]) for run in raw]
    expected = len(registry["benchmarks"]) * int(registry["instances_per_benchmark"]) * len(registry["budgets"])
    if len(keys) != expected or len(set(keys)) != expected:
        raise RuntimeError(f"Expected {expected} unique rows, received {len(keys)}")
    raw.sort(key=lambda run: (str(run["benchmark"]), int(run["repeat"]), int(run["budget"])))

    metric_names = tuple(raw[0]["methods"]["minimal_active_u"])
    summary: dict[str, object] = {}
    for benchmark in [str(b["name"]) for b in registry["benchmarks"]]:
        summary[benchmark] = {}
        for budget in registry["budgets"]:
            runs = [run for run in raw if run["benchmark"] == benchmark and run["budget"] == budget]
            summary[benchmark][str(budget)] = {
                method: {
                    metric: mean_std([float(run["methods"][method][metric]) for run in runs])
                    for metric in metric_names
                }
                for method in registry["methods"]
            }

    primary = registry["primary_analysis"]
    primary_runs = [run for run in raw if run["budget"] == int(primary["budget"])]
    primary_diff = np.asarray([
        float(run["methods"]["minimal_active_u"][primary["endpoint"]])
        - float(run["methods"]["balanced_qmc"][primary["endpoint"]])
        for run in primary_runs
    ])
    primary_result = {
        "n": len(primary_diff),
        "mean_difference": float(np.mean(primary_diff)),
        "paired_std": float(np.std(primary_diff, ddof=1)),
        "bootstrap_95_interval": paired_bootstrap_interval(primary_diff, resamples=int(primary["bootstrap_resamples"]), seed=int(primary["bootstrap_seed"])),
        "one_sided_sign_flip_pvalue": sign_flip_pvalue(primary_diff, permutations=int(primary["permutations"]), seed=int(primary["test_seed"])),
    }
    primary_result["success"] = bool(
        primary_result["one_sided_sign_flip_pvalue"] < float(primary["alpha"])
        and primary_result["mean_difference"] >= float(primary["minimum_practical_mean_difference"])
    )

    secondary = registry["secondary_analysis"]
    contrasts: dict[str, object] = {}
    pvalues: dict[str, float] = {}
    seed = 20261820
    for budget in secondary["budgets"]:
        runs = [run for run in raw if run["budget"] == budget]
        for comparator in secondary["contrasts"]:
            differences = np.asarray([
                float(run["methods"]["minimal_active_u"][secondary["endpoint"]])
                - float(run["methods"][comparator][secondary["endpoint"]])
                for run in runs
            ])
            key = f"B{budget}_minimal_active_u_minus_{comparator}_recall"
            pvalue = sign_flip_pvalue(differences, permutations=int(secondary["sign_flip_permutations"]), seed=seed + 1)
            contrasts[key] = {
                "n": len(differences),
                "mean_difference": float(np.mean(differences)),
                "paired_std": float(np.std(differences, ddof=1)),
                "bootstrap_95_interval": paired_bootstrap_interval(differences, resamples=int(secondary["bootstrap_resamples"]), seed=seed),
                "one_sided_sign_flip_pvalue": pvalue,
            }
            pvalues[key] = pvalue
            seed += 2
    adjusted = holm_adjust(pvalues)
    for key, value in adjusted.items():
        contrasts[key]["holm_adjusted_pvalue"] = value

    dump_json(args.output, {
        "status": "complete_frozen_m0_robustness_campaign",
        "registry": registry,
        "primary_result": primary_result,
        "secondary_contrasts": contrasts,
        "summary": summary,
        "raw_runs": raw,
    })
    print(f"merged {len(raw)} rows; primary delta={primary_result['mean_difference']:.3f}, p={primary_result['one_sided_sign_flip_pvalue']:.6g}, success={primary_result['success']}")


if __name__ == "__main__":
    main()
