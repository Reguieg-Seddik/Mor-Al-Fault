"""Deterministic secondary reporting analysis for the frozen N3 campaign."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from paper1.config_io import dump_json
from run_confirmatory_study import paired_bootstrap_interval, sign_flip_pvalue


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "outputs" / "gmb_necessity_campaign_v1_results.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "gmb_necessity_reporting_v1_analysis.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite analysis: {args.output}")
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    contrasts = {}
    seed = 20261960
    for benchmark in ("pooled", "M1", "M2"):
        for budget in payload["registry"]["budgets"]:
            rows = [
                row for row in payload["raw_runs"]
                if row["budget"] == budget and (benchmark == "pooled" or row["benchmark"] == benchmark)
            ]
            for comparator in ("continuity_omitted", "decorative_factor"):
                differences = np.asarray([
                    float(row["arms"]["complete_gmb"]["recall"])
                    - float(row["arms"][comparator]["recall"])
                    for row in rows
                ])
                key = f"{benchmark}_B{budget}_complete_minus_{comparator}_recall"
                contrasts[key] = {
                    "n": len(differences),
                    "mean_difference": float(np.mean(differences)),
                    "paired_std": float(np.std(differences, ddof=1)),
                    "bootstrap_95_interval": paired_bootstrap_interval(differences, resamples=50000, seed=seed),
                    "one_sided_positive_sign_flip_pvalue": sign_flip_pvalue(differences, permutations=200000, seed=seed + 1),
                }
                seed += 2
    timing = {}
    for arm in payload["registry"]["arms"]:
        values = np.asarray([
            float(row["arms"][arm]["active_order_seconds_to_max_budget"])
            for row in payload["raw_runs"] if row["budget"] == max(payload["registry"]["budgets"])
        ])
        timing[arm] = {
            "mean_seconds": float(np.mean(values)),
            "std_seconds": float(np.std(values, ddof=1)),
        }
    dump_json(args.output, {
        "status": "posthoc_reporting_from_frozen_N3_rows",
        "source": str(args.input),
        "contrasts": contrasts,
        "active_order_timing_to_B300": timing,
    })


if __name__ == "__main__":
    main()
