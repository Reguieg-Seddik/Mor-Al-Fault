"""Paired contrasts for the ARD and deep-tuning campaign (descriptive)."""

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
from run_confirmatory_study import paired_bootstrap_interval

CONTRASTS = (
    ("ard200_active_u", "qmc_ard200"),
    ("ard200_active_u", "random_ard200"),
    ("ard200_active_u", "lvgp200_active_u"),
    ("ard200_active_u", "iso200_active_u"),
    ("iso200_active_u", "iso50_active_u"),
    ("lvgp200_active_u", "iso200_active_u"),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--registry", type=Path, default=ROOT / "experiments" / "ard_deep_tuning_campaign.yaml")
    parser.add_argument("--lock", type=Path, default=ROOT / "experiments" / "ard_deep_tuning_campaign.lock.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "ard_deep_tuning_results.json")
    args = parser.parse_args()
    verify_lock(args.registry.resolve(), args.lock.resolve())
    if args.output.exists():
        raise FileExistsError(args.output)
    registry = load_yaml_compatible(args.registry)
    raw, sources = [], {}
    for path in args.inputs:
        sources[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["registry"] != registry:
            raise RuntimeError(f"registry mismatch in {path}")
        raw.extend(payload["raw_runs"])
    expected = 2 * int(registry["instances_per_benchmark"]) * len(registry["budgets"])
    if len(raw) != expected:
        raise RuntimeError(f"expected {expected} rows, found {len(raw)}")
    seed = int(registry["analysis"]["bootstrap_seed"])
    summary, contrasts = {}, {}
    for budget in registry["budgets"]:
        rows = [r for r in raw if int(r["budget"]) == int(budget)]
        summary[str(budget)] = {
            arm: {metric: float(np.mean([r["methods"][arm][metric] for r in rows]))
                  for metric in ("recall", "precision", "f1")}
            for arm in registry["arms"]
        }
        for a, b in CONTRASTS:
            d = np.asarray([r["methods"][a]["recall"] - r["methods"][b]["recall"] for r in rows])
            contrasts[f"B{budget}_{a}_minus_{b}_recall"] = {
                "n": len(d), "mean_difference": float(d.mean()),
                "paired_bootstrap_95_interval": paired_bootstrap_interval(
                    d, resamples=int(registry["analysis"]["bootstrap_resamples"]), seed=seed)}
            seed += 1
        ls = np.asarray([r["methods"]["ard200_active_u"]["final_lengthscales"] for r in rows])
        summary[str(budget)]["ard200_median_lengthscales"] = np.median(ls, axis=0).tolist()
    dump_json(args.output, {"status": "complete_ard_deep_tuning_campaign", "registry": registry,
                            "sources_sha256": sources, "summary": summary, "contrasts": contrasts,
                            "raw_runs": raw})
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
