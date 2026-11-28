"""Budget-to-target analysis of the locked budget-curve campaign.

For each instance and method, the recall curve over budgets 110..300 is
linearly interpolated, and the smallest number of reference evaluations
reaching a target recall is recorded (censored at 300 when never reached).
Pooled mean curves and paired savings (comparator budget minus Mor-AL-Fault
budget) are reported descriptively.
"""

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

METHODS = ("minimal_active_u", "balanced_qmc", "random_continuation", "factor_sur", "lvgp_active_u")


def budget_to_target(budgets: np.ndarray, recall: np.ndarray, target: float) -> tuple[float, bool]:
    if recall[0] >= target:
        return float(budgets[0]), True
    for i in range(1, len(budgets)):
        if recall[i] >= target:
            b0, b1, r0, r1 = budgets[i - 1], budgets[i], recall[i - 1], recall[i]
            return float(b0 + (target - r0) * (b1 - b0) / (r1 - r0)), True
    return float(budgets[-1]), False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--registry", type=Path, default=ROOT / "experiments" / "budget_curve_tuning50.yaml")
    parser.add_argument("--lock", type=Path, default=ROOT / "experiments" / "budget_curve_tuning50.lock.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "budget_curve_tuning50_analysis.json")
    args = parser.parse_args()
    verify_lock(args.registry.resolve(), args.lock.resolve())
    if args.output.exists():
        raise FileExistsError(args.output)
    registry = load_yaml_compatible(args.registry)
    budgets = np.asarray(sorted(int(b) for b in registry["budgets"]), dtype=float)
    rows = []
    sources = {}
    for path in args.inputs:
        sources[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.extend(json.loads(path.read_text(encoding="utf-8"))["raw_runs"])
    instances = sorted({(r["benchmark"], r["repeat"]) for r in rows})
    expected = len(registry["benchmarks"]) * int(registry["instances_per_benchmark"])
    if len(instances) != expected:
        raise RuntimeError(f"expected {expected} instances, found {len(instances)}")
    curves = {m: np.zeros((len(instances), len(budgets))) for m in METHODS}
    lookup = {(r["benchmark"], r["repeat"], int(r["budget"])): r for r in rows}
    for i, inst in enumerate(instances):
        for j, b in enumerate(budgets):
            run = lookup[(inst[0], inst[1], int(b))]
            for m in METHODS:
                curves[m][i, j] = run["methods"][m]["recall"]
    result = {"budgets": budgets.tolist(), "n_instances": len(instances),
              "pooled_mean_recall": {m: curves[m].mean(axis=0).tolist() for m in METHODS},
              "targets": {}}
    seed = 20264000
    for target in registry["interpretation"]["target_recalls"]:
        block = {}
        need = {}
        for m in METHODS:
            vals = [budget_to_target(budgets, curves[m][i], float(target)) for i in range(len(instances))]
            need[m] = np.asarray([v[0] for v in vals])
            block[m] = {"mean_budget": float(need[m].mean()),
                        "median_budget": float(np.median(need[m])),
                        "fraction_reached_by_300": float(np.mean([v[1] for v in vals]))}
        for m in METHODS[1:]:
            saving = need[m] - need["minimal_active_u"]
            block[f"saving_vs_{m}"] = {"mean": float(saving.mean()),
                                        "interval": paired_bootstrap_interval(saving, resamples=20000, seed=seed),
                                        "note": "lower bound when the comparator is censored at 300"}
            seed += 1
        result["targets"][str(target)] = block
    dump_json(args.output, {"status": "descriptive_budget_to_target_analysis", "sources_sha256": sources, "result": result})
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
