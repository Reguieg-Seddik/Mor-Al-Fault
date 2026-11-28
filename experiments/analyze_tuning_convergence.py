"""Paired analysis of the tuning-allowance convergence diagnostic.

Reads the five tuning_convergence_t{12,25,50,100,200} shards, which share
instances, pools and seeds, and reports per-allowance pooled recall for each
method and paired Active-U-minus-comparator recall contrasts. Descriptive only.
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

from paper1.config_io import dump_json
from registry_lock import verify_lock
from run_confirmatory_study import paired_bootstrap_interval

ALLOWANCES = (12, 25, 50, 100, 200)
METHODS = ("minimal_active_u", "balanced_qmc", "random_continuation", "factor_sur", "lvgp_active_u")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "tuning_convergence_analysis.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    sources: dict[str, str] = {}
    rows: dict[int, dict[tuple, dict]] = {}
    for t in ALLOWANCES:
        registry = ROOT / "experiments" / f"tuning_convergence_t{t}.yaml"
        verify_lock(registry, ROOT / "experiments" / f"tuning_convergence_t{t}.lock.json")
        shard = ROOT / "outputs" / f"tuning_convergence_t{t}_all.json"
        sources[shard.name] = hashlib.sha256(shard.read_bytes()).hexdigest()
        payload = json.loads(shard.read_text(encoding="utf-8"))
        rows[t] = {(r["benchmark"], r["repeat"], r["budget"]): r for r in payload["raw_runs"]}
    keys = sorted(rows[ALLOWANCES[0]])
    for t in ALLOWANCES:
        if sorted(rows[t]) != keys:
            raise RuntimeError(f"Allowance {t} is not paired with the others")
    result: dict[str, object] = {"allowances": list(ALLOWANCES), "n_instances": len({k[:2] for k in keys})}
    seed = 20263500
    for budget in (150, 300):
        bkeys = [k for k in keys if k[2] == budget]
        block: dict[str, object] = {}
        for t in ALLOWANCES:
            recall = {m: float(np.mean([rows[t][k]["methods"][m]["recall"] for k in bkeys])) for m in METHODS}
            contrasts = {}
            for m in METHODS[1:]:
                d = np.asarray([rows[t][k]["methods"]["minimal_active_u"]["recall"] - rows[t][k]["methods"][m]["recall"] for k in bkeys])
                contrasts[m] = {"mean": float(d.mean()), "interval": paired_bootstrap_interval(d, resamples=20000, seed=seed)}
                seed += 1
            block[str(t)] = {"pooled_recall": recall, "active_u_minus": contrasts}
        for m in ("minimal_active_u", "lvgp_active_u"):
            d = np.asarray([rows[200][k]["methods"][m]["recall"] - rows[50][k]["methods"][m]["recall"] for k in bkeys])
            block[f"{m}_recall_t200_minus_t50"] = {"mean": float(d.mean()), "interval": paired_bootstrap_interval(d, resamples=20000, seed=seed)}
            seed += 1
        result[f"B{budget}"] = block
    dump_json(args.output, {"status": "descriptive_tuning_convergence_analysis", "sources_sha256": sources, "result": result})
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
