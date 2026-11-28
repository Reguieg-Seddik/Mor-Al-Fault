"""Analyse the literature-benchmark (L1-L3) and standard-function campaigns.

Post-hoc analysis code with the statistical helpers of the M0 robustness
campaign (paired percentile bootstrap, one-sided Monte-Carlo sign-flip test,
Holm adjustment).  Primary contrast per benchmark: minimal Active-U minus
balanced QMC in recall at the registered budget, Holm-adjusted over the
benchmarks of each registry; success also requires a mean gain >= 0.05.
Output is never overwritten.
"""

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


def contrast(runs, a, b, metric, seed, perms, boots):
    d = np.asarray([float(r["methods"][a][metric]) - float(r["methods"][b][metric]) for r in runs])
    return {"n": int(len(d)), "mean_difference": float(d.mean()), "paired_std": float(d.std(ddof=1)),
            "positive": int((d > 0).sum()), "zero": int((d == 0).sum()), "negative": int((d < 0).sum()),
            "bootstrap_95_interval": paired_bootstrap_interval(d, resamples=boots, seed=seed),
            "one_sided_sign_flip_pvalue": sign_flip_pvalue(d, permutations=perms, seed=seed + 1)}


def analyse(registry_path: Path, lock_path: Path, inputs: list[Path], kind: str) -> dict:
    verify_lock(registry_path.resolve(), lock_path.resolve())
    reg = load_yaml_compatible(registry_path)
    raw = []
    for path in inputs:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["registry"] != reg:
            raise RuntimeError(f"Registry mismatch in {path}")
        raw.extend(payload["raw_runs"])
    prim = reg["primary_analysis"]
    perms, boots = int(prim["permutations"]), int(prim["bootstrap_resamples"])
    out, primary_p = {}, {}
    seed = int(prim["bootstrap_seed"])
    for spec in reg["benchmarks"]:
        name = spec["name"]
        budgets = [int(b) for b in (spec.get("budgets") or reg["budgets"])]
        methods = [m for m in reg["methods"] if m in spec.get("methods", reg["methods"])]
        rows = [r for r in raw if r["benchmark"] == name]
        expected = int(reg["instances_per_benchmark"]) * len(budgets)
        keys = {(r["repeat"], r["budget"]) for r in rows}
        if len(rows) != expected or len(keys) != expected:
            raise RuntimeError(f"{name}: expected {expected} rows, got {len(rows)}")
        block = {"budgets": {}}
        prevalence = [r["methods"]["balanced_qmc"]["failure_prevalence"] for r in rows]
        block["held_out_prevalence"] = mean_std(prevalence)
        for b in budgets:
            runs = sorted([r for r in rows if int(r["budget"]) == b], key=lambda r: r["repeat"])
            bb = {"mean": {m: {k: mean_std([float(r["methods"][m][k]) for r in runs])
                               for k in ("recall", "precision", "f1")} for m in methods},
                  "contrasts": {}}
            for other in methods:
                if other == "minimal_active_u":
                    continue
                for metric in ("recall", "f1"):
                    bb["contrasts"][f"minimal_active_u_minus_{other}_{metric}"] = contrast(
                        runs, "minimal_active_u", other, metric, seed, perms, boots)
                    seed += 2
            block["budgets"][str(b)] = bb
        pb = max(budgets) if kind == "standard" else int(prim["budget"])
        key = "minimal_active_u_minus_balanced_qmc_recall"
        primary_p[name] = block["budgets"][str(pb)]["contrasts"][key]["one_sided_sign_flip_pvalue"]
        block["primary"] = {"budget": pb, **block["budgets"][str(pb)]["contrasts"][key]}
        out[name] = block
    adj = holm_adjust(primary_p)
    for name in out:
        p = out[name]["primary"]
        p["holm_adjusted_pvalue"] = adj[name]
        p["success"] = bool(adj[name] < float(prim["alpha"]) and p["mean_difference"] >= float(prim["minimum_practical_mean_difference"]))
    return {"registry": reg, "benchmarks": out, "raw_runs": raw}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=ROOT / "numerical_gate" / "external_benchmark_campaigns_v1_analysis.json")
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    e = ROOT / "experiments"
    o = ROOT / "outputs"
    lit = analyse(e / "literature_benchmark_campaign_v1.yaml", e / "literature_benchmark_campaign_v1.lock.json",
                  sorted(o.glob("literature_campaign_v1_L[123]_*.json")), "literature")
    std = analyse(e / "standard_benchmark_campaign_v1.yaml", e / "standard_benchmark_campaign_v1.lock.json",
                  [o / f"standard_campaign_v1_{b}.json" for b in ("four_branch", "borehole_mixed")], "standard")
    dump_json(a.output, {"status": "external_benchmark_campaigns_v1_analysis", "literature": lit, "standard": std})
    for label, res in (("literature", lit), ("standard", std)):
        for name, blk in res["benchmarks"].items():
            pr = blk["primary"]
            print(f"[{label}] {name} prevalence {blk['held_out_prevalence']['mean']:.3f} | primary B{pr['budget']} "
                  f"{pr['mean_difference']:+.3f} {pr['bootstrap_95_interval']} p={pr['one_sided_sign_flip_pvalue']:.2g} "
                  f"holm={pr['holm_adjusted_pvalue']:.2g} success={pr['success']}")
            for b, bb in blk["budgets"].items():
                print("   B", b, {m: round(v["recall"]["mean"], 3) for m, v in bb["mean"].items()})
                for k, c in bb["contrasts"].items():
                    if k.endswith("recall"):
                        print(f"      {k:50s} {c['mean_difference']:+.3f} [{c['bootstrap_95_interval'][0]:+.3f},{c['bootstrap_95_interval'][1]:+.3f}] p={c['one_sided_sign_flip_pvalue']:.2g}")


if __name__ == "__main__":
    main()
