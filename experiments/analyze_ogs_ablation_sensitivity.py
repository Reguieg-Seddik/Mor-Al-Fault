"""Sensitivity analyses of the physics-prior ablation (post hoc, never overwrites).

Inputs: per-block confusion counts from reexecute_ogs_ablation_per_block.py.
Analyses (all secondary to the registered primary contrast):
  extended   registered evaluation (test + 11 other pools), recomputed;
  common     the 480-run test set shared by all replicates;
  disjoint   replicate r evaluated only on pool (r + 1) mod 12;
  crossed    two-way bootstrap resampling replicates and evaluation blocks
             (test and pools) jointly, the replicate's own pool excluded.
Also summarises the LOO criterion for using a reduced model as prior mean.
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

from paper1.config_io import dump_json
from run_confirmatory_study import paired_bootstrap_interval, sign_flip_pvalue

CONTRASTS = [("m0r_active_u", "m0r_qmc"), ("m0r_active_u", "m0r_random"), ("m0r_active_u", "m0r_lvgp_active_u"),
             ("m0r_active_u", "M0-R screen"), ("m0r_qmc", "M0-R screen"), ("m0r_active_u", "mor_al_fault"),
             ("mor_al_fault", "balanced_qmc"), ("mor_al_fault", "random_continuation"), ("mor_al_fault", "lvgp_active_u"),
             ("m0_active_u_exploratory", "mor_al_fault"), ("m0r_active_u", "m0_active_u_exploratory")]
BLOCKS = ["test"] + [f"pool_{i:02d}" for i in range(12)]


def recall(c, blocks):
    tp = sum(c[b][0] for b in blocks)
    fn = sum(c[b][1] for b in blocks)
    return tp / (tp + fn) if tp + fn else np.nan


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=ROOT / "numerical_gate" / "ogs_physics_ablation_v1_per_block.json")
    p.add_argument("--output", type=Path, default=ROOT / "numerical_gate" / "ogs_physics_ablation_v1_sensitivity.json")
    p.add_argument("--draws", type=int, default=20000)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    d = json.loads(a.input.read_text())
    rows = d["rows"]
    rng = np.random.default_rng(20261118)
    out = {"reproduction_max_abs_recall_deviation": d["reproduction_max_abs_recall_deviation"], "budgets": {}}
    for budget in (48, 72):
        R = sorted([x for x in rows if x["budget"] == budget], key=lambda x: x["replicate"])
        own = [x["own_pool"] for x in R]
        res = {}
        for x_arm, y_arm in CONTRASTS:
            key = f"{x_arm} minus {y_arm}"
            cx = [x["per_block_counts"][x_arm] for x in R]
            cy = [x["per_block_counts"][y_arm] for x in R]
            block = {}
            for scope in ("extended", "common", "disjoint"):
                diffs = []
                for i, x in enumerate(R):
                    if scope == "extended":
                        bl = x["blocks"]
                    elif scope == "common":
                        bl = ["test"]
                    else:
                        bl = [f"pool_{(i + 1) % 12:02d}"]
                    diffs.append(recall(cx[i], bl) - recall(cy[i], bl))
                diffs = np.asarray(diffs)
                block[scope] = {"mean": float(diffs.mean()), "per_replicate": diffs.tolist(),
                                "positive": int((diffs > 0).sum()), "zero": int((diffs == 0).sum()), "negative": int((diffs < 0).sum()),
                                "bootstrap_95": paired_bootstrap_interval(diffs, resamples=20000, seed=20261119),
                                "two_sided_sign_flip_p": min(1.0, 2 * min(sign_flip_pvalue(diffs, permutations=20000, seed=20261120),
                                                                          sign_flip_pvalue(-diffs, permutations=20000, seed=20261120)))}
            # crossed bootstrap: replicates x evaluation blocks
            draws = np.empty(a.draws)
            for k in range(a.draws):
                ri = rng.integers(0, 12, 12)
                bi = [BLOCKS[j] for j in rng.integers(0, len(BLOCKS), len(BLOCKS))]
                vals = []
                for i in ri:
                    bl = [b for b in bi if b != own[i]]
                    vals.append(recall(cx[i], bl) - recall(cy[i], bl))
                draws[k] = np.nanmean(vals)
            block["crossed"] = {"mean_point": block["extended"]["mean"],
                                "bootstrap_95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
                                "share_positive": float(np.mean(draws > 0))}
            res[key] = block
        out["budgets"][str(budget)] = res
    # LOO criterion
    crit = [x["loo_criterion"] for x in rows if x["budget"] == 72]
    out["loo_criterion"] = {
        "per_replicate": crit,
        "M0-R_preferred_over_zero_by_rmse": int(sum(c["M0-R"]["rmse"] < c["zero"]["rmse"] for c in crit)),
        "M0_preferred_over_zero_by_rmse": int(sum(c["M0"]["rmse"] < c["zero"]["rmse"] for c in crit)),
        "M0-R_preferred_over_zero_by_nlpd": int(sum(c["M0-R"]["nlpd"] < c["zero"]["nlpd"] for c in crit)),
        "M0_preferred_over_zero_by_nlpd": int(sum(c["M0"]["nlpd"] < c["zero"]["nlpd"] for c in crit)),
        "mean": {m: {k: float(np.mean([c[m][k] for c in crit])) for k in ("rmse", "sign_agreement", "nlpd")} for m in ("M0-R", "M0", "zero")},
    }
    dump_json(a.output, {"status": "ogs_physics_ablation_v1_sensitivity", "result": out})
    for b, res in out["budgets"].items():
        print("=== B", b)
        for k, v in res.items():
            print(f"{k:45s} ext {v['extended']['mean']:+.3f} {np.round(v['extended']['bootstrap_95'],3)} p={v['extended']['two_sided_sign_flip_p']:.3f} | "
                  f"crossed {np.round(v['crossed']['bootstrap_95'],3)} P>0={v['crossed']['share_positive']:.3f} | "
                  f"common {v['common']['mean']:+.3f} {np.round(v['common']['bootstrap_95'],3)} p={v['common']['two_sided_sign_flip_p']:.3f} | "
                  f"disj {v['disjoint']['mean']:+.3f} {np.round(v['disjoint']['bootstrap_95'],3)} p={v['disjoint']['two_sided_sign_flip_p']:.3f}")
    print(json.dumps({k: v for k, v in out["loo_criterion"].items() if k != "per_replicate"}, indent=1))


if __name__ == "__main__":
    main()
