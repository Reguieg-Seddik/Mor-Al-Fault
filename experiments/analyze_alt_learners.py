"""Analysis of the alternative-learner campaign (alt_learners_campaign_v1 and v1b).

For each campaign, each arm is compared with its GP counterpart of the registered
campaigns replicate by replicate (paired): the per-factor GP with Active-U, with
zero mean (mor_al_fault) or with the M0-R mean (m0r_active_u).  physics_margin is
compared with m0r_active_u and m0r_qmc.  Endpoints: open campaign, recall on the
extended set at B = 72; compartment campaign, recall on the closed-compartment
test runs at B = 108.  Exact sign-flip test, paired bootstrap 95% interval, Holm
adjustment over all contrasts of a campaign.  Secondary scopes are reported without
adjustment.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from analyze_ogs_compartment_campaign import boot, exact_signflip, holm

OUT = ROOT / "outputs" / "alt_learners_campaign_v1"
REF = {"open": ROOT / "outputs" / "ogs_physics_ablation_v1_results.json",
       "compartment": ROOT / "outputs" / "ogs_compartment_campaign_v1_results.json"}
PRIMARY = {"open": ("72", "extended", "all"), "compartment": ("108", "test", "closed")}
SECONDARY = {"open": [("72", "test", "all"), ("48", "extended", "all")],
             "compartment": [("72", "test", "closed"), ("108", "test", "all"), ("108", "test", "open")]}
GP_ARMS = ("mor_al_fault", "m0r_active_u", "m0r_qmc", "m0r_random", "balanced_qmc", "random_continuation",
           "lvgp_active_u", "m0r_lvgp_active_u")


def gp_value(campaign, raw, rep, budget, eset, scope, arm, metric):
    r = next(x for x in raw if x["replicate"] == rep and str(x["budget"]) == budget)
    if campaign == "open":
        return r["methods_extended" if eset == "extended" else "methods_test"][arm][metric]
    return r["methods"][arm][scope][metric]


def alt_value(campaign, arm, rep, budget, eset, scope, metric):
    d = json.loads((OUT / campaign / arm / f"rep{rep:02d}.json").read_text())
    e = d["budgets"][budget][eset]
    return e[scope][metric] if metric != "rmse_margin_mpa" else e.get("rmse_margin_mpa", np.nan)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=ROOT / "numerical_gate" / "alt_learners_campaign_v1_analysis.json")
    a = p.parse_args()
    regs = [json.loads((ROOT / "experiments" / f).read_text()) for f in
            ("alt_learners_campaign_v1.yaml", "alt_learners_campaign_v1b.yaml", "alt_learners_campaign_v1c.yaml",
             "alt_learners_campaign_v1d.yaml", "alt_learners_campaign_v1e.yaml") if (ROOT / "experiments" / f).exists()]
    arms = {k: v for r in regs for k, v in r["arms"].items()}
    # two families for the Holm adjustment: learners (and the physics-only selection) and acquisition criteria
    family = {k: ("acquisition" if "acquisition" in v else "learners") for k, v in arms.items()}
    out = {}
    for campaign in ("open", "compartment"):
        raw = json.loads(REF[campaign].read_text())["raw_runs"]
        reps = sorted({x["replicate"] for x in raw})
        present = [k for k in arms if all((OUT / campaign / k / f"rep{r:02d}.json").exists() for r in reps)]
        res = {"arms_complete": present, "means": {}, "contrasts": {}}
        for (b, eset, scope) in [PRIMARY[campaign]] + SECONDARY[campaign]:
            key = f"B{b}_{eset}_{scope}"
            means = {}
            for arm in GP_ARMS:
                means[arm] = {m: float(np.mean([gp_value(campaign, raw, r, b, eset, scope, arm, m) for r in reps]))
                              for m in ("recall", "precision", "f1")}
            for arm in present:
                means[arm] = {m: float(np.mean([alt_value(campaign, arm, r, b, eset, scope, m) for r in reps]))
                              for m in ("recall", "precision", "f1")}
            res["means"][key] = means
            cons = {}
            pairs = [(arm, arms[arm]["gp_counterpart"]) for arm in present if arm != "physics_margin"]
            if "physics_margin" in present:
                pairs += [("physics_margin", "m0r_active_u"), ("physics_margin", "m0r_qmc")]
            for x, y in pairs:
                d = [alt_value(campaign, x, r, b, eset, scope, "recall") - gp_value(campaign, raw, r, b, eset, scope, y, "recall")
                     for r in reps]
                cons[f"{x} minus {y}"] = {"mean": float(np.mean(d)), "ci95": boot(d), "p_two_sided": exact_signflip(d),
                                          "positive": int(sum(v > 0 for v in d)), "negative": int(sum(v < 0 for v in d)),
                                          "per_replicate": [float(v) for v in d]}
            if (b, eset, scope) == PRIMARY[campaign] and cons:
                for fam in ("learners", "acquisition"):
                    ks = [k for k in cons if family.get(k.split(" minus ")[0], "learners") == fam]
                    for k, ph in zip(ks, holm([cons[k]["p_two_sided"] for k in ks])):
                        cons[k]["p_holm"] = ph
                        cons[k]["holm_family"] = fam
            res["contrasts"][key] = cons
        out[campaign] = res
    a.output.write_text(json.dumps(out, indent=1))
    for campaign, res in out.items():
        b, eset, scope = PRIMARY[campaign]
        key = f"B{b}_{eset}_{scope}"
        print(f"=== {campaign}: recall {key}")
        for arm, v in sorted(res["means"][key].items(), key=lambda kv: -kv[1]["recall"]):
            print(f"  {arm:22s} R={v['recall']:.3f} P={v['precision']:.3f} F1={v['f1']:.3f}")
        for k, v in res["contrasts"][key].items():
            print(f"  {k:40s} {v['mean']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}] p={v['p_two_sided']:.4f} "
                  f"holm={v.get('p_holm', float('nan')):.4f} +{v['positive']}/-{v['negative']}")


if __name__ == "__main__":
    main()
