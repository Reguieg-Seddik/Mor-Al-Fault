"""Analysis of the Smeaheia site campaign (smeaheia_site_campaign_v1), as registered.

Primary: m0r_active_u minus m0r_qmc, recall on the full test set at B = 128,
exact two-sided sign-flip test and paired bootstrap over the 8 replicates.
Secondary contrasts Holm-adjusted per budget and scope.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from analyze_ogs_compartment_campaign import boot, exact_signflip, holm

PRIMARY = ("m0r_active_u", "m0r_qmc")
SECONDARY = [("m0r_active_u", "site M0-R screen"), ("m0r_active_u", "generic M0-R screen"),
             ("m0r_active_u", "m0r_physics_only"), ("m0r_active_u", "m0r_generic_active_u"),
             ("m0r_active_u", "mor_al_fault"), ("m0r_active_u", "m0r_lvgp_active_u"),
             ("loo_active_u", "m0r_active_u"), ("m0r_active_u", "m0r_random"), ("mor_al_fault", "balanced_qmc")]


def value(row, arm, scope, metric="recall"):
    if arm.endswith(" screen"):
        return row["screens_without_ogs"][arm.replace(" screen", "")][scope][metric]
    return row["methods"][arm][scope][metric]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=ROOT / "site" / "outputs" / "smeaheia_site_campaign_v1_results.json")
    p.add_argument("--output", type=Path, default=ROOT / "site" / "outputs" / "smeaheia_site_campaign_v1_analysis.json")
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    d = json.loads(a.input.read_text())
    raw, truth, bnd = d["raw_runs"], np.asarray(d["test_truth"]), np.asarray(d["test_bounding"])
    budgets = sorted({r["budget"] for r in raw})
    arms = list(raw[0]["methods"])
    out = {"test_reactivations": {"all": int(np.sum(truth <= 0)), "bounding": int(np.sum(truth[bnd] <= 0)),
                                  "self_juxtaposed": int(np.sum(truth[~bnd] <= 0))},
           "test_size": int(len(truth)), "missing_runs": d["missing_runs"],
           "pool_failures": [r["pool_failures"] for r in raw if r["budget"] == budgets[0]],
           "loo_choices": {}, "budgets": {}}
    ids = d["test_case_ids"]
    out["test_reactivations_by_configuration"] = {}
    import csv
    cfg = {r["case_id"]: r["configuration_id"] for r in csv.DictReader((ROOT / "site" / "manifests" / "test_manifest.csv").open())}
    for i, t in zip(ids, truth):
        c = cfg[i]
        e = out["test_reactivations_by_configuration"].setdefault(c, [0, 0])
        e[0] += int(t <= 0); e[1] += 1
    for b in budgets:
        R = sorted([r for r in raw if r["budget"] == b], key=lambda r: r["replicate"])
        out["loo_choices"][str(b)] = [r["loo_choice"] for r in R]
        res = {"means": {}, "contrasts": {}, "conservative": {}}
        for scope in ("all", "bounding", "self_juxtaposed"):
            res["means"][scope] = {arm: {m: float(np.mean([value(r, arm, scope, m) for r in R])) for m in ("recall", "precision", "f1")}
                                   for arm in arms + ["site M0-R screen", "generic M0-R screen"]}
            cons = {}
            for x, y in [PRIMARY] + SECONDARY:
                diff = [value(r, x, scope) - value(r, y, scope) for r in R]
                cons[f"{x} minus {y}"] = {"mean": float(np.mean(diff)), "ci95": boot(diff, seed=20266101),
                                          "p_two_sided": exact_signflip(diff), "positive": int(sum(v > 0 for v in diff)),
                                          "negative": int(sum(v < 0 for v in diff)), "per_replicate": diff}
            keys = [f"{x} minus {y}" for x, y in SECONDARY]
            for k, ph in zip(keys, holm([cons[k]["p_two_sided"] for k in keys])):
                cons[k]["p_holm"] = ph
            res["contrasts"][scope] = cons
        for arm in arms:
            for t in (0.0, 0.5, 1.0):
                rec, frac = [], []
                for r in R:
                    f = np.asarray(r["test_predictions"][arm]["mean"]) <= t
                    rec.append(float(np.sum(f & (truth <= 0)) / max(np.sum(truth <= 0), 1)))
                    frac.append(float(np.mean(f)))
                res["conservative"].setdefault(arm, {})[f"{t:g}"] = {"recall": float(np.mean(rec)), "flagged_fraction": float(np.mean(frac))}
        res["selected_failures_mean"] = {arm: float(np.mean([r["methods"][arm]["selected_failures"] for r in R])) for arm in arms}
        res["selected_bounding_mean"] = {arm: float(np.mean([r["methods"][arm]["selected_bounding"] for r in R])) for arm in arms}
        res["rmse_mean"] = {arm: float(np.mean([r["methods"][arm]["rmse_margin_mpa"] for r in R])) for arm in arms}
        out["budgets"][str(b)] = res
    for name, key in (("site M0-R", "test_site_m0r"), ("generic M0-R", "test_generic_m0r")):
        v = np.asarray(d[key])
        out[f"{name} screen on test"] = {
            scope: {"rmse": float(np.sqrt(np.mean((v[m] - truth[m]) ** 2))), "bias": float(np.mean(v[m] - truth[m])),
                    "recall": float(np.sum((v <= 0) & (truth <= 0) & m) / max(np.sum((truth <= 0) & m), 1)),
                    "flagged": int(np.sum((v <= 0) & m)),
                    "recall_0.5": float(np.sum((v <= 0.5) & (truth <= 0) & m) / max(np.sum((truth <= 0) & m), 1)),
                    "flagged_0.5": int(np.sum((v <= 0.5) & m))}
            for scope, m in (("all", np.ones_like(bnd)), ("bounding", bnd), ("self_juxtaposed", ~bnd))}
    a.output.write_text(json.dumps(out, indent=1))
    top = str(max(budgets))
    pc = out["budgets"][top]["contrasts"]["all"]["m0r_active_u minus m0r_qmc"]
    print("test reactivations", out["test_reactivations"], "missing", out["missing_runs"], "pool failures", out["pool_failures"])
    print("PRIMARY all B=%s: %+.3f %s p=%.4f (+%d/-%d)" % (top, pc["mean"], np.round(pc["ci95"], 3), pc["p_two_sided"], pc["positive"], pc["negative"]))
    for b in budgets:
        for scope in ("all", "bounding"):
            print(f"== B={b} {scope}")
            for arm, v in out["budgets"][str(b)]["means"][scope].items():
                print(f"   {arm:22s} R={v['recall']:.3f} P={v['precision']:.3f} F1={v['f1']:.3f}")
            for k, v in out["budgets"][str(b)]["contrasts"][scope].items():
                print(f"   {k:45s} {v['mean']:+.3f} {np.round(v['ci95'], 3)} p={v['p_two_sided']:.4f} holm={v.get('p_holm', float('nan')):.4f} +{v['positive']}/-{v['negative']}")
        print("selected failures", out["budgets"][str(b)]["selected_failures_mean"])
    print("LOO", out["loo_choices"][top])
    for n in ("site M0-R", "generic M0-R"):
        print(n, out[f"{n} screen on test"])


if __name__ == "__main__":
    main()
