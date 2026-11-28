"""Analysis of the closed-compartment campaign (ogs_compartment_campaign_v1).

Primary: m0r_active_u minus m0r_qmc, recall on the closed-compartment test runs
at B = 108, exact two-sided sign-flip test and paired bootstrap over replicates.
Secondary contrasts are Holm-adjusted per budget and scope.  Also reports mean
metrics per arm, conservative flagging from the stored test predictions and
the LOO choices.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

PRIMARY = ("m0r_active_u", "m0r_qmc")
SECONDARY = [("m0r_active_u", "M0-R screen"), ("mor_al_fault", "balanced_qmc"), ("mor_al_fault", "random_continuation"),
             ("m0r_active_u", "m0r_random"), ("m0r_active_u", "m0r_lvgp_active_u"), ("ko_active_u", "m0r_active_u"),
             ("loo_active_u", "m0r_active_u"), ("loo_active_u", "mor_al_fault"), ("m0r_active_u", "mor_al_fault"),
             ("mor_al_fault", "lvgp_active_u"), ("ko_active_u", "m0r_qmc")]


def exact_signflip(d):
    d = np.asarray(d, float)
    n = len(d)
    obs = abs(d.mean())
    if n > 16:
        rng = np.random.default_rng(0)
        s = rng.choice([-1, 1], size=(200000, n))
        return float(np.mean(np.abs((s * d).mean(axis=1)) >= obs - 1e-12))
    cnt = 0
    for signs in itertools.product((-1, 1), repeat=n):
        if abs(np.dot(signs, d) / n) >= obs - 1e-12:
            cnt += 1
    return cnt / 2 ** n


def boot(d, seed=20266001, b=50000):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(b, len(d)))].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj.tolist()


def value(row, arm, scope, metric="recall"):
    if arm.endswith(" screen"):
        return row["screens_without_ogs"][arm.replace(" screen", "")][scope][metric]
    return row["methods"][arm][scope][metric]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=ROOT / "outputs" / "ogs_compartment_campaign_v1_results.json")
    p.add_argument("--output", type=Path, default=ROOT / "numerical_gate" / "ogs_compartment_campaign_v1_analysis.json")
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    d = json.loads(a.input.read_text())
    raw = d["raw_runs"]
    truth = np.asarray(d["test_truth"])
    closed = np.asarray(d["test_closed"])
    budgets = sorted({r["budget"] for r in raw})
    arms = list(raw[0]["methods"])
    out = {"test_reactivations": {"all": int(np.sum(truth <= 0)), "closed": int(np.sum(truth[closed] <= 0)),
                                  "open": int(np.sum(truth[~closed] <= 0))},
           "test_size": {"all": int(len(truth)), "closed": int(closed.sum())},
           "missing_runs": d["missing_runs"], "loo_choices": {}, "budgets": {}}
    for b in budgets:
        R = sorted([r for r in raw if r["budget"] == b], key=lambda r: r["replicate"])
        out["loo_choices"][str(b)] = [r["loo_choice"] for r in R]
        res = {"means": {}, "contrasts": {}, "conservative": {}}
        for scope in ("closed", "all", "open"):
            res["means"][scope] = {arm: {m: float(np.mean([value(r, arm, scope, m) for r in R]))
                                         for m in ("recall", "precision", "f1")}
                                   for arm in arms + ["M0-R screen", "M0 screen"]}
            cons = {}
            for (x, y) in [PRIMARY] + SECONDARY:
                diff = [value(r, x, scope) - value(r, y, scope) for r in R]
                cons[f"{x} minus {y}"] = {"mean": float(np.mean(diff)), "ci95": boot(diff),
                                          "p_two_sided": exact_signflip(diff),
                                          "positive": int(sum(v > 0 for v in diff)), "negative": int(sum(v < 0 for v in diff)),
                                          "per_replicate": diff}
            keys = [f"{x} minus {y}" for x, y in SECONDARY]
            for k, ph in zip(keys, holm([cons[k]["p_two_sided"] for k in keys])):
                cons[k]["p_holm"] = ph
            res["contrasts"][scope] = cons
        # conservative flagging from stored predictions
        for arm in arms:
            for t in (0.0, 0.5, 1.0):
                rec, prec, frac = [], [], []
                for scope_mask, name in ((closed, "closed"), (np.ones_like(closed), "all")):
                    pass
                for r in R:
                    mu = np.asarray(r["test_predictions"][arm]["mean"])
                    f = mu <= t
                    tt = truth <= 0
                    rec.append(float(np.sum(f & tt & closed) / max(np.sum(tt & closed), 1)))
                    prec.append(float(np.sum(f & tt) / max(np.sum(f), 1)))
                    frac.append(float(np.mean(f)))
                res["conservative"].setdefault(arm, {})[f"{t:g}"] = {"closed_recall": float(np.mean(rec)),
                                                                     "all_precision": float(np.mean(prec)),
                                                                     "flagged_fraction": float(np.mean(frac))}
        res["selected_closed_mean"] = {arm: float(np.mean([r["methods"][arm]["selected_closed"] for r in R])) for arm in arms}
        res["selected_failures_mean"] = {arm: float(np.mean([r["methods"][arm]["selected_failures"] for r in R])) for arm in arms}
        if "ko_active_u" in arms:
            res["ko_rho"] = [r["methods"]["ko_active_u"].get("rho") for r in R]
        out["budgets"][str(b)] = res
    m0r = np.asarray(d["test_m0r"])
    out["m0r_screen_test"] = {
        scope: {"rmse": float(np.sqrt(np.mean((m0r[mask] - truth[mask]) ** 2))),
                "bias_mean_m0r_minus_ogs": float(np.mean(m0r[mask] - truth[mask])),
                "recall": float(np.sum((m0r <= 0) & (truth <= 0) & mask) / max(np.sum((truth <= 0) & mask), 1)),
                "precision": float(np.sum((m0r <= 0) & (truth <= 0) & mask) / max(np.sum((m0r <= 0) & mask), 1))}
        for scope, mask in (("closed", closed), ("open", ~closed))}
    a.output.write_text(json.dumps(out, indent=1))
    top = str(max(budgets))
    pc = out["budgets"][top]["contrasts"]["closed"][f"{PRIMARY[0]} minus {PRIMARY[1]}"]
    print("test reactivations", out["test_reactivations"], "missing", out["missing_runs"])
    print("PRIMARY closed B=%s: %+.3f %s p=%.4f (+%d/-%d)" % (top, pc["mean"], np.round(pc["ci95"], 3), pc["p_two_sided"], pc["positive"], pc["negative"]))
    for b in budgets:
        for scope in ("closed", "all"):
            print(f"== B={b} {scope}")
            for arm, v in out["budgets"][str(b)]["means"][scope].items():
                print(f"   {arm:22s} R={v['recall']:.3f} P={v['precision']:.3f} F1={v['f1']:.3f}")
            for k, v in out["budgets"][str(b)]["contrasts"][scope].items():
                print(f"   {k:45s} {v['mean']:+.3f} {np.round(v['ci95'], 3)} p={v['p_two_sided']:.4f} holm={v.get('p_holm', float('nan')):.4f} +{v['positive']}/-{v['negative']}")
    print("LOO choices", out["loo_choices"][top])
    print("M0-R screen on test", out["m0r_screen_test"])


if __name__ == "__main__":
    main()
