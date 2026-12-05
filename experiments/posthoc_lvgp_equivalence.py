"""Post-hoc summary (not registered): per-factor GP minus LVGP, paired recall.

Collects, from the frozen campaign outputs, the paired difference in held-out
recall between Active-U with the per-factor GP (50 likelihood evaluations) and
Active-U with LVGP (200 evaluations), everything else equal, in every campaign
where both were run (the standard-function campaigns did not include LVGP).  Reports the mean, a paired bootstrap 95% interval
(10,000 resamples, seed 20261205) and an exact (n <= 16) or Monte-Carlo
(100,000 sign flips) two-sided sign-flip p-value.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(20261205)


def stats(diff):
    d = np.asarray(diff, float)
    n = len(d)
    boots = d[RNG.integers(0, n, size=(10_000, n))].mean(axis=1)
    obs = abs(d.mean())
    if n <= 16:
        signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    else:
        signs = RNG.choice((-1, 1), size=(100_000, n))
    p = float(np.mean(np.abs((signs * d).mean(axis=1)) >= obs - 1e-12))
    return {"n": n, "mean": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "p_two_sided": p}


def synthetic_like(files, a="minimal_active_u", b="lvgp_active_u", by_benchmark=False):
    raw = [r for f in files for r in json.loads(Path(f).read_text())["raw_runs"]]
    out = {}
    for r in raw:
        key = (r["benchmark"] if by_benchmark else "pooled", int(r["budget"]))
        out.setdefault(key, []).append(r["methods"][a]["recall"] - r["methods"][b]["recall"])
    return {f"{k[0]} B={k[1]}": stats(v) for k, v in sorted(out.items())}


def main():
    res = {}
    res["synthetic M1/M2"] = synthetic_like([ROOT / "outputs" / "minimal_method_campaign_v2_tuning50_results.json"])
    for L in ("L1", "L2", "L3"):
        res[f"published formulation {L}"] = synthetic_like(sorted(glob.glob(str(ROOT / "outputs" / f"literature_campaign_v1_{L}_*.json"))))
    ab = json.loads((ROOT / "outputs" / "ogs_physics_ablation_v1_results.json").read_text())["raw_runs"]
    for mean, (a, b) in (("zero mean", ("mor_al_fault", "lvgp_active_u")), ("M0-R mean", ("m0r_active_u", "m0r_lvgp_active_u"))):
        res[f"OGS open reservoirs, {mean}"] = {f"B={B}": stats([r["methods_extended"][a]["recall"] - r["methods_extended"][b]["recall"]
                                                              for r in ab if r["budget"] == B]) for B in (48, 72)}
    cp = json.loads((ROOT / "outputs" / "ogs_compartment_campaign_v1_results.json").read_text())["raw_runs"]
    for mean, (a, b) in (("zero mean", ("mor_al_fault", "lvgp_active_u")), ("M0-R mean", ("m0r_active_u", "m0r_lvgp_active_u"))):
        res[f"OGS closed compartments, {mean}"] = {f"B={B}": stats([r["methods"][a]["closed"]["recall"] - r["methods"][b]["closed"]["recall"]
                                                                   for r in cp if r["budget"] == B]) for B in (72, 108)}
    st = json.loads((ROOT / "site" / "outputs" / "smeaheia_site_campaign_v1_results.json").read_text())["raw_runs"]
    res["OGS Smeaheia, site M0-R mean"] = {f"B={B}": stats([r["methods"]["m0r_active_u"]["all"]["recall"] - r["methods"]["m0r_lvgp_active_u"]["all"]["recall"]
                                                          for r in st if r["budget"] == B]) for B in (64, 128)}
    out = ROOT / "outputs" / "posthoc" / "lvgp_equivalence.json"
    out.write_text(json.dumps({"status": "posthoc_not_registered", "contrast": "per-factor GP minus LVGP, Active-U, recall", "results": res}, indent=1))
    for k, v in res.items():
        for kk, s in v.items():
            print(f"{k:45s} {kk:12s} n={s['n']:2d} {s['mean']:+.3f} [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}] p={s['p_two_sided']:.3f}")


if __name__ == "__main__":
    main()
