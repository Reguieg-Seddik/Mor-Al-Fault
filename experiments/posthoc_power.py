"""Post-hoc (not registered): minimum detectable effect of each primary contrast.

MDE = (t_{0.975, n-1} + t_{0.80, n-1}) * sd(paired differences) / sqrt(n): the smallest
mean paired recall gain detectable with 80% power by a two-sided paired test at 5%,
given the observed between-replicate spread.  The sign-flip test used in the paper
also has a floor on its smallest attainable p-value (2 / 2^n)."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import t
ROOT = Path(__file__).resolve().parents[1]

def mde(d):
    d = np.asarray(d, float); n = len(d)
    return {"n": n, "mean": float(d.mean()), "sd": float(d.std(ddof=1)),
            "mde_80": float((t.ppf(0.975, n - 1) + t.ppf(0.80, n - 1)) * d.std(ddof=1) / np.sqrt(n)),
            "min_signflip_p": 2.0 / 2 ** n if n <= 30 else None}

out = {}
raw = json.loads((ROOT / "outputs" / "minimal_method_campaign_v2_tuning50_results.json").read_text())["raw_runs"]
out["synthetic M1/M2: zero-mean Active-U - QMC, B=150"] = mde([r["methods"]["minimal_active_u"]["recall"] - r["methods"]["balanced_qmc"]["recall"] for r in raw if r["budget"] == 150])
ab = json.loads((ROOT / "outputs" / "ogs_physics_ablation_v1_results.json").read_text())["raw_runs"]
out["open reservoirs: M0-R+Active-U - M0-R+QMC, B=72"] = mde([r["methods_extended"]["m0r_active_u"]["recall"] - r["methods_extended"]["m0r_qmc"]["recall"] for r in ab if r["budget"] == 72])
cp = json.loads((ROOT / "outputs" / "ogs_compartment_campaign_v1_results.json").read_text())["raw_runs"]
out["closed compartments: M0-R+Active-U - M0-R+QMC, B=108"] = mde([r["methods"]["m0r_active_u"]["closed"]["recall"] - r["methods"]["m0r_qmc"]["closed"]["recall"] for r in cp if r["budget"] == 108])
st = json.loads((ROOT / "site" / "outputs" / "smeaheia_site_campaign_v1_results.json").read_text())["raw_runs"]
out["Smeaheia: site M0-R+Active-U - M0-R+QMC, B=128"] = mde([r["methods"]["m0r_active_u"]["all"]["recall"] - r["methods"]["m0r_qmc"]["all"]["recall"] for r in st if r["budget"] == 128])
(ROOT / "outputs" / "posthoc" / "power.json").write_text(json.dumps({"status": "posthoc_not_registered", "results": out}, indent=1))
for k, v in out.items(): print(f"{k:55s} n={v['n']} mean={v['mean']:+.3f} sd={v['sd']:.3f} MDE={v['mde_80']:.3f}")
