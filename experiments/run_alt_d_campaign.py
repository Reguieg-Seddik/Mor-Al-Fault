"""Alternative-learner campaign, part D (alt_learners_campaign_v1d): two further GP
learners (multi-task ICM GP, deep kernel learning) with Active-U, and four further
acquisition criteria (EFF, U with kriging-believer batch, SUR, EIG) with the per-factor GP.

Pools, initial designs, batches, budgets, test sets and evaluation are those of
run_alt_learners_campaign.py (imported unchanged); outputs go to the same folder.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from paper1 import alt_acquisition as AQ
from paper1 import alt_gp_jax as JG
from paper1.acquisition import u_score
from paper1.config_io import dump_json, load_yaml_compatible
from paper1.metrics import classification_metrics
from paper1.mixed_gp import MixedGaussianProcess
from paper1.recalibrated_model import RecalibratedFaultModel
from paper1.scenario_generator import encode_scenarios
from registry_lock import verify_lock
from run_alt_learners_campaign import setup


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--registry", type=Path, default=ROOT / "experiments" / "alt_learners_campaign_v1d.yaml")
    p.add_argument("--campaign", choices=("open", "compartment"), required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--replicate", type=int, required=True)
    p.add_argument("--outdir", type=Path, default=ROOT / "outputs" / "alt_learners_campaign_v1")
    p.add_argument("--labels", choices=("ogs", "m0r_development"), default="ogs")
    a = p.parse_args()
    verify_lock(a.registry.resolve(), (a.registry.parent / a.registry.name.replace(".yaml", ".lock.json")).resolve())
    reg = load_yaml_compatible(a.registry)
    spec = reg["arms"][a.arm]
    if a.labels != "ogs" and a.outdir == ROOT / "outputs" / "alt_learners_campaign_v1":
        raise ValueError("development labels need their own --outdir")
    out = a.outdir / a.campaign / a.arm / f"rep{a.replicate:02d}.json"
    if out.exists():
        return
    cal = load_yaml_compatible(ROOT / "numerical_gate" / "recalibrated_m0r_calibration.json")
    m0r = RecalibratedFaultModel(stress_path_coefficient=cal["stress_path_coefficient"], time_factor=cal["time_factor"])
    creg, cfgs, scen, y, ids, initial, budgets, batch, evals = setup(a.campaign, a.replicate, m0r, a.labels)
    ev = int(creg["reference_evaluation_budget"])
    xc, xk, _ = encode_scenarios(scen, cfgs)
    levels = tuple(int(np.max(xk[:, f])) + 1 for f in range(xk.shape[1]))
    use_prior = spec["prior_mean"] == "M0-R"
    low = np.asarray([m0r.evaluate(s).margin_mpa for s in scen]) if use_prior else np.zeros(len(y))
    seed = int(reg["seed_base"]) + 1000 * a.replicate
    learner = spec.get("learner")
    acq = spec.get("acquisition", "u")

    def fit(idx):
        if learner == "ICMGP":
            return JG.ICMGP(levels, seed=seed, **reg["learners"]["ICMGP"]).fit(xc[idx], xk[idx], y[idx] - low[idx])
        if learner == "DKLGP":
            return JG.DKLGP(levels, seed=seed, **reg["learners"]["DKLGP"]).fit(xc[idx], xk[idx], y[idx] - low[idx])
        return MixedGaussianProcess.fit_factor_budgeted(xc[idx], xk[idx], y[idx] - low[idx], evaluation_budget=ev)

    def pred(m, c, k):
        if isinstance(m, MixedGaussianProcess):
            return m.predict(c, k, return_std=True)
        return m.predict(c, k)

    selected = list(initial)
    available = np.ones(len(y), dtype=bool)
    available[selected] = False
    top = max(budgets)
    while len(selected) < top:
        cand = np.flatnonzero(available)
        take = min(batch, top - len(selected), len(cand))
        m = fit(selected)
        mu, sd = pred(m, xc[cand], xk[cand])
        full = low[cand] + mu
        if acq == "u":
            chosen = cand[np.lexsort((cand, u_score(full, sd)))[:take]].tolist()
        elif acq == "eff":
            chosen = cand[np.lexsort((cand, -AQ.eff_score(full, sd)))[:take]].tolist()
        else:
            C = m.posterior_covariance(xc[cand], xk[cand], xc[cand], xk[cand])
            noise_var = float(m.noise * m.target_scale_ ** 2)
            chosen = [int(cand[j]) for j in AQ.greedy_batch(full, C, noise_var, take, acq)]
        selected.extend(chosen)
        available[chosen] = False
    result = {"campaign": a.campaign, "arm": a.arm, "replicate": a.replicate, "budgets": {}}
    for B in budgets:
        idx = selected[:B]
        m = fit(idx)
        res = {"selected_failures": int(np.sum(y[idx] <= 0)), "selected_case_ids": [ids[i] for i in idx]}
        for ename, (es, ey, _) in evals.items():
            ec, ek, _ = encode_scenarios(es, cfgs)
            prior = np.asarray([m0r.evaluate(s).margin_mpa for s in es]) if use_prior else 0.0
            p_ = np.asarray(prior + pred(m, ec, ek)[0], float)
            entry = {"all": classification_metrics(ey, p_), "rmse_margin_mpa": float(np.sqrt(np.mean((p_ - ey) ** 2)))}
            if a.campaign == "compartment":
                closed = np.asarray([s.configuration.well_fault_relation == "closed_compartment" for s in es])
                entry["closed"] = classification_metrics(ey[closed], p_[closed])
                entry["open"] = classification_metrics(ey[~closed], p_[~closed])
            if ename == "test":
                entry["prediction"] = np.round(p_, 4).tolist()
            res[ename] = entry
        result["budgets"][str(B)] = res
    out.parent.mkdir(parents=True, exist_ok=True)
    dump_json(out, result)
    print(a.campaign, a.arm, a.replicate, {B: round(v["test"]["all"]["recall"], 3) for B, v in result["budgets"].items()}, flush=True)


if __name__ == "__main__":
    main()
