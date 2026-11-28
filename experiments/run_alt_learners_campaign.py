"""Alternative-learner campaign (alt_learners_campaign_v1): the residual-learning stage
of Mor-AL-Fault with non-GP learners, on the two OpenGeoSys campaigns.

Everything except the learner is identical to the registered GP campaigns:
  open         ogs_physics_ablation_v1: 12 open-reservoir configurations, pool_r (360 runs),
               24-run balanced QMC start, batches of 6, B = 48 and 72; evaluation on the
               480-run test set and on the extended set (test + the 11 unseen pools).
  compartment  ogs_compartment_campaign_v1: 18 configurations, open pool_r + closed pool_r,
               36-run start, batches of 6, B = 72 and 108; evaluation on the 720 test runs
               (closed and open subsets).
The GP arms are not re-run: they are read, replicate by replicate, from the registered outputs.

Arms (learner settings frozen in the registry from the synthetic-only tuning):
  <learner>_zero   Active-U with the learner's mean and std, zero prior mean
  <learner>_m0r    Active-U on the residual of M0-R (prior mean M0-R)
  svm_zero/svm_m0r RBF SVC on the reactivation label with the Bourinet et al. (2011)
                   margin criterion (M0-R margin as an extra input in svm_m0r)
  physics_margin   no learner in the selection: runs ordered by |M0-R margin|; the
                   prediction uses the per-factor GP on the M0-R residual, as in m0r_qmc
One output file per campaign, arm and replicate (resumable).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from paper1 import alt_learners as AL
from paper1.acquisition import u_score
from paper1.config_io import dump_json, load_yaml_compatible
from paper1.metrics import classification_metrics
from paper1.mixed_gp import MixedGaussianProcess
from paper1.recalibrated_model import RecalibratedFaultModel
from paper1.scenario_generator import encode_scenarios
from build_ogs_oracle_manifests import configurations as configurations12
from registry_lock import verify_lock
from run_ogs_compartment_al import combine, configurations18
from run_ogs_oracle_al import load_set

REG = ROOT / "experiments" / "alt_learners_campaign_v1.yaml"
LOCK = ROOT / "experiments" / "alt_learners_campaign_v1.lock.json"


def setup(campaign: str, r: int, m0r, lab: str = "ogs"):
    if campaign == "open":
        reg = load_yaml_compatible(ROOT / "experiments" / "ogs_physics_ablation_v1.yaml")
        cfgs = configurations12(reg)
        root = ROOT / "numerical_gate" / "ogs_oracle_v1"
        sets = {"test": load_set(root / "test_manifest.csv", root / "runs", lab, m0r)}
        for k in range(int(reg["replicates"])):
            sets[f"pool_{k:02d}"] = load_set(root / f"pool_{k:02d}_manifest.csv", root / "runs", lab, m0r)
        scen, y, ids = sets[f"pool_{r:02d}"]
        per = int(reg["pool_per_configuration"])
        index = {cid: i for i, cid in enumerate(ids)}
        rr = [f"P{r:02d}-{c * per + w:04d}" for w in range(per) for c in range(len(cfgs))]
        qmc = [index[c] for c in rr if c in index]
        evals = {"test": sets["test"]}
        others = [n for n in sets if n != f"pool_{r:02d}"]
        evals["extended"] = (sum((sets[n][0] for n in others), []), np.concatenate([sets[n][1] for n in others]), None)
    else:
        reg = load_yaml_compatible(ROOT / "experiments" / "ogs_compartment_campaign_v1.yaml")
        cfgs = configurations18(reg)
        o, c = ROOT / "numerical_gate" / "ogs_oracle_v1", ROOT / "numerical_gate" / "ogs_compartment_v1"
        scen, y, ids = combine(load_set(o / f"pool_{r:02d}_manifest.csv", o / "runs", lab, m0r),
                               load_set(c / f"pool_{r:02d}_manifest.csv", c / "runs", lab, m0r))
        per = int(reg["pool_per_configuration"])
        by = {cf.identifier: [] for cf in cfgs}
        for i, s in enumerate(scen):
            by[s.configuration.identifier].append(i)
        qmc = [by[cf.identifier][w] for w in range(per) for cf in cfgs if w < len(by[cf.identifier])]
        evals = {"test": combine(load_set(o / "test_manifest.csv", o / "runs", lab, m0r),
                                 load_set(c / "test_manifest.csv", c / "runs", lab, m0r))}
    budgets = [int(b) for b in reg["budgets"]]
    return reg, cfgs, scen, y, ids, qmc[:int(reg["initial_design_size"])], budgets, int(reg["batch_size"]), evals


def diverse_smallest(cand, crit, X, take, rmin):
    """Greedy smallest-criterion batch skipping candidates closer than rmin to a batch member."""
    order = cand[np.lexsort((cand, crit))]
    chosen = []
    for i in order:
        if all(np.linalg.norm(X[i] - X[j]) >= rmin for j in chosen):
            chosen.append(int(i))
        if len(chosen) == take:
            break
    for i in order:  # fill if the distance rule left the batch short
        if len(chosen) == take:
            break
        if int(i) not in chosen:
            chosen.append(int(i))
    return chosen


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--registry", type=Path, default=REG)
    p.add_argument("--campaign", choices=("open", "compartment"), required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--replicate", type=int, required=True)
    p.add_argument("--outdir", type=Path, default=ROOT / "outputs" / "alt_learners_campaign_v1")
    p.add_argument("--labels", choices=("ogs", "m0r_development"), default="ogs",
                   help="m0r_development: M0-R margins as labels, for testing the code without OpenGeoSys output")
    a = p.parse_args()
    lock = a.registry.parent / (a.registry.name.replace(".yaml", ".lock.json"))
    verify_lock(a.registry.resolve(), lock.resolve())
    reg = load_yaml_compatible(a.registry)
    if a.arm not in reg["arms"]:
        raise KeyError(f"{a.arm} is not an arm of {a.registry.name}")
    out = a.outdir / a.campaign / a.arm / f"rep{a.replicate:02d}.json"
    if out.exists():
        return
    cal = load_yaml_compatible(ROOT / "numerical_gate" / "recalibrated_m0r_calibration.json")
    m0r = RecalibratedFaultModel(stress_path_coefficient=cal["stress_path_coefficient"], time_factor=cal["time_factor"])
    if a.labels != "ogs" and a.outdir == ROOT / "outputs" / "alt_learners_campaign_v1":
        raise ValueError("development labels need their own --outdir")
    creg, cfgs, scen, y, ids, initial, budgets, batch, evals = setup(a.campaign, a.replicate, m0r, a.labels)
    xc, xk, _ = encode_scenarios(scen, cfgs)
    levels = tuple(int(np.max(xk[:, f])) + 1 for f in range(xk.shape[1]))
    prior_pool = np.asarray([m0r.evaluate(s).margin_mpa for s in scen])
    top = max(budgets)
    arm = a.arm
    seed = int(reg["seed_base"]) + 1000 * a.replicate
    use_prior = arm.endswith("_m0r") or arm == "physics_margin"
    low = prior_pool if use_prior else np.zeros_like(y)
    X = AL.design(xc, xk, levels)
    selected = list(initial)
    available = np.ones(len(y), dtype=bool)
    available[selected] = False
    rng = np.random.default_rng(seed)

    def make(learner_name):
        return getattr(AL, learner_name)(levels, seed=seed, **reg["learners"][learner_name])

    learner_name = None if arm == "physics_margin" else reg["arms"][arm]["learner"]
    while len(selected) < top:
        cand = np.flatnonzero(available)
        take = min(batch, top - len(selected), len(cand))
        if arm == "physics_margin":
            chosen = cand[np.lexsort((cand, np.abs(prior_pool[cand])))[:take]].tolist()
        elif learner_name == "ActiveSVM":
            m = make("ActiveSVM").fit(xc[selected], xk[selected], y[selected], prior=low[selected] if use_prior else None)
            if m.single is not None and not use_prior:
                chosen = rng.choice(cand, take, replace=False).tolist()
            else:
                s = m.score(xc[cand], xk[cand], prior=low[cand] if use_prior else None)
                rmin = float(reg["svm_batch_min_distance"])
                chosen = diverse_smallest(cand, np.abs(s), X, take, rmin)
        else:
            m = make(learner_name).fit(xc[selected], xk[selected], y[selected] - low[selected])
            mu, sd = m.predict(xc[cand], xk[cand])
            score = u_score(low[cand] + mu, sd)
            chosen = cand[np.lexsort((cand, score))[:take]].tolist()
        selected.extend(chosen)
        available[chosen] = False
    result = {"campaign": a.campaign, "arm": arm, "replicate": a.replicate, "budgets": {}}
    for B in budgets:
        idx = selected[:B]
        res = {"selected_failures": int(np.sum(y[idx] <= 0)), "selected_case_ids": [ids[i] for i in idx]}
        if arm == "physics_margin":
            gp = MixedGaussianProcess.fit_factor_budgeted(xc[idx], xk[idx], y[idx] - low[idx],
                                                          evaluation_budget=int(creg["reference_evaluation_budget"]))
            predict = lambda c, k, sc: (np.asarray([m0r.evaluate(s).margin_mpa for s in sc]) + gp.predict(c, k))
        elif learner_name == "ActiveSVM":
            m = make("ActiveSVM").fit(xc[idx], xk[idx], y[idx], prior=low[idx] if use_prior else None)
            predict = lambda c, k, sc: m.score(c, k, prior=np.asarray([m0r.evaluate(s).margin_mpa for s in sc]) if use_prior else None)
        else:
            m = make(learner_name).fit(xc[idx], xk[idx], y[idx] - low[idx])
            predict = lambda c, k, sc: ((np.asarray([m0r.evaluate(s).margin_mpa for s in sc]) if use_prior else 0.0)
                                        + m.predict(c, k)[0])
        for ename, (es, ey, _) in evals.items():
            ec, ek, _ = encode_scenarios(es, cfgs)
            pred = np.asarray(predict(ec, ek, es), float)
            entry = {"all": classification_metrics(ey, pred)}
            if learner_name != "ActiveSVM":
                entry["rmse_margin_mpa"] = float(np.sqrt(np.mean((pred - ey) ** 2)))
            if a.campaign == "compartment":
                closed = np.asarray([s.configuration.well_fault_relation == "closed_compartment" for s in es])
                entry["closed"] = classification_metrics(ey[closed], pred[closed])
                entry["open"] = classification_metrics(ey[~closed], pred[~closed])
            if ename == "test":
                entry["prediction"] = np.round(pred, 4).tolist()
            res[ename] = entry
        result["budgets"][str(B)] = res
    out.parent.mkdir(parents=True, exist_ok=True)
    dump_json(out, result)
    print(a.campaign, arm, a.replicate, {B: round(v["test"]["all"]["recall"], 3) for B, v in result["budgets"].items()}, flush=True)


if __name__ == "__main__":
    main()
