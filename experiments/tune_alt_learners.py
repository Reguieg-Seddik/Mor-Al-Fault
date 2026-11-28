"""Development tuning of the non-GP learners on synthetic labels only (no OpenGeoSys output).

Inputs: a fresh balanced QMC design of the 18-configuration OpenGeoSys sub-GMB
(skip 7,000,000, disjoint from every OpenGeoSys pool and test set), labelled by the
synthetic benchmarks.  Tasks:
  M1, M2              learn the margin from scratch (zero mean)
  M1-M0, M2-M0        learn the residual of M0 (prior mean M0), classify sign(M0 + residual)
Training sizes 36, 72 and 108 (random subsets, 5 repeats); evaluation on the rest.
Criterion: mean F1 of the predicted reactivation state over tasks, sizes and repeats;
tie-break (within 0.01): mean normalised CRPS (calibration of the predictive std, which
Active-U uses).  The selected setting of each learner is frozen in the registry of the
alternative-learner campaign before any OpenGeoSys label is used.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from paper1 import alt_learners as AL
from paper1 import alt_gp_jax as JG
AL.ICMGP, AL.DKLGP = JG.ICMGP, JG.DKLGP
from paper1.config_io import load_yaml_compatible
from paper1.metrics import classification_metrics
from paper1.reduced_model import make_reduced_model
from paper1.scenario_generator import encode_scenarios, generate_scenarios
from run_ogs_compartment_al import configurations18

GRIDS = {
    "RandomForest": [dict(max_features=f, min_samples_leaf=l) for f in (1.0, 0.5, 0.33) for l in (1, 3)],
    "QuantileBoosting": [dict(n_estimators=n, learning_rate=r, max_depth=d) for n in (100, 300) for r in (0.05, 0.1) for d in (2, 3)],
    "NGBoostNormal": [dict(n_estimators=n, learning_rate=r, max_depth=d) for n in (200, 500) for r in (0.01, 0.03) for d in (2, 3)],
    "DeepEnsemble": [dict(hidden=h, alpha=a) for h in ((32, 32), (64, 64)) for a in (1e-4, 1e-2)],
    "BART": [dict(trees=m, categorical="onehot") for m in (20, 50, 100, 200)],
    "BootstrapPCE": [dict(degree=d, q=q) for d in (2, 3) for q in (0.5, 0.75)],
    "PCKriging": [dict(degree=d, q=0.75) for d in (1, 2)],
    "ActiveSVM": [dict(C=c, gamma=g, prior_scale=s) for c in (1.0, 10.0, 100.0, 1000.0) for g in ("scale", 0.01, 0.03, 0.1)
                  for s in (0.2, 1.0)],
    "GPReference": [dict()],
    "ICMGP": [dict(rank=r) for r in (1, 2)],
    "ICMGP2": [dict(rank=r) for r in (3, 4)],   # stage 2: rank 2 was the edge of the first grid
    "DKLGP2": [dict(hidden=h, features=f, weight_decay=0.1) for h in (16, 32) for f in (6, 8)],  # 4 features was the edge
    "DKLGP3": [dict(hidden=h, features=f, weight_decay=0.1) for h in (16, 32) for f in (12, 16)],  # 8 features was the edge
    "DKLGP4": [dict(hidden=h, features=12, weight_decay=0.1) for h in (64, 128)],  # 32 hidden units was the edge
    "DKLGP": [dict(hidden=h, features=f, weight_decay=w) for h in (16, 32) for f in (2, 4) for w in (1e-3, 1e-1)],
    # stage 2: the stage-1 optimum of both boosting learners lay on the edge of its grid
    "QuantileBoosting2": [dict(n_estimators=n, learning_rate=r, max_depth=d, min_samples_leaf=l)
                          for n in (300, 600, 1000) for r in (0.1, 0.2) for d in (1, 2) for l in (1, 3)],
    "NGBoostNormal2": [dict(n_estimators=n, learning_rate=r, max_depth=d) for n in (200, 400) for r in (0.03, 0.06)
                       for d in (3, 4, 5)],
    # stage 2 for BART: deterministic simulator (small noise prior) and deeper trees (beta)
    "BART2": [dict(trees=100, beta=b, noise_scale=s) for b in (2.0, 1.0) for s in (1.0, 0.1)],
    "BART3": [dict(trees=200, beta=b, noise_scale=s) for b in (2.0, 1.0) for s in (1.0, 0.1)],
    # stage 3 for NGBoost: the optimum moved to the deepest trees of stage 2
    "NGBoostNormal3": [dict(n_estimators=200, learning_rate=r, max_depth=d) for r in (0.03, 0.06) for d in (6, 8, 10)],
}


def crps_norm(y, mu, sd):
    sd = np.maximum(sd, 1e-9)
    z = (y - mu) / sd
    return float(np.mean(sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--learner", required=True, choices=sorted(GRIDS))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    reg = load_yaml_compatible(ROOT / "experiments" / "ogs_compartment_campaign_v1.yaml")
    cfgs = configurations18(reg)
    scen = generate_scenarios(cfgs, 120, skip=7_000_000)
    xc, xk, _ = encode_scenarios(scen, cfgs)
    levels = tuple(int(np.max(xk[:, f])) + 1 for f in range(xk.shape[1]))
    g = {b: np.asarray([make_reduced_model(b).evaluate(s).margin_mpa for s in scen]) for b in ("M0", "M1", "M2")}
    tasks = {"M1": (g["M1"], np.zeros(len(scen))), "M2": (g["M2"], np.zeros(len(scen))),
             "M1-M0": (g["M1"], g["M0"]), "M2-M0": (g["M2"], g["M0"])}
    res = []
    for setting in GRIDS[a.learner]:
        try:
            res.append(evaluate(a, setting, tasks, scen, xc, xk, levels))
        except Exception as exc:  # e.g. a BART worker killed for memory: recorded, not retried
            import paper1.alt_bart as AB
            if AB._POOL is not None:
                for proc in list(getattr(AB._POOL, "_processes", {}).values()):
                    proc.kill()
                AB._POOL.shutdown(wait=False, cancel_futures=True)
            AB._POOL = None
            res.append({"setting": dict(setting), "failed": repr(exc)[:200], "f1": -1.0, "recall": -1.0, "crps_norm": None})
        print(a.learner, res[-1], flush=True)
    ok = [r for r in res if "failed" not in r]
    best_f1 = max(r["f1"] for r in ok)
    near = [r for r in ok if r["f1"] >= best_f1 - 0.01]
    chosen = min(near, key=lambda r: r["crps_norm"] if r["crps_norm"] is not None else -r["f1"])
    a.output.write_text(json.dumps({"learner": a.learner, "results": res, "chosen": chosen["setting"]}, indent=1))
    print("CHOSEN", a.learner, chosen, flush=True)


def evaluate(a, setting, tasks, scen, xc, xk, levels):
    if True:
        t0 = time.time()
        f1s, crps, recs = [], [], []
        for (tname, (full, prior)), n, rep in itertools.product(tasks.items(), (36, 72, 108), range(5)):
            rng = np.random.default_rng(1000 * n + rep)
            tr = rng.choice(len(scen), n, replace=False)
            te = np.setdiff1d(np.arange(len(scen)), tr)
            Learner = getattr(AL, a.learner.rstrip('234'))
            if a.learner.rstrip("234") == "ActiveSVM":
                m = Learner(levels, seed=rep, **setting).fit(xc[tr], xk[tr], full[tr], prior=None if tname in ("M1", "M2") else prior[tr])
                pred = m.score(xc[te], xk[te], prior=None if tname in ("M1", "M2") else prior[te])
            else:
                m = Learner(levels, seed=rep, **setting).fit(xc[tr], xk[tr], full[tr] - prior[tr])
                mu, sd = m.predict(xc[te], xk[te])
                pred = prior[te] + mu
                crps.append(crps_norm(full[te] - prior[te], mu, sd) / max(np.std(full[te] - prior[te]), 1e-9))
            cm = classification_metrics(full[te], pred)
            f1s.append(cm["f1"]); recs.append(cm["recall"])
        return {"setting": {k: (list(v) if isinstance(v, tuple) else v) for k, v in setting.items()},
                "f1": float(np.mean(f1s)), "recall": float(np.mean(recs)),
                "crps_norm": float(np.mean(crps)) if crps else None, "seconds": time.time() - t0}


if __name__ == "__main__":
    main()
