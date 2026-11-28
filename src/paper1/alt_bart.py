"""BART fit-and-predict in a recycled worker process (used by alt_learners.BART).

pymc-bart keeps every sampled tree of every fit alive (in a multiprocessing Manager
server process, or in the BART op when the Manager is replaced by a plain list), about
0.5 GB per fit at our settings.  The fit therefore runs in a spawned worker process
that is replaced after every fit, and the Manager is replaced by a plain list
(equivalent with single-process sampling).  Results are unchanged: the fit is seeded.
"""

from __future__ import annotations

import numpy as np

_POOL = None


def _worker(X, t, Xq, trees, draws, tune, chains, rules_spec, seed, beta=2.0, noise_scale=1.0):
    import logging
    import types
    import warnings
    warnings.filterwarnings("ignore")
    logging.getLogger("pymc").setLevel(logging.ERROR)
    import pymc as pm
    import pymc_bart as pmb
    import pymc_bart.bart as pmb_bart
    pmb_bart.Manager = lambda: types.SimpleNamespace(list=list)
    kw = {}
    if rules_spec is not None:
        kw["split_rules"] = ["ContinuousSplit" if r == "c" else "OneHotSplit" for r in rules_spec]
    with pm.Model():
        xd = pm.Data("X", X)
        mu = pmb.BART("mu", xd, t, m=trees, beta=beta, shape=xd.shape[0], **kw)
        s = pm.HalfNormal("s", noise_scale)
        pm.Normal("y", mu, s, observed=t, shape=xd.shape[0])
        idata = pm.sample(draws=draws, tune=tune, chains=chains, cores=1, random_seed=seed,
                          progressbar=False, compute_convergence_checks=False)
        pm.set_data({"X": Xq})
        pp = pm.sample_posterior_predictive(idata.posterior.to_dataset().drop_vars("mu"), var_names=["mu"],
                                            progressbar=False, random_seed=seed + 1)
    P = np.asarray(pp.posterior_predictive["mu"].values).reshape(-1, len(Xq))
    return P.mean(0), P.std(0)


def fit_predict(*args):
    global _POOL
    if _POOL is None:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        _POOL = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"), max_tasks_per_child=1)
    try:
        return _POOL.submit(_worker, *args).result()
    except Exception:
        for proc in list(getattr(_POOL, "_processes", {}).values()):
            proc.kill()
        _POOL.shutdown(wait=False, cancel_futures=True)
        _POOL = None
        raise
