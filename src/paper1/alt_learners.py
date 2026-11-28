"""Non-Gaussian-process learners for the residual-learning stage (review benchmark).

Every regression learner has the interface
    model = Learner(**settings).fit(xc, xk, y)
    mean, std = model.predict(xc, xk)
with xc the range-normalised continuous inputs and xk the integer categories
(as produced by ``encode_scenarios``).  Categories are one-hot encoded; the
category levels are fixed by ``levels`` so that train and test encodings match.

Learners
  RandomForest        mean and spread over trees (Breiman 2001)
  QuantileBoosting    gradient boosting of the 16th, 50th and 84th percentiles
  NGBoostNormal       natural-gradient boosting of a normal predictive law (Duan et al. 2020)
  DeepEnsemble        ensemble of independently initialised MLPs (Lakshminarayanan et al. 2017)
  BART                Bayesian additive regression trees, posterior mean and std (Chipman et al. 2010)
  BootstrapPCE        sparse polynomial chaos (LARS) with bootstrap spread (Marelli and Sudret 2018)
  PCKriging           sparse PCE trend + per-factor GP on its residual (Schobi et al. 2015)
Classifier
  ActiveSVM           RBF support vector classifier with the margin-based selection of
                      Bourinet et al. (2011); it returns a signed score, not a margin.
"""

from __future__ import annotations

import itertools
import logging
import warnings

import numpy as np

warnings.filterwarnings("ignore")
logging.getLogger("pymc").setLevel(logging.ERROR)
logging.getLogger("pytensor").setLevel(logging.ERROR)


def one_hot(xk: np.ndarray, levels: tuple[int, ...]) -> np.ndarray:
    cols = []
    for f, L in enumerate(levels):
        if L <= 1:
            continue
        cols.append(np.eye(L)[xk[:, f]])
    return np.hstack(cols) if cols else np.zeros((len(xk), 0))


def design(xc, xk, levels):
    return np.hstack([np.asarray(xc, float), one_hot(np.asarray(xk, int), levels)])


class _Standardise:
    def fit_y(self, y):
        self.m, self.s = float(np.mean(y)), float(np.std(y)) or 1.0
        return (y - self.m) / self.s

    def back(self, mu, sd):
        return mu * self.s + self.m, sd * self.s


class RandomForest(_Standardise):
    def __init__(self, levels, n_estimators=500, max_features=1.0, min_samples_leaf=1, seed=0):
        self.levels, self.kw, self.seed = levels, dict(n_estimators=n_estimators, max_features=max_features,
                                                       min_samples_leaf=min_samples_leaf), seed

    def fit(self, xc, xk, y):
        from sklearn.ensemble import RandomForestRegressor
        self.model = RandomForestRegressor(random_state=self.seed, n_jobs=1, **self.kw)
        self.model.fit(design(xc, xk, self.levels), self.fit_y(np.asarray(y, float)))
        return self

    def predict(self, xc, xk):
        X = design(xc, xk, self.levels)
        P = np.stack([t.predict(X) for t in self.model.estimators_])
        return self.back(P.mean(0), P.std(0))


class QuantileBoosting(_Standardise):
    def __init__(self, levels, n_estimators=200, learning_rate=0.05, max_depth=2, min_samples_leaf=3,
                 subsample=0.8, seed=0):
        self.levels, self.seed = levels, seed
        self.kw = dict(n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth,
                       min_samples_leaf=min_samples_leaf, subsample=subsample)

    def fit(self, xc, xk, y):
        from sklearn.ensemble import GradientBoostingRegressor
        X, t = design(xc, xk, self.levels), self.fit_y(np.asarray(y, float))
        self.q = {a: GradientBoostingRegressor(loss="quantile", alpha=a, random_state=self.seed, **self.kw).fit(X, t)
                  for a in (0.16, 0.5, 0.84)}
        return self

    def predict(self, xc, xk):
        X = design(xc, xk, self.levels)
        lo, med, hi = (self.q[a].predict(X) for a in (0.16, 0.5, 0.84))
        return self.back(med, np.maximum((hi - lo) / 2.0, 1e-6))


class NGBoostNormal(_Standardise):
    def __init__(self, levels, n_estimators=300, learning_rate=0.03, max_depth=3, minibatch_frac=1.0, seed=0):
        self.levels, self.seed = levels, seed
        self.kw = dict(n_estimators=n_estimators, learning_rate=learning_rate, minibatch_frac=minibatch_frac)
        self.depth = max_depth

    def fit(self, xc, xk, y):
        from ngboost import NGBRegressor
        from ngboost.distns import Normal
        from sklearn.tree import DecisionTreeRegressor
        base = DecisionTreeRegressor(criterion="friedman_mse", max_depth=self.depth, random_state=self.seed)
        self.model = NGBRegressor(Dist=Normal, Base=base, verbose=False, random_state=self.seed, **self.kw)
        self.model.fit(design(xc, xk, self.levels), self.fit_y(np.asarray(y, float)))
        return self

    def predict(self, xc, xk):
        d = self.model.pred_dist(design(xc, xk, self.levels))
        return self.back(np.asarray(d.params["loc"]), np.asarray(d.params["scale"]))


class DeepEnsemble(_Standardise):
    def __init__(self, levels, members=5, hidden=(64, 64), alpha=1e-3, max_iter=3000, seed=0):
        self.levels, self.members, self.hidden, self.alpha, self.max_iter, self.seed = levels, members, hidden, alpha, max_iter, seed

    def fit(self, xc, xk, y):
        from sklearn.neural_network import MLPRegressor
        X, t = design(xc, xk, self.levels), self.fit_y(np.asarray(y, float))
        self.nets = [MLPRegressor(hidden_layer_sizes=self.hidden, alpha=self.alpha, max_iter=self.max_iter,
                                  learning_rate_init=1e-3, random_state=self.seed + 101 * i).fit(X, t)
                     for i in range(self.members)]
        return self

    def predict(self, xc, xk):
        X = design(xc, xk, self.levels)
        P = np.stack([n.predict(X) for n in self.nets])
        return self.back(P.mean(0), P.std(0))


class BART(_Standardise):
    """BART posterior mean and std.  Each predict() call runs the (seeded, hence identical)
    fit and the prediction in a recycled worker process to bound memory."""

    def __init__(self, levels, trees=50, draws=500, tune=500, chains=2, categorical="onehot", beta=2.0,
                 noise_scale=1.0, seed=0):
        self.levels, self.trees, self.draws, self.tune, self.chains, self.categorical, self.seed = (
            levels, trees, draws, tune, chains, categorical, seed)
        self.beta, self.noise_scale = beta, noise_scale

    def _X(self, xc, xk):
        if self.categorical == "onehot":
            return design(xc, xk, self.levels)
        return np.hstack([np.asarray(xc, float), np.asarray(xk, float)])

    def fit(self, xc, xk, y):
        self.X, self.t = self._X(xc, xk), self.fit_y(np.asarray(y, float))
        self.rules = None if self.categorical == "onehot" else "c" * np.asarray(xc).shape[1] + "s" * np.asarray(xk).shape[1]
        return self

    def predict(self, xc, xk):
        args = (self.X, self.t, self._X(xc, xk), self.trees, self.draws, self.tune, self.chains, self.rules, int(self.seed),
                self.beta, self.noise_scale)
        from paper1.alt_bart import fit_predict
        mu, sd = fit_predict(*args)
        return self.back(mu, sd)


def _legendre_basis(u, degree, q):
    """Hyperbolic (q-norm) truncated total-degree Legendre basis on u in [-1, 1]^d."""
    from numpy.polynomial import legendre
    d = u.shape[1]
    alphas = [a for a in itertools.product(range(degree + 1), repeat=d)
              if 0 < sum(a) <= degree and sum(ai ** q for ai in a) ** (1 / q) <= degree + 1e-9]
    P = [[legendre.legval(u[:, j], [0] * k + [1]) * np.sqrt(2 * k + 1) for k in range(degree + 1)] for j in range(d)]
    cols = [np.prod([P[j][a[j]] for j in range(d)], axis=0) for a in alphas]
    return np.column_stack(cols) if cols else np.zeros((len(u), 0))


class _SparsePCE:
    def __init__(self, levels, degree=2, q=0.75):
        self.levels, self.degree, self.q = levels, degree, q

    def basis(self, xc, xk):
        return np.hstack([_legendre_basis(2 * np.asarray(xc, float) - 1, self.degree, self.q), one_hot(np.asarray(xk, int), self.levels)])

    def fit_lars(self, B, t, seed):
        from sklearn.linear_model import LassoLarsCV
        if np.std(t) < 1e-12:
            from sklearn.dummy import DummyRegressor
            return DummyRegressor(strategy="constant", constant=float(np.mean(t))).fit(B, t)
        from sklearn.model_selection import KFold
        n = len(t)
        cv = KFold(n_splits=min(5, max(2, n // 5)), shuffle=True, random_state=seed)
        return LassoLarsCV(cv=cv, max_iter=500).fit(B, t)


class BootstrapPCE(_Standardise, _SparsePCE):
    def __init__(self, levels, degree=2, q=0.75, bootstrap=30, seed=0):
        _SparsePCE.__init__(self, levels, degree, q)
        self.bootstrap, self.seed = bootstrap, seed

    def fit(self, xc, xk, y):
        B, t = self.basis(xc, xk), self.fit_y(np.asarray(y, float))
        rng = np.random.default_rng(self.seed)
        self.models = []
        for b in range(self.bootstrap):
            i = rng.integers(0, len(t), len(t))
            self.models.append(self.fit_lars(B[i], t[i], self.seed + b))
        return self

    def predict(self, xc, xk):
        B = self.basis(xc, xk)
        P = np.stack([m.predict(B) for m in self.models])
        return self.back(P.mean(0), P.std(0))


class PCKriging(_Standardise, _SparsePCE):
    def __init__(self, levels, degree=2, q=0.75, evaluation_budget=50, seed=0):
        _SparsePCE.__init__(self, levels, degree, q)
        self.ev, self.seed = evaluation_budget, seed

    def fit(self, xc, xk, y):
        from paper1.mixed_gp import MixedGaussianProcess
        B, t = self.basis(xc, xk), self.fit_y(np.asarray(y, float))
        self.trend = self.fit_lars(B, t, self.seed)
        self.gp = MixedGaussianProcess.fit_factor_budgeted(xc, xk, t - self.trend.predict(B), evaluation_budget=self.ev)
        return self

    def predict(self, xc, xk):
        mu, sd = self.gp.predict(xc, xk, return_std=True)
        return self.back(self.trend.predict(self.basis(xc, xk)) + mu, sd)


class ActiveSVM:
    """RBF SVC on the failure label of the full margin (prior + residual is not used:
    the prior margin, when given, enters as an additional input feature)."""

    def __init__(self, levels, C=10.0, gamma="scale", prior_scale=0.2, seed=0):
        self.levels, self.C, self.gamma, self.prior_scale, self.seed = levels, C, gamma, prior_scale, seed

    def _X(self, xc, xk, prior):
        X = design(xc, xk, self.levels)
        return X if prior is None else np.hstack([X, self.prior_scale * np.asarray(prior, float)[:, None]])

    def fit(self, xc, xk, y_full, prior=None):
        from sklearn.svm import SVC
        lab = (np.asarray(y_full) <= 0).astype(int)
        self.single = None
        if lab.min() == lab.max():
            self.single = int(lab[0])
            return self
        self.model = SVC(C=self.C, gamma=self.gamma, kernel="rbf", class_weight="balanced", random_state=self.seed)
        self.model.fit(self._X(xc, xk, prior), lab)
        return self

    def score(self, xc, xk, prior=None):
        """Signed score with the convention of a margin: negative = predicted failure."""
        if self.single is not None:
            if prior is not None:
                return np.asarray(prior, float)
            return np.full(len(xc), -1.0 if self.single == 1 else 1.0)
        return -self.model.decision_function(self._X(xc, xk, prior))


class GPReference:
    """Per-factor GP of the article (50 likelihood evaluations), for reference in tuning only."""

    def __init__(self, levels, evaluation_budget=50, seed=0):
        self.ev = evaluation_budget

    def fit(self, xc, xk, y):
        from paper1.mixed_gp import MixedGaussianProcess
        self.gp = MixedGaussianProcess.fit_factor_budgeted(xc, xk, np.asarray(y, float), evaluation_budget=self.ev)
        return self

    def predict(self, xc, xk):
        mu, sd = self.gp.predict(xc, xk, return_std=True)
        return np.asarray(mu), np.asarray(sd)
