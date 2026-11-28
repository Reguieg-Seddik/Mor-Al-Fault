"""Alternative acquisition criteria for the per-factor GP (review benchmark, part D).

All work on the full margin m(x) = prior(x) + GP residual mean and the GP posterior
covariance C over the remaining candidates; reactivation is m <= 0.

  eff     expected feasibility function of Bichon et al. (2008), eps = 2 sigma; the
          batch is the top scores, as for U in the article
  u_kb    U with a kriging-believer batch: after each pick, the pick is added with its
          predicted value, which leaves the mean unchanged and reduces the covariance
  sur     stepwise uncertainty reduction (Bect et al. 2012; Chevalier et al. 2014):
          the next run minimises the expected integrated misclassification
          uncertainty sum_i p_i (1 - p_i) over the candidates after that run
          (Gauss-Hermite over its outcome); batch by kriging believer
  eig     expected information gain: as sur with the binary entropy of the
          reactivation state as uncertainty, i.e. the run with the largest expected
          reduction of the total entropy of the candidate states; batch by kriging believer
A pointwise entropy criterion (entropy of the state at the candidate itself) ranks
candidates exactly as U does, which is why eig is the integrated (global) version.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def eff_score(mean, std):
    s = np.maximum(np.asarray(std, float), 1e-12)
    m = np.asarray(mean, float)
    e = 2.0 * s
    z, zl, zu = -m / s, (-e - m) / s, (e - m) / s
    return (m * (2 * norm.cdf(z) - norm.cdf(zl) - norm.cdf(zu))
            - s * (2 * norm.pdf(z) - norm.pdf(zl) - norm.pdf(zu))
            + e * (norm.cdf(zu) - norm.cdf(zl)))


def _loss(p, kind):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    if kind == "sur":
        return p * (1 - p)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def greedy_batch(mean, cov, noise_var, take, kind, nodes=5):
    """mean: full margin over candidates; cov: posterior covariance (n x n)."""
    mean = np.asarray(mean, float)
    C = np.array(cov, float)
    chosen = []
    gh_x, gh_w = np.polynomial.hermite.hermgauss(nodes)
    z, w = np.sqrt(2.0) * gh_x, gh_w / np.sqrt(np.pi)
    for _ in range(take):
        var = np.maximum(np.diag(C), 1e-12)
        if kind == "u_kb":
            score = np.abs(mean) / np.sqrt(var)
        else:
            den = var + noise_var                                  # (n,) candidate j
            upd_var = np.maximum(var[:, None] - C ** 2 / den[None, :], 1e-12)   # [i, j]
            innov = C / np.sqrt(den)[None, :]                      # [i, j]
            score = np.zeros(len(mean))
            for zk, wk in zip(z, w):
                p = norm.cdf(-(mean[:, None] + innov * zk) / np.sqrt(upd_var))
                score += wk * _loss(p, kind).sum(axis=0)
        score[chosen] = np.inf
        j = int(np.lexsort((np.arange(len(mean)), score))[0])
        chosen.append(j)
        cj = C[:, j].copy()
        C = C - np.outer(cj, cj) / (C[j, j] + noise_var)          # kriging believer: mean unchanged
    return chosen
