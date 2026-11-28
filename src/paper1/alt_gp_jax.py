"""Two further Gaussian-process learners, written with JAX (review benchmark, part D).

ICMGP   multi-task GP with an intrinsic coregionalisation model over the
        geological configurations (Bonilla et al. 2008): k = k_SE(x, x') * B[t, t'],
        B = W W^T + diag(kappa), W of rank r; one task per configuration.
DKLGP   deep kernel learning (Wilson et al. 2016): squared-exponential kernel on the
        output of a small multilayer perceptron of the continuous inputs and the
        one-hot categories, trained jointly by the marginal likelihood with weight decay.

Both standardise the target, maximise the (penalised) log marginal likelihood with
Adam from fixed seeded initialisations and expose predict(xc, xk) -> (mean, std),
like the learners of alt_learners.py.
"""

from __future__ import annotations

import numpy as np

import jax
import jax.numpy as jnp
import optax

jax.config.update("jax_enable_x64", True)

from paper1.alt_learners import design


def task_index(xk, levels):
    return np.ravel_multi_index(tuple(np.asarray(xk, int).T), tuple(int(l) for l in levels))


def _se(X, Y, ls):
    d = (X[:, None, :] - Y[None, :, :]) / ls
    return jnp.exp(-0.5 * jnp.sum(d * d, axis=2))


def _nll(K, y):
    n = y.shape[0]
    L = jnp.linalg.cholesky(K)
    a = jax.scipy.linalg.cho_solve((L, True), y)
    return 0.5 * y @ a + jnp.sum(jnp.log(jnp.diag(L))) + 0.5 * n * jnp.log(2 * jnp.pi)


class _Base:
    steps = 400
    lr = 0.05

    def _std(self, y):
        self.m, self.s = float(np.mean(y)), float(np.std(y)) or 1.0
        return (np.asarray(y, float) - self.m) / self.s

    def _optimise(self, loss, inits):
        best = (np.inf, None)
        for p0 in inits:
            opt = optax.adam(self.lr)
            state = opt.init(p0)
            vg = jax.jit(jax.value_and_grad(loss))
            p = p0
            for _ in range(self.steps):
                v, g = vg(p)
                upd, state = opt.update(g, state, p)
                p = optax.apply_updates(p, upd)
            v = float(loss(p))
            if np.isfinite(v) and v < best[0]:
                best = (v, p)
        if best[1] is None:
            raise FloatingPointError("no finite optimum")
        return best[1]


class ICMGP(_Base):
    def __init__(self, levels, rank=1, restarts=3, seed=0):
        self.levels, self.rank, self.restarts, self.seed = levels, rank, restarts, seed

    def _K(self, p, X, T, X2=None, T2=None):
        ls = jnp.exp(p["log_ls"])
        B = p["W"] @ p["W"].T + jnp.diag(jnp.exp(p["log_kappa"]))
        if X2 is None:
            return _se(X, X, ls) * B[T][:, T]
        return _se(X, X2, ls) * B[T][:, T2]

    def fit(self, xc, xk, y):
        X = jnp.asarray(xc, float)
        T = jnp.asarray(task_index(xk, self.levels))
        t = jnp.asarray(self._std(y))
        nt = int(np.prod(self.levels))
        d = X.shape[1]

        def loss(p):
            K = self._K(p, X, T) + (jnp.exp(p["log_noise"]) + 1e-6) * jnp.eye(X.shape[0])
            prior = 0.5 * jnp.sum((p["log_ls"] - jnp.log(0.5)) ** 2)   # weak log-normal prior on lengthscales
            return _nll(K, t) + prior

        rng = np.random.default_rng(self.seed)
        inits = [{"log_ls": jnp.full(d, np.log(0.5)) + 0.2 * rng.standard_normal(d),
                  "W": jnp.asarray(0.7 + 0.1 * rng.standard_normal((nt, self.rank))),
                  "log_kappa": jnp.full(nt, np.log(0.3)),
                  "log_noise": jnp.asarray(np.log(1e-3))} for _ in range(self.restarts)]
        self.p = self._optimise(loss, inits)
        self.X, self.T, self.t = X, T, t
        K = self._K(self.p, X, T) + (jnp.exp(self.p["log_noise"]) + 1e-6) * jnp.eye(X.shape[0])
        self.L = jnp.linalg.cholesky(K)
        self.a = jax.scipy.linalg.cho_solve((self.L, True), t)
        return self

    def predict(self, xc, xk):
        Xq = jnp.asarray(xc, float)
        Tq = jnp.asarray(task_index(xk, self.levels))
        Ks = self._K(self.p, Xq, Tq, self.X, self.T)
        mu = Ks @ self.a
        v = jax.scipy.linalg.solve_triangular(self.L, Ks.T, lower=True)
        B = self.p["W"] @ self.p["W"].T + jnp.diag(jnp.exp(self.p["log_kappa"]))
        var = jnp.maximum(jnp.diag(B)[Tq] - jnp.sum(v * v, axis=0), 1e-10)
        return np.asarray(mu) * self.s + self.m, np.sqrt(np.asarray(var)) * self.s


class DKLGP(_Base):
    steps = 500
    lr = 0.01

    def __init__(self, levels, hidden=32, features=2, weight_decay=1e-2, seed=0):
        self.levels, self.hidden, self.features, self.wd, self.seed = levels, hidden, features, weight_decay, seed

    @staticmethod
    def _net(p, X):
        h = jnp.tanh(X @ p["W1"] + p["b1"])
        h = jnp.tanh(h @ p["W2"] + p["b2"])
        return h @ p["W3"] + p["b3"]

    def _K(self, p, A, B=None):
        FA = self._net(p, A)
        FB = FA if B is None else self._net(p, B)
        return jnp.exp(p["log_s2"]) * _se(FA, FB, jnp.exp(p["log_ls"]))

    def fit(self, xc, xk, y):
        X = jnp.asarray(design(xc, xk, self.levels), float)
        t = jnp.asarray(self._std(y))
        d, h, f = X.shape[1], self.hidden, self.features
        rng = np.random.default_rng(self.seed)
        g = lambda a, b: jnp.asarray(rng.standard_normal((a, b)) / np.sqrt(a))
        p0 = {"W1": g(d, h), "b1": jnp.zeros(h), "W2": g(h, h), "b2": jnp.zeros(h), "W3": g(h, f), "b3": jnp.zeros(f),
              "log_ls": jnp.zeros(f), "log_s2": jnp.asarray(0.0), "log_noise": jnp.asarray(np.log(1e-3))}

        def loss(p):
            K = self._K(p, X) + (jnp.exp(p["log_noise"]) + 1e-6) * jnp.eye(X.shape[0])
            l2 = sum(jnp.sum(p[k] ** 2) for k in ("W1", "W2", "W3"))
            return _nll(K, t) + self.wd * l2

        self.p = self._optimise(loss, [p0])
        self.X, self.t = X, t
        K = self._K(self.p, X) + (jnp.exp(self.p["log_noise"]) + 1e-6) * jnp.eye(X.shape[0])
        self.L = jnp.linalg.cholesky(K)
        self.a = jax.scipy.linalg.cho_solve((self.L, True), t)
        return self

    def predict(self, xc, xk):
        Xq = jnp.asarray(design(xc, xk, self.levels), float)
        Ks = self._K(self.p, Xq, self.X)
        mu = Ks @ self.a
        v = jax.scipy.linalg.solve_triangular(self.L, Ks.T, lower=True)
        var = jnp.maximum(jnp.exp(self.p["log_s2"]) - jnp.sum(v * v, axis=0), 1e-10)
        return np.asarray(mu) * self.s + self.m, np.sqrt(np.asarray(var)) * self.s
