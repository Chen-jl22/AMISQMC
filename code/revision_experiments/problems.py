from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


Array = np.ndarray


@dataclass(frozen=True)
class MixGaussianProblem:
    d: int
    target_pdf: Callable[[Array], Array]
    integrand: Callable[[Array], Array]
    h: Callable[[Array], Array]
    initial_theta: Array
    truth: Array


def make_mixgaussian_problem(d: int) -> MixGaussianProblem:
    """A simple Gaussian-mixture target with analytic truth.

    Target: 0.3 * N(m1, I) + 0.7 * N(m2, I)
    where m1 = 0, m2 = 1 * e1.

    Integrand: f(x) = x1 (scalar). Truth = E[x1] = 0.7.

    h(x): returns concatenated (x, outer(x,x)) so AMIS adapts mean/cov.
    """

    w1, w2 = 0.3, 0.7
    mean1 = np.zeros(d)
    mean2 = np.zeros(d)
    mean2[0] = 1.0
    cov = np.eye(d)
    inv_cov = np.eye(d)
    log_det = 0.0
    norm_const = (2 * np.pi) ** (-d / 2) * np.exp(-0.5 * log_det)

    def _log_gauss(x: Array, mean: Array) -> Array:
        dx = x - mean
        quad = np.einsum("...i,ij,...j->...", dx, inv_cov, dx)
        return np.log(norm_const) - 0.5 * quad

    def target_pdf(x: Array) -> Array:
        x = np.atleast_2d(x)
        logp1 = _log_gauss(x, mean1)
        logp2 = _log_gauss(x, mean2)
        a = np.log(w1) + logp1
        b = np.log(w2) + logp2
        m = np.maximum(a, b)
        return np.exp(m) * (np.exp(a - m) + np.exp(b - m))

    integrand = lambda x: np.atleast_2d(x)[:, 0]
    h = lambda x: np.hstack(
        (
            np.atleast_2d(x),
            np.array([np.outer(xi, xi) for xi in np.atleast_2d(x)]).reshape((-1, d**2)),
        )
    )

    initial_theta = np.hstack((np.zeros(d), np.eye(d).reshape(d**2)))
    truth = np.array(0.7)

    return MixGaussianProblem(
        d=d,
        target_pdf=target_pdf,
        integrand=integrand,
        h=h,
        initial_theta=initial_theta,
        truth=truth,
    )


@dataclass(frozen=True)
class BLRProblem:
    X: Array
    y: Array
    d: int
    logtarget: Callable[[Array], Array]
    h: Callable[[Array], Array]
    initial_theta: Array


def load_blr_pima(csv_path: str | Path, *, n_rows: int | None = None) -> tuple[Array, Array]:
    data = np.loadtxt(str(csv_path), delimiter=",")
    if n_rows is not None:
        n = int(n_rows)
        if n <= 0:
            raise ValueError("n_rows must be positive")
        data = data[:n]
    X = data[:, :-1]
    y = data[:, -1].astype(int)
    return X, y


def _sigmoid(t: Array) -> Array:
    # stable sigmoid
    out = np.empty_like(t, dtype=float)
    pos = t >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-t[pos]))
    exp_t = np.exp(t[~pos])
    out[~pos] = exp_t / (1.0 + exp_t)
    return out


def make_blr_problem_pima(csv_path: str | Path, *, n_rows: int | None = None) -> BLRProblem:
    X, y = load_blr_pima(csv_path, n_rows=n_rows)
    n, d = X.shape

    def logprior(z: Array) -> Array:
        z = np.atleast_2d(z)
        return -0.5 * np.sum(z * z, axis=1)

    def loglik(z: Array) -> Array:
        z = np.atleast_2d(z)
        t = X @ z.T  # (n, m)
        # log(sigmoid(t)) = -logaddexp(0, -t)
        # log(1-sigmoid(t)) = -logaddexp(0, t)
        log_sig = -np.logaddexp(0.0, -t)
        log_one_minus = -np.logaddexp(0.0, t)
        y_col = y.reshape(-1, 1)
        ll = (y_col * log_sig + (1 - y_col) * log_one_minus).sum(axis=0)
        return ll

    logtarget = lambda z: logprior(z) + loglik(z)

    h = lambda x: np.hstack(
        (
            np.atleast_2d(x),
            np.array([np.outer(xi, xi) for xi in np.atleast_2d(x)]).reshape((-1, d**2)),
        )
    )

    initial_theta = np.hstack((np.zeros(d), np.eye(d).reshape(d**2)))

    return BLRProblem(X=X, y=y, d=d, logtarget=logtarget, h=h, initial_theta=initial_theta)


def blr_integrand_posterior_mean(samples: Array) -> Array:
    return np.atleast_2d(samples)


def blr_integrand_predictive(X_new: Array):
    X_new = np.asarray(X_new)

    def _f(samples: Array) -> Array:
        z = np.atleast_2d(samples)
        probs = _sigmoid(X_new @ z.T).T  # (m, n_new)
        return probs

    return _f
