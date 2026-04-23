from __future__ import annotations

from dataclasses import dataclass

import numpy as np


Array = np.ndarray


def rmse(estimates: Array, truth: Array) -> float:
    est = np.asarray(estimates)
    tr = np.asarray(truth)
    diff = est - tr
    return float(np.sqrt(np.mean(diff * diff)))


def l2_rmse(vectors: Array, truth: Array) -> float:
    vec = np.asarray(vectors)
    tr = np.asarray(truth)
    diff = vec - tr
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))


@dataclass(frozen=True)
class LogLogRegression:
    slope: float
    intercept: float
    slope_se: float


def loglog_regression(x: Array, y: Array) -> LogLogRegression:
    """Regress log(y) on log(x) with OLS; returns slope and its standard error."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("x and y must have same shape")
    if x.size < 3:
        raise ValueError("need at least 3 points for SE")
    if np.any(x <= 0) or np.any(y <= 0):
        raise ValueError("x and y must be positive for log-log regression")

    X = np.log(x)
    Y = np.log(y)
    Xc = X - X.mean()
    Sxx = float(np.sum(Xc * Xc))
    if Sxx == 0.0:
        raise ValueError("degenerate x for regression")
    slope = float(np.sum(Xc * (Y - Y.mean())) / Sxx)
    intercept = float(Y.mean() - slope * X.mean())

    Yhat = intercept + slope * X
    resid = Y - Yhat
    s2 = float(np.sum(resid * resid) / (x.size - 2))
    slope_se = float(np.sqrt(s2 / Sxx))

    return LogLogRegression(slope=slope, intercept=intercept, slope_se=slope_se)
