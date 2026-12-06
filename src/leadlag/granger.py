"""Lagged regressions and Granger-type Wald tests at a sampling step h.

Main test: the textbook Granger regression (Granger 1969) of r^Y_i on (r^X_{i-1}, ..., r^X_{i-p}) and
(r^Y_{i-1}, ..., r^Y_{i-p}), Wald test on the lagged X coefficients, in both directions. The same-period
return r^X_i can be added as a regressor; in the direction opposite to the lead the test then rejects
spuriously, since r^X_i covers part of the previous Y interval.
"""

import numpy as np
import statsmodels.api as sm

from .estimators import previous_tick
from .grids import sampling_grid


def returns_on_grid(t, P, h, t0, t1) -> np.ndarray:
    """Returns over ((i-1)h, ih] from previous-tick prices on the grid t0, t0 + h, ..., t1."""
    return np.diff(previous_tick(t, P, sampling_grid(t0, t1, h)))


def lagged_design(r_target, r_cause, p: int, contemporaneous: bool = False, own_lags: bool = True):
    """Response r_target_i and regressors [r_cause_i?, r_cause_{i-1..i-p}, r_target_{i-1..i-p}?]."""
    n = r_target.size
    cols, names = [], []
    if contemporaneous:
        cols.append(r_cause[p:])
        names.append("cause_0")
    for k in range(1, p + 1):
        cols.append(r_cause[p - k: n - k])
        names.append(f"cause_{k}")
    for k in range(1, p + 1 if own_lags else 1):
        cols.append(r_target[p - k: n - k])
        names.append(f"own_{k}")
    return r_target[p:], np.column_stack(cols), names


def granger_wald(r_target, r_cause, p: int = 5, contemporaneous: bool = False, own_lags: bool = True,
                 lags_tested=None):
    """OLS of r_target on the lagged r_cause (plus the same-period term if contemporaneous) and its own
    lags (if own_lags); Wald test of nullity of the lagged cause coefficients `lags_tested` (default 1..p).

    Returns a dict with the chi-square Wald statistic, its p-value, the coefficients and their names.
    """
    y, Z, names = lagged_design(np.asarray(r_target, float), np.asarray(r_cause, float), p, contemporaneous,
                               own_lags)
    fit = sm.OLS(y, sm.add_constant(Z)).fit()
    tested = list(range(1, p + 1)) if lags_tested is None else list(lags_tested)
    R = np.zeros((len(tested), Z.shape[1] + 1))
    for r, k in enumerate(tested):
        R[r, 1 + names.index(f"cause_{k}")] = 1.0
    w = fit.wald_test(R, scalar=True, use_f=False)
    return {"wald": float(w.statistic), "pvalue": float(w.pvalue), "params": fit.params[1:],
            "names": names, "nobs": int(fit.nobs)}


def granger_both(rX, rY, p: int = 5) -> dict:
    """Lags-only Granger tests with p own lags in both directions, X -> Y and Y -> X."""
    return {"X->Y": granger_wald(rY, rX, p), "Y->X": granger_wald(rX, rY, p)}


def wald_lag1_theory(T: float, h: float, rho: float, theta: float, contemporaneous: bool = False) -> float:
    """Approximate Wald statistic for the coefficient of r^X_{i-1}, 0 < theta < h, regression without own lags.

    With u = theta / h, the statistic is (T / h) rho^2 u^2 / (1 - R^2), with R^2 the population R^2 of the
    regression: R^2 = rho^2 u^2 on r^X_{i-1} alone, R^2 = rho^2 [(1 - u)^2 + u^2] on (r^X_i, r^X_{i-1}).
    """
    u = theta / h
    r2 = rho**2 * ((1 - u) ** 2 + u**2) if contemporaneous else rho**2 * u**2
    return (T / h) * rho**2 * u**2 / (1 - r2)


def cross_correlogram(rX, rY, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Corr(r^X_i, r^Y_{i+j}) for j = -max_lag..max_lag (in model (1): the hat function sampled at integers)."""
    rX, rY = rX - rX.mean(), rY - rY.mean()
    n = rX.size
    js = np.arange(-max_lag, max_lag + 1)
    c = np.array([(rX[: n - j] @ rY[j:]) if j >= 0 else (rX[-j:] @ rY[: n + j]) for j in js])
    return js, c / (n * rX.std() * rY.std())
