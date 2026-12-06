"""Lagged regressions and Granger-type Wald tests at a sampling step h.

The regression of r^Y_i on (r^X_i, r^X_{i-1}, ..., r^X_{i-p}) and (r^Y_{i-1}, ..., r^Y_{i-p}) may include the
same-period return r^X_i; the test is on the lagged X coefficients. Without the same-period term it is
the textbook Granger test (Granger 1969).
"""

import numpy as np
import statsmodels.api as sm

from .estimators import previous_tick
from .grids import sampling_grid


def returns_on_grid(t, P, h, t0, t1) -> np.ndarray:
    """Returns over ((i-1)h, ih] from previous-tick prices on the grid t0, t0 + h, ..., t1."""
    return np.diff(previous_tick(t, P, sampling_grid(t0, t1, h)))


def lagged_design(r_target, r_cause, p: int, contemporaneous: bool = True, own_lags: bool = True):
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


def granger_wald(r_target, r_cause, p: int = 5, contemporaneous: bool = True, own_lags: bool = True,
                 lags_tested=None):
    """OLS of r_target on r_cause (same-period term if contemporaneous) and its own lags (if own_lags).

    contemporaneous=True, own_lags=False is the setting of `wald_lag1_theory`. In the reverse
    direction the same-period term creates a spurious dependence on past returns; the lags-only
    regression (contemporaneous=False) is the standard Granger test.

    Wald test of nullity of the lagged cause coefficients `lags_tested` (default 1..p).
    Returns a dict with the Wald statistic, its p-value (chi-square), the coefficients and names.
    """
    y, Z, names = lagged_design(np.asarray(r_target, float), np.asarray(r_cause, float), p, contemporaneous,
                               own_lags)
    fit = sm.OLS(y, sm.add_constant(Z)).fit()
    tested = list(range(1, p + 1)) if lags_tested is None else list(lags_tested)
    R = np.zeros((len(tested), Z.shape[1] + 1))
    for r, k in enumerate(tested):
        R[r, 1 + names.index(f"cause_{k}")] = 1.0
    w = fit.wald_test(R, scalar=True)
    return {"wald": float(w.statistic), "pvalue": float(w.pvalue), "params": fit.params[1:],
            "names": names, "nobs": int(fit.nobs)}


def granger_both(rX, rY, p: int = 5) -> dict:
    """Granger tests in both directions.

    X -> Y: r^Y on the same-period r^X_i and r^X_{i-1..i-p}, no own lags (setting of `wald_lag1_theory`).
    Y -> X: textbook lags-only regression with own lags; with the same-period term, this direction
    rejects spuriously, since r^Y_i covers part of the previous X interval.
    """
    return {"X->Y": granger_wald(rY, rX, p, contemporaneous=True, own_lags=False),
            "Y->X": granger_wald(rX, rY, p, contemporaneous=False, own_lags=True)}


def wald_lag1_theory(T: float, h: float, rho: float, theta: float) -> float:
    """Approximate Wald statistic for the coefficient of r^X_{i-1} in model (1), 0 < theta < h, regression
    on (r^X_i, r^X_{i-1}) without own lags:

        (T / h) rho^2 (theta / h)^2 / (1 - kappa_h),   kappa_h = rho^2 [(1 - theta/h)^2 + (theta/h)^2].
    """
    u = theta / h
    kappa = rho**2 * ((1 - u) ** 2 + u**2)
    return (T / h) * rho**2 * u**2 / (1 - kappa)


def cross_correlogram(rX, rY, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Corr(r^X_i, r^Y_{i+j}) for j = -max_lag..max_lag (in model (1): the hat function sampled at integers)."""
    rX, rY = rX - rX.mean(), rY - rY.mean()
    n = rX.size
    js = np.arange(-max_lag, max_lag + 1)
    c = np.array([(rX[: n - j] @ rY[j:]) if j >= 0 else (rX[-j:] @ rY[: n + j]) for j in js])
    return js, c / (n * rX.std() * rY.std())
