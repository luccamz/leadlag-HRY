"""Significance of the lead-lag contrast.

Two different questions, two different nulls:
- Is there a peak at all? Null "no link" (rho = 0): circularly shift the Y clock, which keeps every
  property of Y but breaks its alignment with X (`peak_pvalue`).
- Is the lag non-zero? Null "linked, zero lag": across windows, test the mean of theta_hat
  (`lag_nonzero_windows`); in a single window, simulate model (1) with theta = 0 on the real
  timestamps (`lag_nonzero_bootstrap`).
"""

import numpy as np
from scipy import stats
import statsmodels.api as sm

from .estimators import contrast_hy, hayashi_yoshida
from .sim import ModelParams, given, simulate_pair


def circular_shift(t, P, tau: float, t0: float, t1: float):
    """Move the clock of (t, P) by tau modulo the window [t0, t1); prices are rebuilt from increments.

    The increment ending at each time is kept with its time; times are wrapped and re-sorted, and the
    price path is the cumulative sum of the increments in the new order.
    """
    t, P = np.asarray(t, float), np.asarray(P, float)
    d = np.diff(P)
    L = t1 - t0
    tt = t0 + np.mod(t[1:] - t0 + tau, L)
    o = np.argsort(tt, kind="stable")
    return np.concatenate(([t0], tt[o])), P[0] + np.concatenate(([0.0], np.cumsum(d[o])))


def peak_pvalue(t_X, X, t_Y, Y, lags, t0, t1, min_shift: float = 60.0, tick=None):
    """P-value of max|U_n| under the null of no link, from all circular shifts of Y spaced min_shift apart.

    Returns (p_value, observed max|U|, array of shifted maxima). The smallest attainable p-value is
    1 / (number of shifts + 1). tick as in `contrast_hy`.
    """
    obs = np.max(np.abs(contrast_hy(t_X, X, t_Y, Y, lags, tick)))
    taus = np.arange(min_shift, (t1 - t0) - min_shift + 1e-9, min_shift)
    null = np.empty(taus.size)
    for k, tau in enumerate(taus):
        sY, Ys = circular_shift(t_Y, Y, tau, t0, t1)
        null[k] = np.max(np.abs(contrast_hy(t_X, X, sY, Ys, lags, tick)))
    return (1 + np.sum(null >= obs)) / (1 + null.size), obs, null


def lag_nonzero_windows(theta_hats, hac_lags: int | None = None):
    """Test of mean(theta_hat) = 0 across windows.

    HAC (Newey-West) t-test of the mean, robust to autocorrelation between neighbouring windows, and a
    two-sided sign test (robust to the rounding of theta_hat to the timestamp resolution; it assumes
    independent windows). The t-test is NaN for fewer than 10 windows or a (near-)constant series.
    """
    x = np.asarray(theta_hats, float)
    n = x.size
    L = int(np.floor(4 * (n / 100) ** (2 / 9))) if hac_lags is None else hac_lags
    se, t, pt = np.nan, np.nan, np.nan
    if n >= 10 and x.std() > 1e-12:
        fit = sm.OLS(x, np.ones(n)).fit(cov_type="HAC", cov_kwds={"maxlags": L})
        se, t, pt = float(fit.bse[0]), float(fit.tvalues[0]), float(fit.pvalues[0])
    nz = x[x != 0]
    sign_p = stats.binomtest(int(np.sum(nz > 0)), nz.size, 0.5).pvalue if nz.size else 1.0
    return {"mean": float(x.mean()) if n else np.nan, "se_hac": se, "t": t, "pvalue_t": pt,
            "pvalue_sign": float(sign_p), "n": n, "hac_lags": L}


def lag_nonzero_bootstrap(t_X, X, t_Y, Y, lags, n_sim: int = 200, seed=0, tick=None):
    """P-value of D = max|U| - |U(0)| under model (1) with theta = 0, simulated on the real timestamps.

    sigma1, sigma2 are calibrated by realised variance on the observation times and rho by
    Hayashi-Yoshida. Requires 0 in `lags`. tick as in `contrast_hy`.
    """
    lags = np.asarray(lags, float)
    i0 = int(np.argmin(np.abs(lags)))

    def stat(tx, x, ty, y):
        U = np.abs(contrast_hy(tx, x, ty, y, lags, tick))
        return U.max() - U[i0]

    T = max(t_X[-1], t_Y[-1]) - min(t_X[0], t_Y[0])
    s1 = np.sqrt(np.sum(np.diff(X) ** 2) / T)
    s2 = np.sqrt(np.sum(np.diff(Y) ** 2) / T)
    rho = float(np.clip(hayashi_yoshida(t_X, X, t_Y, Y) / (s1 * s2 * T), -0.99, 0.99))
    p = ModelParams(s1, s2, rho, 0.0, T)
    obs = stat(t_X, X, t_Y, Y)
    rng = np.random.default_rng(seed)
    null = np.array([stat(*sum(simulate_pair(p, given(t_X, t_Y), seed=rng.integers(2**63)), ()))
                     for _ in range(n_sim)])
    return (1 + np.sum(null >= obs)) / (1 + n_sim), obs, null
