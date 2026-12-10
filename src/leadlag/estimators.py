"""Covariation estimators and lead-lag contrasts (Hayashi and Yoshida 2005; Hoffmann, Rosenbaum and
Yoshida 2013).

All functions take observation times and prices as arrays, (t_X, X) and (t_Y, Y), with increasing
times, and return numbers. Simulated and real data go through the same functions.
"""

import numba
import numpy as np

from .grids import sampling_grid


# ---------------------------------------------------------------------------------------------
# Resampling
# ---------------------------------------------------------------------------------------------

def previous_tick(times, values, grid) -> np.ndarray:
    """Last value observed at or before each grid time (first value before the first observation)."""
    idx = np.searchsorted(times, grid, side="right") - 1
    return np.asarray(values)[np.clip(idx, 0, None)]


def _on_grid(t_X, X, t_Y, Y, h, t0=None, t1=None):
    t0 = max(t_X[0], t_Y[0]) if t0 is None else t0
    t1 = min(t_X[-1], t_Y[-1]) if t1 is None else t1
    g = sampling_grid(t0, t1, h)
    return np.diff(previous_tick(t_X, X, g)), np.diff(previous_tick(t_Y, Y, g))


# ---------------------------------------------------------------------------------------------
# Realised covariance and previous-tick versions
# ---------------------------------------------------------------------------------------------

def realised_cov(t_X, X, t_Y, Y, h, t0=None, t1=None) -> float:
    """RC_h = sum_i (X_{ih} - X_{(i-1)h})(Y_{ih} - Y_{(i-1)h}), prices taken by previous tick."""
    dX, dY = _on_grid(t_X, X, t_Y, Y, h, t0, t1)
    return float(dX @ dY)


def realised_var(t, P, h, t0=None, t1=None) -> float:
    """RV_h = sum_i (P_{ih} - P_{(i-1)h})^2, prices taken by previous tick."""
    t0 = t[0] if t0 is None else t0
    t1 = t[-1] if t1 is None else t1
    d = np.diff(previous_tick(t, P, sampling_grid(t0, t1, h)))
    return float(d @ d)


def realised_corr(t_X, X, t_Y, Y, h, t0=None, t1=None) -> float:
    """RC_h / sqrt(RV_h(X) RV_h(Y)) on a common previous-tick grid."""
    dX, dY = _on_grid(t_X, X, t_Y, Y, h, t0, t1)
    return float(dX @ dY / np.sqrt((dX @ dX) * (dY @ dY)))


# ---------------------------------------------------------------------------------------------
# Hayashi-Yoshida and the shifted contrast
# ---------------------------------------------------------------------------------------------

def hayashi_yoshida(t_X, X, t_Y, Y) -> float:
    """HY = sum_{I, J} X(I) Y(J) 1{I and J overlap}, intervals I = (s_{i-1}, s_i], J = (u_{j-1}, u_j].

    Linear form: for each I, the Y intervals that overlap I are consecutive, j = a..b, so their
    increments sum to the single increment Y(u_b) - Y(u_{a-1}). a and b come from binary search.
    """
    t_X, t_Y = np.asarray(t_X, float), np.asarray(t_Y, float)
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    s_left, s_right = t_X[:-1], t_X[1:]
    m = t_Y.size - 1
    a = np.maximum(np.searchsorted(t_Y, s_left, side="right"), 1)   # first j with u_j > s_{i-1}
    b = np.minimum(np.searchsorted(t_Y, s_right, side="left"), m)   # last j with u_{j-1} < s_i
    ok = a <= b
    dX = np.diff(X)
    return float(dX[ok] @ (Y[b[ok]] - Y[a[ok] - 1]))


def _on_clock(t_X, t_Y, lags, tick):
    """Times and lags as float arrays; with a tick, as integer counts of tick (exact in float64)."""
    as_f = lambda a: np.ascontiguousarray(a, dtype=float)
    if tick is None:
        return as_f(t_X), as_f(t_Y), as_f(lags)
    return tuple(np.round(as_f(a) / tick) for a in (t_X, t_Y, lags))


def contrast_hy(t_X, X, t_Y, Y, lags, tick=None) -> np.ndarray:
    """Shifted Hayashi-Yoshida contrast U_n(vartheta) for each candidate lag (Hoffmann et al. 2013).

    U_n(vartheta) = sum_{I, J} X(I) Y(J) 1{I and (J - vartheta) overlap}: the Y clock is moved back
    by vartheta. Its mean is maximal at vartheta = theta.

    tick: resolution of the timestamps (e.g. 1e-6 for microseconds). Times and lags are then compared as
    integer counts of tick, so that interval ends that touch after the shift are not counted as an
    overlap. In float seconds, t_Y - vartheta can fall just below an equal t_X.
    """
    t_X, t_Y, lags = _on_clock(t_X, t_Y, lags, tick)
    as_f = lambda a: np.ascontiguousarray(a, dtype=float)
    return _contrast_hy(t_X, as_f(X), t_Y, as_f(Y), lags, np.ones(len(t_X) - 1, np.bool_))


def contrast_hy_split(t_X, X, t_Y, Y, lags, keep, tick=None) -> np.ndarray:
    """U_n(vartheta) restricted to the X intervals I_i with keep[i] True (one flag per X interval).

    The parts for keep and ~keep add up to contrast_hy. tick as in contrast_hy.
    """
    t_X, t_Y, lags = _on_clock(t_X, t_Y, lags, tick)
    as_f = lambda a: np.ascontiguousarray(a, dtype=float)
    return _contrast_hy(t_X, as_f(X), t_Y, as_f(Y), lags, np.ascontiguousarray(keep, np.bool_))


@numba.njit(cache=True)
def _hy_shifted(t_X, X, t_Y, Y, lag, keep):
    # Same sum as `hayashi_yoshida` with t_Y - lag; the searchsorted indices a, b only increase with
    # the X interval, so one merge pass over both clocks finds them.
    m = t_Y.size - 1
    a = b = 0
    total = 0.0
    for i in range(t_X.size - 1):
        while a <= m and t_Y[a] - lag <= t_X[i]:
            a += 1
        while b <= m and t_Y[b] - lag < t_X[i + 1]:
            b += 1
        lo, hi = max(a, 1), min(b, m)
        if lo <= hi and keep[i]:
            total += (X[i + 1] - X[i]) * (Y[hi] - Y[lo - 1])
    return total


@numba.njit(parallel=True, cache=True)
def _contrast_hy(t_X, X, t_Y, Y, lags, keep):
    out = np.empty(lags.size)
    for k in numba.prange(lags.size):
        out[k] = _hy_shifted(t_X, X, t_Y, Y, lags[k], keep)
    return out



def expected_contrast_hy(t_X, t_Y, theta: float, lags) -> np.ndarray:
    """E[U_n(vartheta)] / (rho sigma1 sigma2) given the observation times, in model (1) with lag theta
    (Hoffmann et al. 2013): sum over pairs (I, J) with I and J - vartheta overlapping of |I and (J - theta)|.
    """
    as_f = lambda a: np.ascontiguousarray(a, dtype=float)
    return _expected_contrast_hy(as_f(t_X), as_f(t_Y), float(theta), as_f(lags))


@numba.njit(parallel=True, cache=True)
def _expected_contrast_hy(t_X, t_Y, theta, lags):
    m = t_Y.size - 1
    out = np.zeros(lags.size)
    for k in numba.prange(lags.size):
        lag = lags[k]
        a = b = 0
        total = 0.0
        for i in range(t_X.size - 1):
            while a <= m and t_Y[a] - lag <= t_X[i]:
                a += 1
            while b <= m and t_Y[b] - lag < t_X[i + 1]:
                b += 1
            for j in range(max(a, 1), min(b, m) + 1):
                ov = min(t_X[i + 1], t_Y[j] - theta) - max(t_X[i], t_Y[j - 1] - theta)
                if ov > 0:
                    total += ov
        out[k] = total
    return out

def contrast_hy_bruteforce(t_X, X, t_Y, Y, lag, tick=None) -> float:
    """Double sum over all pairs (I, J); quadratic cost, used to check `contrast_hy`. tick as in contrast_hy."""
    t_X, t_Y, lag = _on_clock(t_X, t_Y, lag, tick)
    t_Y = t_Y - lag
    dX, dY = np.diff(X), np.diff(Y)
    total = 0.0
    for i in range(dX.size):
        for j in range(dY.size):
            if t_X[i] < t_Y[j + 1] and t_Y[j] < t_X[i + 1]:
                total += dX[i] * dY[j]
    return total


# ---------------------------------------------------------------------------------------------
# Synchronous contrast
# ---------------------------------------------------------------------------------------------

def contrast_sync(dX, dY, ks) -> np.ndarray:
    """U_n(k Delta) = sum_i dX_i dY_{i+k}, over the indices where both increments exist."""
    dX, dY = np.asarray(dX, float), np.asarray(dY, float)
    n = dX.size
    if np.max(np.abs(ks)) >= n:
        raise ValueError("|k| must be smaller than the number of increments")
    out = np.empty(len(ks))
    for j, k in enumerate(ks):
        out[j] = dX[: n - k] @ dY[k:] if k >= 0 else dX[-k:] @ dY[: n + k]
    return out


# ---------------------------------------------------------------------------------------------
# Lag estimators
# ---------------------------------------------------------------------------------------------

def argmax_lag(lags, U, rtol: float = 1e-12) -> float:
    """theta_hat = argmax |U| over the lag grid.

    When |U| reaches its maximum on several consecutive lags (the asynchronous contrast is piecewise
    constant in vartheta), returns the midpoint of that run of lags.
    """
    lags, a = np.asarray(lags, float), np.abs(np.asarray(U, float))
    k = int(np.argmax(a))
    top = a >= a[k] * (1 - rtol)
    lo, hi = k, k
    while lo > 0 and top[lo - 1]:
        lo -= 1
    while hi < a.size - 1 and top[hi + 1]:
        hi += 1
    return 0.5 * (lags[lo] + lags[hi])


def interpolate_lag(lags, U) -> float:
    """Interpolated estimator: theta_tilde = l_k + Delta * U(l_{k+1}) / (U(l_k) + U(l_{k+1})).

    l_k, l_{k+1} are the argmax of |U| and its larger neighbour, so that theta lies between them under
    the hat shape of E[U]; Delta = l_{k+1} - l_k. Assumes a locally uniform lag grid.
    """
    lags, U = np.asarray(lags, float), np.asarray(U, float)
    k = int(np.argmax(np.abs(U)))
    if k == 0 or (k < U.size - 1 and abs(U[k + 1]) >= abs(U[k - 1])):
        left, right = k, k + 1
    else:
        left, right = k - 1, k
    if right >= U.size:
        return float(lags[k])
    return float(lags[left] + (lags[right] - lags[left]) * U[right] / (U[left] + U[right]))


# ---------------------------------------------------------------------------------------------
# Pre-averaging
# ---------------------------------------------------------------------------------------------

def pre_average(t, P, k: int):
    """Averages of k consecutive observations over non-overlapping blocks, stamped at the mean time of each block.

    Simplest pre-averaging (uniform weights): i.i.d. noise variance is divided by k, at the cost of a
    time resolution of k observations. The block average estimates the price near the block's mean
    time, so stamping there avoids a lag bias between assets with different intensities.
    A last incomplete block is dropped.
    """
    t, P = np.asarray(t, float), np.asarray(P, float)
    m = (P.size // k) * k
    return t[:m].reshape(-1, k).mean(axis=1), P[:m].reshape(-1, k).mean(axis=1)
