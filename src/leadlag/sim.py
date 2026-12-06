"""Exact simulation of the lead-lag model and of its observation schemes.

Model of Hoffmann, Rosenbaum and Yoshida (2013) with constant volatilities:

    X_t = X_0 + sigma1 * W1_t,      Y_t = Y_0 + sigma2 * W2_{t - theta},      d<W1, W2>_t = rho dt.

theta > 0 means that X leads and Y lags by theta seconds.

The Brownian motions are drawn only at the times where they are needed, i.e. on the union
{t_X} U {t_Y - theta}, from their exact Gaussian increments. There is no discretisation step,
any observation grid works, and theta does not need to lie on a grid.
Writing W2 = rho * W1 + sqrt(1 - rho^2) * B with B independent of W1, it is enough to draw W1 and B.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ModelParams:
    """Parameters of model (1). Times in seconds, volatilities per sqrt(second)."""

    sigma1: float
    sigma2: float
    rho: float
    theta: float
    T: float


def daily_vol_to_sigma(daily_vol: float, T: float) -> float:
    """Volatility per sqrt(second) such that sigma^2 * T equals daily_vol^2."""
    return daily_vol / np.sqrt(T)


# ---------------------------------------------------------------------------------------------
# Observation schemes: functions (T, rng) -> (t_X, t_Y)
# ---------------------------------------------------------------------------------------------

def regular(n: int):
    """Synchronous regular sampling t_i = i * T / n, i = 0..n ."""
    def scheme(T, rng):
        t = np.arange(n + 1) * (T / n)
        return t, t.copy()
    return scheme


def poisson_times(T: float, lam: float, rng) -> np.ndarray:
    """Times 0 = s_0 < s_1 < ... < T of a Poisson process of intensity lam on [0, T]."""
    k = rng.poisson(lam * T)
    return np.concatenate(([0.0], np.sort(rng.uniform(0.0, T, k))))


def poisson(lam1: float, lam2: float):
    """Independent Poisson observation times of intensities lam1 (X) and lam2 (Y) ."""
    def scheme(T, rng):
        return poisson_times(T, lam1, rng), poisson_times(T, lam2, rng)
    return scheme


def given(t_X, t_Y):
    """Observation times fixed in advance, e.g. the timestamps of real data."""
    t_X, t_Y = np.asarray(t_X, float), np.asarray(t_Y, float)
    def scheme(T, rng):
        return t_X, t_Y
    return scheme


# ---------------------------------------------------------------------------------------------
# Brownian motion on arbitrary times
# ---------------------------------------------------------------------------------------------

def brownian_on_times(times, rng, n_paths: int = 1) -> np.ndarray:
    """Values of independent standard Brownian motions at sorted times.

    The first time is the origin (value 0); increments over consecutive times are exact
    N(0, dt) variables. Returns an array of shape (n_paths, len(times)).
    """
    times = np.asarray(times, float)
    dt = np.diff(times)
    if np.any(dt < 0):
        raise ValueError("times must be sorted")
    z = rng.standard_normal((n_paths, dt.size)) * np.sqrt(dt)
    return np.concatenate((np.zeros((n_paths, 1)), np.cumsum(z, axis=1)), axis=1)


def _union(t_X, t_Y, theta):
    """Sorted union of t_X and t_Y - theta, with the positions of each set in it."""
    u, inv = np.unique(np.concatenate((t_X, t_Y - theta)), return_inverse=True)
    return u, inv[: t_X.size], inv[t_X.size:]


def simulate_pair(params: ModelParams, scheme, seed=None, x0: float = 0.0, y0: float = 0.0,
                  vol=None):
    """Simulate model (1) observed with `scheme`. Returns (t_X, X), (t_Y, Y).

    vol: optional common stochastic volatility, a function (union_times, rng) -> (I1, I2) giving the
    paths of int sqrt(v) dW1 and int sqrt(v) dB on the union times (see `heston_vol`). Without it,
    volatility is constant (sigma1, sigma2).
    """
    rng = np.random.default_rng(seed)
    t_X, t_Y = scheme(params.T, rng)
    u, iX, iY = _union(t_X, t_Y, params.theta)
    if vol is None:
        W1, B = brownian_on_times(u, rng, 2)
    else:
        W1, B = vol(u, rng)
    W2 = params.rho * W1 + np.sqrt(1.0 - params.rho**2) * B
    X = x0 + params.sigma1 * (W1[iX] - W1[iX[0]])
    Y = y0 + params.sigma2 * (W2[iY] - W2[iY[0]])
    return (t_X, X), (t_Y, Y)


# ---------------------------------------------------------------------------------------------
# Variants
# ---------------------------------------------------------------------------------------------

def heston_vol(kappa: float, xi: float, rho_v: float = 0.0, v0: float = 1.0, vbar: float = 1.0,
               dt_fine: float = 1.0):
    """Common Heston variance factor v, shared by both assets (Y sees v at time t - theta).

        dv_t = kappa (vbar - v_t) dt + xi sqrt(v_t) dZ_t,      d<Z, W1>_t = rho_v dt (leverage).

    v follows a full-truncation Euler scheme on the merged grid (observation times U regular grid of
    step dt_fine), so steps never exceed dt_fine. Given v (piecewise constant on that grid), every
    integral is drawn exactly from Gaussian increments: W1 = rho_v Z + sqrt(1 - rho_v^2) W_perp, and
    int sqrt(v) dW1, int sqrt(v) dB are cumulated step by step. vbar = v0 = 1 keeps sigma1, sigma2 as
    average volatilities.
    """
    def vol(u, rng):
        g = u[0] + dt_fine * np.arange(int(np.ceil((u[-1] - u[0]) / dt_fine)) + 1)
        m, inv = np.unique(np.concatenate((u, g)), return_inverse=True)
        dt = np.diff(m)
        dZ, dWp, dB = rng.standard_normal((3, dt.size)) * np.sqrt(dt)
        v = np.empty(m.size)
        v[0] = v0
        for k in range(dt.size):
            vp = max(v[k], 0.0)
            v[k + 1] = v[k] + kappa * (vbar - vp) * dt[k] + xi * np.sqrt(vp) * dZ[k]
        sv = np.sqrt(np.maximum(v[:-1], 0.0))
        dW1 = rho_v * dZ + np.sqrt(1.0 - rho_v**2) * dWp
        I1 = np.concatenate(([0.0], np.cumsum(sv * dW1)))
        IB = np.concatenate(([0.0], np.cumsum(sv * dB)))
        iu = inv[: u.size]
        return I1[iu], IB[iu]
    return vol


def add_noise(prices, sigma_eps: float, rng) -> np.ndarray:
    """Observed prices = prices + i.i.d. N(0, sigma_eps^2) noise (microstructure noise)."""
    prices = np.asarray(prices, float)
    return prices + sigma_eps * rng.standard_normal(prices.size)
