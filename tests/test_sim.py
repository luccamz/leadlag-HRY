import numpy as np
from scipy import stats

from leadlag.sim import (ModelParams, brownian_on_times, daily_vol_to_sigma, given, heston_vol,
                         poisson, poisson_times, regular, simulate_pair)

P = ModelParams(sigma1=1.0, sigma2=2.0, rho=0.6, theta=0.0, T=1.0)


def test_brownian_increments_have_variance_dt():
    rng = np.random.default_rng(0)
    t = np.array([0.0, 0.1, 0.35, 1.0, 3.0])
    W = brownian_on_times(t, rng, 200_000)
    var = np.diff(W, axis=1).var(axis=0)
    assert np.allclose(var, np.diff(t), rtol=0.02)


def test_same_seed_same_path():
    p = ModelParams(1.0, 1.0, 0.5, 0.3, 10.0)
    a = simulate_pair(p, poisson(3.0, 2.0), seed=42)
    b = simulate_pair(p, poisson(3.0, 2.0), seed=42)
    assert np.array_equal(a[0][1], b[0][1]) and np.array_equal(a[1][1], b[1][1])


def _increment_cov(theta, k, n=50, delta=1.0, reps=40_000):
    """Monte Carlo Cov(dX_i, dY_{i+k}) on a regular grid, for one interior i."""
    p = ModelParams(1.0, 2.0, 0.6, theta, n * delta)
    t = np.arange(n + 1) * delta
    rng = np.random.default_rng(1)
    u = np.unique(np.concatenate((t, t - theta)))
    W1, B = brownian_on_times(u, rng, 2 * reps).reshape(2, reps, -1)
    W2 = p.rho * W1 + np.sqrt(1 - p.rho**2) * B
    iX, iY = np.searchsorted(u, t), np.searchsorted(u, t - theta)
    dX = np.diff(p.sigma1 * W1[:, iX], axis=1)
    dY = np.diff(p.sigma2 * W2[:, iY], axis=1)
    i = n // 2
    return np.mean(dX[:, i] * dY[:, i + k]), p


def test_increment_covariance_matches_overlap_on_and_off_grid():
    # Cov(dX_i, dY_{i+k}) = rho sigma1 sigma2 |(t_{i-1}, t_i] cap (t_{i+k-1} - theta, t_{i+k} - theta]|
    for theta, k, overlap in [(2.0, 2, 1.0), (2.0, 1, 0.0), (1.3, 1, 0.7), (1.3, 2, 0.3), (-0.4, 0, 0.6)]:
        c, p = _increment_cov(theta, k)
        target = p.rho * p.sigma1 * p.sigma2 * overlap
        assert abs(c - target) < 0.05, (theta, k, c, target)


def test_simulate_pair_uses_requested_times():
    rng = np.random.default_rng(3)
    tX, tY = np.sort(rng.uniform(0, 5, 30)), np.sort(rng.uniform(0, 5, 20))
    (sX, X), (sY, Y) = simulate_pair(ModelParams(1, 1, 0.5, 0.37, 5.0), given(tX, tY), seed=0)
    assert np.array_equal(sX, tX) and np.array_equal(sY, tY) and X.size == 30 and Y.size == 20


def test_regular_scheme():
    tX, tY = regular(4)(2.0, None)
    assert np.allclose(tX, [0, 0.5, 1, 1.5, 2]) and np.array_equal(tX, tY)


def test_poisson_durations_are_exponential():
    rng = np.random.default_rng(5)
    t = poisson_times(20_000.0, 0.5, rng)
    d = np.diff(t)
    assert stats.kstest(d, "expon", args=(0, 1 / 0.5)).pvalue > 0.01
    assert abs(d.size / 20_000.0 - 0.5) < 0.02


def test_daily_vol_conversion():
    s = daily_vol_to_sigma(0.01, 23_400.0)
    assert np.isclose(s**2 * 23_400.0, 1e-4)


def test_heston_keeps_mean_variance_and_correlation():
    # With vbar = v0 = 1 the integrated variance has mean T, so E[(X_T - X_0)^2] = sigma1^2 T,
    # and the X-Y covariance over [0, T] (theta = 0) has mean rho sigma1 sigma2 T.
    p = ModelParams(1.0, 1.0, 0.6, 0.0, 100.0)
    vol = heston_vol(kappa=0.1, xi=0.3, rho_v=-0.5, dt_fine=0.5)
    end = []
    for s in range(1500):
        (_, X), (_, Y) = simulate_pair(p, regular(10), seed=s, vol=vol)
        end.append((X[-1] - X[0], Y[-1] - Y[0]))
    e = np.array(end)
    assert abs(np.mean(e[:, 0] ** 2) / 100.0 - 1.0) < 0.12
    assert abs(np.mean(e[:, 0] * e[:, 1]) / 100.0 - 0.6) < 0.1


def test_heston_common_vol_is_lagged_for_y():
    # Y sees v at t - theta: QV of Y on [theta, T] tracks QV of X on [0, T - theta], not on [theta, T].
    T, theta, n = 200.0, 100.0, 4000
    p = ModelParams(1.0, 1.0, 0.0, theta, T)
    vol = heston_vol(kappa=0.05, xi=0.4, dt_fine=0.05)
    qx_early, qx_late, qy_late = [], [], []
    for s in range(60):
        (tX, X), (tY, Y) = simulate_pair(p, regular(n), seed=s, vol=vol)
        dX2, dY2, half = np.diff(X) ** 2, np.diff(Y) ** 2, n // 2
        qx_early.append(dX2[:half].sum())
        qx_late.append(dX2[half:].sum())
        qy_late.append(dY2[half:].sum())
    assert np.corrcoef(qy_late, qx_early)[0, 1] > 0.9
    assert np.corrcoef(qy_late, qx_late)[0, 1] < 0.5
