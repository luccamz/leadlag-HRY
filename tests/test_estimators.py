import numpy as np
import pytest

from leadlag.estimators import (argmax_lag, contrast_hy, contrast_hy_bruteforce, contrast_sync, expected_contrast_hy,
                                hayashi_yoshida, interpolate_lag, pre_average, previous_tick, realised_cov,
                                realised_corr, realised_var)
from leadlag.grids import lag_grid, sampling_grid, uniform_lag_grid
from leadlag.sim import ModelParams, daily_vol_to_sigma, given, poisson, poisson_times, regular, simulate_pair

T_REF = 23_400.0
SIG_REF = daily_vol_to_sigma(0.01, T_REF)


def test_previous_tick_convention():
    t = np.array([0.0, 1.0, 2.5])
    v = np.array([10.0, 11.0, 12.0])
    assert np.array_equal(previous_tick(t, v, np.array([-1.0, 0.0, 0.5, 1.0, 2.4, 3.0])),
                          [10, 10, 10, 11, 11, 12])


def test_grids():
    assert np.allclose(sampling_grid(0.0, 1.0, 0.25), [0, 0.25, 0.5, 0.75, 1.0])
    g = lag_grid([(0.002, 0.001), (0.01, 0.004)])
    assert np.allclose(g, [-0.01, -0.006, -0.002, -0.001, 0, 0.001, 0.002, 0.006, 0.01])
    assert np.allclose(uniform_lag_grid(1.0, 0.5), [-1, -0.5, 0, 0.5, 1])


def test_rc_mean_and_variance():
    # E[RC] = rho s1 s2 T, Var(RC) = s1^2 s2^2 (1 + rho^2) T Delta (theta = 0, synchronous).
    p = ModelParams(1.0, 2.0, 0.6, 0.0, 1.0)
    n, reps = 200, 4000
    rc = np.array([realised_cov(*sum(simulate_pair(p, regular(n), seed=s), ()), h=1 / n) for s in range(reps)])
    mean_t, var_t = 0.6 * 2.0, 4.0 * (1 + 0.36) / n
    assert abs(rc.mean() - mean_t) < 4 * np.sqrt(var_t / reps)
    assert abs(rc.var() / var_t - 1) < 0.1


def test_rc_with_lag():
    # E[RC_h] = rho s1 s2 T (1 - |theta| / h)_+ ; RV unbiased.
    p = ModelParams(1.0, 1.0, 0.8, 0.3, 100.0)
    rc, rv = [], []
    for s in range(300):
        (tX, X), (tY, Y) = simulate_pair(p, regular(1000), seed=s)
        rc.append(realised_cov(tX, X, tY, Y, h=1.0))
        rv.append(realised_var(tY, Y, h=1.0))
    assert abs(np.mean(rc) / (0.8 * 100 * 0.7) - 1) < 0.05
    assert abs(np.mean(rv) / 100 - 1) < 0.03


def test_previous_tick_epps():
    # Previous-tick realised correlation ~ rho (1 - c / h), c = 1/l1 + 1/l2 - 2/(l1 + l2).
    l1, l2, h = 1.0, 0.5, 20.0
    c = 1 / l1 + 1 / l2 - 2 / (l1 + l2)
    p = ModelParams(1.0, 1.0, 0.6, 0.0, 20_000.0)
    r = [realised_corr(*sum(simulate_pair(p, poisson(l1, l2), seed=s), ()), h=h) for s in range(200)]
    assert abs(np.mean(r) - 0.6 * (1 - c / h)) < 0.006


def test_hy_unbiased():
    p = ModelParams(1.0, 1.0, 0.6, 0.0, 2_000.0)
    hy = []
    for s in range(400):
        (tX, X), (tY, Y) = simulate_pair(p, poisson(1.0, 0.5), seed=s)
        hy.append(hayashi_yoshida(tX, X, tY, Y))
    assert abs(np.mean(hy) / (0.6 * 2000) - 1) < 0.03


def test_shifted_hy_equals_bruteforce():
    p = ModelParams(1.0, 1.3, 0.5, 0.7, 30.0)
    (tX, X), (tY, Y) = simulate_pair(p, poisson(2.0, 1.5), seed=11)
    for lag in [-3.0, -0.2, 0.0, 0.4, 0.7, 1.9, 5.0]:
        fast = contrast_hy(tX, X, tY, Y, [lag])[0]
        assert np.isclose(fast, contrast_hy_bruteforce(tX, X, tY, Y, lag), atol=1e-12)


def test_shifted_hy_equals_bruteforce_with_tied_times():
    # Integer timestamps: interval ends of X and of the shifted Y coincide.
    rng = np.random.default_rng(4)
    tX = np.unique(rng.integers(0, 60, 40)).astype(float)
    tY = np.unique(rng.integers(0, 60, 30)).astype(float)
    X, Y = rng.standard_normal(tX.size).cumsum(), rng.standard_normal(tY.size).cumsum()
    for lag in [-2.0, 0.0, 1.0, 3.0]:
        assert np.isclose(contrast_hy(tX, X, tY, Y, [lag])[0], contrast_hy_bruteforce(tX, X, tY, Y, lag))


def test_hat_shape():
    # E[U_n(vartheta)] = rho s1 s2 T phi((vartheta - theta) / Delta), phi(x) = (1 - |x|)_+.
    n, T, theta = 100, 100.0, 2.4
    p = ModelParams(1.0, 1.0, 0.7, theta, T)
    ks = np.arange(-1, 6)
    U = np.zeros(ks.size)
    for s in range(800):
        (tX, X), (tY, Y) = simulate_pair(p, regular(n), seed=s)
        U += contrast_sync(np.diff(X), np.diff(Y), ks)
    U /= 800
    hat = 0.7 * T * np.clip(1 - np.abs(ks * 1.0 - theta), 0, None)
    assert np.allclose(U, hat, atol=0.08 * 0.7 * T)


def test_exact_recovery_synchronous_reference_values():
    p = ModelParams(SIG_REF, SIG_REF, 0.6, 2.0, T_REF)
    n = int(T_REF / 0.25)
    ks = np.arange(-40, 41)
    for s in range(10):
        (tX, X), (tY, Y) = simulate_pair(p, regular(n), seed=s)
        U = contrast_sync(np.diff(X), np.diff(Y), ks)
        assert argmax_lag(ks * 0.25, U) == 2.0


def test_recovery_poisson_reference_values():
    p = ModelParams(SIG_REF, SIG_REF, 0.6, 2.0, T_REF)
    lags = uniform_lag_grid(10.0, 0.1)
    est = []
    for s in range(10):
        (tX, X), (tY, Y) = simulate_pair(p, poisson(1.0, 0.5), seed=s)
        est.append(argmax_lag(lags, contrast_hy(tX, X, tY, Y, lags)))
    assert np.median(np.abs(np.array(est) - 2.0)) < 0.5


@pytest.mark.parametrize("theta, rho", [(1.37, 0.8), (1.63, 0.8), (-1.37, -0.6)])
def test_interpolated_estimator_off_grid(theta, rho):
    # Right neighbour, left neighbour, negative lag with negative correlation.
    p = ModelParams(1.0, 1.0, rho, theta, 2_000.0)
    ks = np.arange(-5, 6)
    est = []
    for s in range(50):
        (tX, X), (tY, Y) = simulate_pair(p, regular(2000), seed=s)
        est.append(interpolate_lag(ks * 1.0, contrast_sync(np.diff(X), np.diff(Y), ks)))
    assert abs(np.mean(est) - theta) < 0.02


def test_argmax_tie_midpoint():
    assert argmax_lag([0, 1, 2, 3, 4], [0.1, 0.5, 0.5, 0.5, 0.2]) == 2.0
    assert argmax_lag([0, 1, 2], [-3.0, 1.0, 2.0]) == 0.0


def test_pre_average():
    t = np.arange(10.0)
    tb, Pb = pre_average(t, t * 2, 3)
    assert np.allclose(tb, [1, 4, 7]) and np.allclose(Pb, [2, 8, 14])
    rng = np.random.default_rng(0)
    e = rng.standard_normal(300_000)
    assert abs(pre_average(np.arange(e.size), e, 10)[1].var() / 0.1 - 1) < 0.02


def test_pre_averaged_contrast_keeps_the_lag():
    p = ModelParams(SIG_REF, SIG_REF, 0.6, 2.0, T_REF)
    lags = uniform_lag_grid(10.0, 0.1)
    est = []
    for s in range(10):
        (tX, X), (tY, Y) = simulate_pair(p, poisson(1.0, 0.5), seed=s)
        est.append(argmax_lag(lags, contrast_hy(*pre_average(tX, X, 4), *pre_average(tY, Y, 4), lags)))
    assert abs(np.median(est) - 2.0) < 0.5


def test_expected_contrast_regular_is_hat():
    t = np.arange(101.0)
    lags = np.array([-1.0, 0.0, 1.0, 2.0, 2.4, 3.0, 4.0])
    e = expected_contrast_hy(t, t, 2.4, lags)
    # Integer vartheta = k: T (1 - |k - theta|)_+. vartheta = theta: each I meets the two J's that cover it,
    # so the full length T. Edge effects are of order |theta|.
    assert np.allclose(e, 100 * np.array([0, 0, 0, 0.6, 1.0, 0.4, 0]), atol=3)


def test_expected_contrast_matches_monte_carlo_on_fixed_times():
    rng = np.random.default_rng(5)
    tX, tY = poisson_times(300.0, 2.0, rng), poisson_times(300.0, 1.0, rng)
    lags = np.array([-1.0, 0.5, 1.0, 1.5, 3.0])
    p = ModelParams(1.0, 1.0, 0.8, 1.0, 300.0)
    mc = np.mean([contrast_hy(*sum(simulate_pair(p, given(tX, tY), seed=s), ()), lags) for s in range(3000)], axis=0)
    sd = np.std([contrast_hy(*sum(simulate_pair(p, given(tX, tY), seed=s), ()), lags) for s in range(300)], axis=0)
    assert np.all(np.abs(mc - 0.8 * expected_contrast_hy(tX, tY, 1.0, lags)) < 4 * sd / np.sqrt(3000) + 1e-9)


def test_touching_intervals_after_shift_do_not_overlap():
    # I = (9, 10] ms, J = (11, 12] ms, shift 1 ms: J - 1 ms = (10, 11] only touches I, so U = 0.
    # In float seconds 0.011 - 0.001 < 0.010, which would count the pair.
    tX, X, tY, Y = np.array([0.009, 0.010]), np.array([0.0, 1.0]), np.array([0.011, 0.012]), np.array([0.0, 1.0])
    assert contrast_hy(tX, X, tY, Y, [0.001], tick=1e-6)[0] == 0.0
    assert contrast_hy_bruteforce(tX, X, tY, Y, 0.001, tick=1e-6) == 0.0
    assert contrast_hy(tX, X, tY, Y, [0.0015], tick=1e-6)[0] == 1.0     # (9.5, 10.5] overlaps I


def test_contrast_on_microsecond_clock_equals_bruteforce():
    rng = np.random.default_rng(5)
    tX = np.unique(rng.integers(0, 2000, 300)) * 1e-3                  # millisecond timestamps, many ties
    tY = np.unique(rng.integers(0, 2000, 200)) * 1e-3
    X, Y = np.cumsum(rng.standard_normal(tX.size)), np.cumsum(rng.standard_normal(tY.size))
    lags = np.arange(-20, 21) * 1e-3
    U = contrast_hy(tX, X, tY, Y, lags, tick=1e-6)
    tXi, tYi = np.round(tX * 1e3).astype(int), np.round(tY * 1e3).astype(int)
    for lag, u in zip(lags, U):
        k = int(round(lag * 1e3))
        ref = sum(dx * dy for i, dx in enumerate(np.diff(X)) for j, dy in enumerate(np.diff(Y))
                  if tXi[i] < tYi[j + 1] - k and tYi[j] - k < tXi[i + 1])      # integer arithmetic only
        assert np.isclose(u, ref, atol=1e-9)
