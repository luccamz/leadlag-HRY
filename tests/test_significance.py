import numpy as np

from leadlag.estimators import contrast_hy
from leadlag.grids import uniform_lag_grid
from leadlag.sim import ModelParams, poisson, simulate_pair
from leadlag.significance import circular_shift, lag_nonzero_bootstrap, lag_nonzero_windows, peak_pvalue


def test_circular_shift_keeps_increments():
    rng = np.random.default_rng(0)
    t = np.concatenate(([0.0], np.sort(rng.uniform(0, 10, 50))))
    P = rng.standard_normal(t.size).cumsum()
    s, Ps = circular_shift(t, P, 3.0, 0.0, 10.0)
    assert np.all(np.diff(s) >= 0) and Ps[0] == P[0]
    assert np.allclose(np.sort(np.diff(Ps)), np.sort(np.diff(P)))
    assert np.isclose(Ps[-1], P[-1])
    s2, P2 = circular_shift(t, P, 10.0, 0.0, 10.0)
    assert np.allclose(s2, t) and np.allclose(P2, P)


def _pair(rho, theta, seed, T=600.0):
    return sum(simulate_pair(ModelParams(1.0, 1.0, rho, theta, T), poisson(2.0, 1.0), seed=seed), ())


def test_peak_pvalue_uniform_under_no_link_and_small_with_link():
    lags = uniform_lag_grid(5.0, 0.5)
    pv = np.array([peak_pvalue(*_pair(0.0, 1.0, s), lags, 0.0, 600.0, min_shift=20.0)[0] for s in range(150)])
    assert abs(np.mean(pv <= 0.1) - 0.1) < 0.07
    assert abs(np.mean(pv) - 0.5) < 0.08
    assert peak_pvalue(*_pair(0.5, 1.0, 999), lags, 0.0, 600.0, min_shift=20.0)[0] < 0.05


def test_lag_nonzero_windows_size_and_power():
    rng = np.random.default_rng(1)
    rej = np.mean([lag_nonzero_windows(rng.standard_normal(200))["pvalue_t"] < 0.05 for _ in range(500)])
    assert abs(rej - 0.05) < 0.03
    assert lag_nonzero_windows(rng.standard_normal(200) + 0.5)["pvalue_t"] < 1e-6
    # AR(1) windows (phi = 0.5): HAC stays near nominal, the iid t-test (rejection ~ 25 %) does not.
    e = rng.standard_normal((500, 300))
    x = np.empty_like(e)
    x[:, 0] = e[:, 0]
    for k in range(1, 300):
        x[:, k] = 0.5 * x[:, k - 1] + e[:, k]
    rej = np.mean([lag_nonzero_windows(row)["pvalue_t"] < 0.05 for row in x])
    rej_iid = np.mean([lag_nonzero_windows(row, hac_lags=0)["pvalue_t"] < 0.05 for row in x])
    assert rej < 0.12 and rej_iid > 0.18


def test_lag_nonzero_bootstrap():
    lags = uniform_lag_grid(3.0, 0.25)
    p0 = lag_nonzero_bootstrap(*_pair(0.6, 0.0, 3, T=1500.0), lags, n_sim=40, seed=0)[0]
    p1 = lag_nonzero_bootstrap(*_pair(0.6, 1.5, 3, T=1500.0), lags, n_sim=40, seed=0)[0]
    assert p0 > 0.05 and p1 < 0.05


def test_lag_nonzero_windows_degenerate_groups():
    assert np.isnan(lag_nonzero_windows(np.full(5, -0.01))["t"])
    assert np.isnan(lag_nonzero_windows(np.full(30, -0.01))["t"])
    assert lag_nonzero_windows(np.full(30, -0.01))["pvalue_sign"] < 1e-6
