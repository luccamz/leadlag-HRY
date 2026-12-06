import numpy as np
import pytest

from leadlag.granger import cross_correlogram, granger_both, granger_wald, returns_on_grid, wald_lag1_theory
from leadlag.sim import ModelParams, regular, simulate_pair

T, H, THETA, RHO = 2000.0, 1.0, 0.4, 0.6


def _returns(theta, seed):
    (tX, X), (tY, Y) = simulate_pair(ModelParams(1.0, 1.0, RHO, theta, T), regular(20_000), seed=seed)
    return returns_on_grid(tX, X, H, 0.0, T), returns_on_grid(tY, Y, H, 0.0, T)


@pytest.mark.parametrize("contemporaneous", [False, True])
def test_wald_matches_theory_without_own_lags(contemporaneous):
    # Mean of a non-central chi2(1) is 1 + lambda; the formula approximates lambda.
    w = [granger_wald(rY, rX, p=1, contemporaneous=contemporaneous, own_lags=False)["wald"]
         for rX, rY in (_returns(THETA, s) for s in range(150))]
    lam = wald_lag1_theory(T, H, RHO, THETA, contemporaneous)
    assert abs((np.mean(w) - 1) / lam - 1) < 0.08


def test_wald_is_chi_square_with_p_degrees():
    # Under no link, W ~ chi2(p): mean p.
    w = [granger_wald(*_returns_null(s), p=5)["wald"] for s in range(200)]
    assert abs(np.mean(w) - 5) < 0.6


def _returns_null(seed):
    (tX, X), (tY, Y) = simulate_pair(ModelParams(1.0, 1.0, 0.0, THETA, T), regular(20_000), seed=seed)
    return returns_on_grid(tY, Y, H, 0.0, T), returns_on_grid(tX, X, H, 0.0, T)


def test_reverse_direction_has_nominal_size():
    pv = np.array([granger_both(*_returns(THETA, s))["Y->X"]["pvalue"] for s in range(300)])
    assert abs(np.mean(pv < 0.05) - 0.05) < 0.035


def test_forward_direction_detects_lead_and_is_calibrated_at_zero_lag():
    fwd = np.array([granger_both(*_returns(THETA, s))["X->Y"]["pvalue"] for s in range(50)])
    assert np.mean(fwd < 0.05) > 0.95
    null = np.array([granger_both(*_returns(0.0, s))["X->Y"]["pvalue"] for s in range(300)])
    assert abs(np.mean(null < 0.05) - 0.05) < 0.035


def test_cross_correlogram_hat():
    # Corr(r^X_i, r^Y_{i+j}) = rho (1 - theta/h) at j = 0 and rho theta/h at j = 1.
    c = np.mean([cross_correlogram(*_returns(THETA, s), 2)[1] for s in range(40)], axis=0)
    assert np.allclose(c, [0, 0, RHO * (1 - THETA), RHO * THETA, 0], atol=0.02)
