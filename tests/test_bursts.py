import numpy as np

from leadlag.bursts import bin_counts, ends_in, run_lengths, top_bins
from leadlag.estimators import contrast_hy, contrast_hy_split
from leadlag.grids import uniform_lag_grid
from leadlag.sim import ModelParams, poisson, simulate_pair


def test_bin_counts_and_top_bins():
    c = bin_counts(np.array([0.001, 0.002, 0.015]), np.array([0.003, 0.035]), T=0.04, b=0.01)
    assert c.tolist() == [3, 1, 0, 1]
    assert top_bins(c, 0.5).tolist() == [True, True, False, False]   # tie between bins 1 and 3: earlier wins


def test_run_lengths():
    assert run_lengths(np.array([1, 1, 0, 1, 0, 0, 1, 1, 1], bool)).tolist() == [2, 1, 3]
    assert run_lengths(np.zeros(4, bool)).size == 0


def test_ends_in():
    mask = np.array([False, True, False])
    assert ends_in(np.array([0.0, 0.012, 0.025, 0.029]), mask, 0.01).tolist() == [True, False, False]


def test_split_contrast_adds_up():
    (tX, X), (tY, Y) = simulate_pair(ModelParams(1e-3, 1e-3, 0.8, 0.05, 100.0), poisson(20.0, 30.0), seed=1)
    lags = uniform_lag_grid(0.5, 0.01)
    keep = np.random.default_rng(0).random(tX.size - 1) < 0.3
    full = contrast_hy(tX, X, tY, Y, lags)
    parts = contrast_hy_split(tX, X, tY, Y, lags, keep) + contrast_hy_split(tX, X, tY, Y, lags, ~keep)
    assert np.allclose(parts, full, rtol=1e-12, atol=1e-18)


def test_times_on_bin_edges():
    t = np.arange(0, 100) * 1e-3                                        # 0, 1, ..., 99 ms
    assert bin_counts(t, t[:0], T=0.1, b=0.01).tolist() == [10] * 10
    assert ends_in(np.array([0.0, 0.03]), np.array([False, False, False, True]), 0.01).tolist() == [True]
