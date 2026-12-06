import numpy as np
import pandas as pd

from leadlag.calibrate import clock_correlation, poisson_diagnostics
from leadlag.data import collapse, window
from leadlag.sim import poisson_times


def test_collapse_rules():
    df = pd.DataFrame({"trade_id": [1, 2, 3, 4], "price": [10.0, 11.0, 13.0, 12.0], "qty": [1.0, 3.0, 1.0, 2.0],
                       "time_us": [5, 5, 5, 9]})
    last, first, vwap = (collapse(df, r) for r in ("last", "first", "vwap"))
    assert last["price"].tolist() == [13.0, 12.0] and first["price"].tolist() == [10.0, 12.0]
    assert np.allclose(vwap["price"], [(10 + 33 + 13) / 5, 12.0])
    assert last["n_fills"].tolist() == [3, 1]


def test_window_is_half_open_in_seconds():
    obs = pd.DataFrame({"time_us": [0, 1_000_000, 2_000_000, 3_000_000], "price": np.exp([0.0, 1, 2, 3])})
    t, x = window(obs, 1_000_000, 3_000_000)
    assert np.allclose(t, [0, 1]) and np.allclose(x, [1, 2])


def test_poisson_diagnostics_on_poisson_times():
    rng = np.random.default_rng(0)
    T = 3600.0
    t1, t2 = poisson_times(T, 5.0, rng)[1:], poisson_times(T, 3.0, rng)[1:]
    d = poisson_diagnostics(t1, T)
    assert abs(d["lam_hat"] / 5 - 1) < 0.03 and abs(d["duration_cv"] - 1) < 0.03
    assert abs(d["dispersion_index"] - 1) < 0.1 and 0.5 < d["max_gap"] / d["max_gap_poisson"] < 2
    assert abs(clock_correlation(t1, t2, T)) < 0.05
