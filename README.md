# leadlag

Estimation of the lead-lag parameter between two assets from high-frequency data: simulation study and
application to Binance trade data.

Methods: realised covariance, Hayashi–Yoshida estimator, and the lead-lag contrast of
Hoffmann, Rosenbaum and Yoshida (2013).

## Setup

```
uv sync
```

## Data

```
uv run python scripts/fetch_binance.py --pairs spot:BTCUSDT um:BTCUSDT --start 2026-11-16 --end 2026-11-30
```

Downloads daily trade archives from https://data.binance.vision, checks their SHA-256 sums, and writes one
parquet file per symbol-day to `data/raw/binance/<market>/<symbol>/`. Repeat for each period in
`leadlag.data.PERIODS`.

## Layout

- `src/leadlag/`: simulation (`sim`), estimators and contrasts (`estimators`), Granger tests (`granger`),
  significance (`significance`), data loading (`data`), Poisson diagnostics (`calibrate`), bursts (`bursts`).
- `scripts/`: data download, Monte Carlo runs (`run_E3.py`, `run_E4.py`, `run_E6.py`), per-window features of
  a period (`run_windows.py <period>`), model (1) on each period's real timestamps (`run_E6_clock.py`), 60 s
  realised variance per window (`run_rv60.py`), previous-tick correlograms and Granger tests with a θ = 0 placebo
  (`run_prevtick.py`), the contrast split into burst and non-burst parts (`run_bursts.py`).
- `notebooks/`: `01_theory_checks`, `02_simulation`, `03_real_data`, `04_regimes`, `05_previous_tick`,
  `06_bursts`. Each writes
  `figures/*.pdf` and `results/*.json`; 02–06 read the script outputs in `results/`.
- `tests/`: `uv run pytest`.

## Reproduce

```
uv run python scripts/run_E3.py; uv run python scripts/run_E4.py; uv run python scripts/run_E6.py
for p in 2026-11 2019-11 2020-03 2021-05 2022-07 2022-11 2023-03 2023-11; do uv run python scripts/run_windows.py $p; done
uv run python scripts/run_E6_clock.py; uv run python scripts/run_rv60.py; uv run python scripts/run_prevtick.py; uv run python scripts/run_bursts.py
for nb in notebooks/0*.ipynb; do uv run jupyter nbconvert --to notebook --execute --inplace $nb; done
```

Notebooks are paired with the `.py` files in `notebooks/` (jupytext percent format).

## References

- M. Hoffmann, M. Rosenbaum, N. Yoshida. Estimation of the lead-lag parameter from non-synchronous data.
  Bernoulli, 19(2):426–461, 2013.
- T. Hayashi, N. Yoshida. On covariance estimation of non-synchronously observed diffusion processes.
  Bernoulli, 11(2):359–379, 2005.
