# %% [markdown]
# # 03 — Real data: BTCUSDT spot (X) against the USD-M perpetual (Y)
#
# Main sample: 16–30 Nov 2026, 1 h windows (360 windows), Binance trades from data.binance.vision.
# One observation per timestamp (last fill in trade-id order); log prices. $\theta > 0$: spot leads.
# Per-window features come from `scripts/run_windows.py` (`results/windows_2026-11.parquet`).
#
# 1. Data description and Poisson diagnostics (Task 7).
# 2. Lead-lag estimation per window, Epps curve (Task 8).
# 3. Significance: peak p-values, test of a non-zero lag; tie-rule robustness.
# 4. Real against simulated data, and against the conditional expectation of the contrast.
# 5. Granger tests across sampling steps (Task 9); lead against liquidity.
#
# Outputs: `figures/03_*.pdf`, `results/03_real_data.json`.

# %%
import datetime as dt
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from leadlag.data import TICK, collapse, load_day, window
from leadlag.estimators import (argmax_lag, contrast_hy, expected_contrast_hy, hayashi_yoshida, realised_corr,
                                realised_var)
from leadlag.grids import lag_grid
from leadlag.significance import lag_nonzero_bootstrap, lag_nonzero_windows
from leadlag.sim import ModelParams, given, simulate_pair

plt.rcParams.update({"savefig.bbox": "tight", "savefig.pad_inches": 0.02})
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
out = {}
LAGS = lag_grid([(0.2, 1e-3), (2.0, 1e-2), (10.0, 0.1)])
W = 3600.0
df = pd.read_parquet(RES / "windows_2026-11.parquet")
len(df)

# %% [markdown]
# ## 1. Data description (Task 7)
# Medians over the 1 h windows. Under a homogeneous Poisson clock: duration CV = 1, dispersion index of counts
# in 1 s bins = 1, largest gap ≈ log N / λ̂, and two independent clocks have uncorrelated counts.

# %%
day = dt.date(2026, 11, 30)
raw = {a: load_day(a, day) for a in ("spot", "perp")}
tick = {a: float(np.round(np.diff(np.unique(raw[a]["price"].to_numpy())).min(), 8)) for a in raw}
res_us = {a: int(np.gcd.reduce(np.diff(raw[a]["time_us"].to_numpy()[:200_000]))) for a in raw}
rows = {}
for a in ("spot", "perp"):
    rows[a] = {"fills per hour": df[f"fills_{a}"].median(), "observations per hour": df[f"n_{a}"].median(),
               "share of fills merged": df[f"merged_{a}"].median(), "lambda_hat (1/s)": df[f"lam_hat_{a}"].median(),
               "mean duration (ms)": 1e3 * df[f"duration_mean_{a}"].median(),
               "duration CV": df[f"duration_cv_{a}"].median(), "dispersion index (1 s)": df[f"dispersion_index_{a}"].median(),
               "largest gap (s)": df[f"max_gap_{a}"].median(), "log N / lambda_hat (s)": df[f"max_gap_poisson_{a}"].median(),
               "share of zero returns": df[f"zero_ret_{a}"].median(), "tick size (USDT)": tick[a],
               "timestamp resolution (us)": res_us[a]}
table = pd.DataFrame(rows)
out["task7"] = {"table": table.to_dict(), "clock_corr_median": float(df["clock_corr"].median())}
table.round(4)

# %% [markdown]
# ## 2. Lead-lag estimation per window (Task 8)
# Shifted Hayashi–Yoshida contrast on the lag grid: 1 ms steps up to 200 ms, 10 ms up to 2 s, 100 ms up to 10 s.
# Example window (30 Nov, 14:00 UTC, the busiest hour of that day), then $\hat\theta$ for every window.

# %%
obs = {a: collapse(raw[a]) for a in raw}
us0 = int(pd.Timestamp(day, tz="UTC").value // 1000)
H_EX = 14
t0, t1 = us0 + H_EX * 3_600_000_000, us0 + (H_EX + 1) * 3_600_000_000
(tX, X), (tY, Y) = window(obs["spot"], t0, t1), window(obs["perp"], t0, t1)
U = contrast_hy(tX, X, tY, Y, LAGS, TICK)
norm = np.sqrt(np.sum(np.diff(X) ** 2) * np.sum(np.diff(Y) ** 2))
fig, ax = plt.subplots(1, 3, figsize=(9, 2.7))
ax[0].plot(LAGS, U / norm)
ax[0].set(xlabel=r"$\vartheta$ (s)", ylabel=r"$U(\vartheta)$ / $\sqrt{RV_X RV_Y}$", title="30 Nov, 14:00–15:00 UTC")
m = np.abs(LAGS) <= 0.1
ax[1].plot(1e3 * LAGS[m], U[m] / norm, ".-", ms=3)
ax[1].axvline(1e3 * argmax_lag(LAGS, U), color="k", ls=":")
ax[1].set(xlabel=r"$\vartheta$ (ms)", title="zoom")
ax[2].plot(df["start"], 1e3 * df["theta_hat"], ".", ms=3)
ax[2].set(ylabel=r"$\hat\theta$ (ms)", title="per window")
ax[2].tick_params(axis="x", rotation=45)
fig.tight_layout()
fig.savefig(FIG / "03_contrast_and_theta.pdf")
th = df["theta_hat"].to_numpy()
out["theta_hat"] = {"example_ms": 1e3 * argmax_lag(LAGS, U), "median_ms": 1e3 * float(np.median(th)),
                    "mean_ms": 1e3 * float(th.mean()), "q10_ms": 1e3 * float(np.percentile(th, 10)),
                    "q90_ms": 1e3 * float(np.percentile(th, 90)), "share_negative": float(np.mean(th < 0)),
                    "share_zero": float(np.mean(th == 0))}
out["theta_hat"]

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].hist(1e3 * th, bins=np.arange(-30.5, 30.5, 1))
ax[0].set(xlabel=r"$\hat\theta$ (ms)", ylabel="windows")
eh = [c for c in df.columns if c.startswith("epps_")]
hs = np.array([float(c[5:]) for c in eh])
b = np.percentile(df[eh].to_numpy(), [10, 50, 90], axis=0)
ax[1].plot(hs, b[1], "o-", label="previous-tick realised correlation")
ax[1].fill_between(hs, b[0], b[2], alpha=0.2)
lo, hi = np.percentile(df["rho_hy"], [10, 90])
ax[1].axhspan(lo, hi, color="0.85", label="HY correlation (no lag): 10–90 %")
lo, hi = np.percentile(df["peak"], [10, 90])
ax[1].axhspan(lo, hi, color="C1", alpha=0.2, label=r"contrast peak / $\sqrt{RV_XRV_Y}$: 10–90 %")
ax[1].set(xscale="log", xlabel="h (s)", ylabel="correlation", title="Epps curve (median, 10–90 %)")
ax[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "03_theta_hist_epps.pdf")
out["epps"] = {"h": hs.tolist(), "median": b[1].tolist(), "rho_hy_median": float(df["rho_hy"].median()),
               "peak_median": float(df["peak"].median())}
out["epps"]

# %% [markdown]
# ## 3. Significance and robustness
# Peak p-value (circular shifts of the perpetual clock by multiples of 1 min; null: no link). Test of a
# non-zero lag across windows: HAC t-test and sign test. In single windows: model bootstrap with $\theta = 0$ on
# the real timestamps (three windows; the simulated null has no tick discreteness or zero returns). Tie rules:
# last fill (main), first fill, VWAP.

# %%
out["pvalue"] = {"share_below_0.05": float(np.mean(df["pvalue"] <= 0.05)), "min_attainable": 1 / 60,
                 "median": float(df["pvalue"].median())}
out["lag_nonzero"] = {r: lag_nonzero_windows(df[c].to_numpy()) for r, c in
                      (("last", "theta_hat"), ("first", "theta_hat_first"), ("vwap", "theta_hat_vwap"))}
ties = pd.DataFrame({r: {"median (ms)": 1e3 * df[c].median(), "mean (ms)": 1e3 * df[c].mean(),
                         "share negative": float(np.mean(df[c] < 0))}
                     for r, c in (("last", "theta_hat"), ("first", "theta_hat_first"), ("vwap", "theta_hat_vwap"))})
out["ties"] = ties.to_dict()
out["pvalue"], {k: (round(v["mean"] * 1e3, 2), round(v["t"], 1), v["pvalue_sign"]) for k, v in out["lag_nonzero"].items()}

# %%
ties.round(3)

# %%
LAGS_B = lag_grid([(0.05, 1e-3)])
boot = {}
for hh in (3, 14, 20):
    a, b_ = us0 + hh * 3_600_000_000, us0 + (hh + 1) * 3_600_000_000
    p, obs_stat, null = lag_nonzero_bootstrap(*window(obs["spot"], a, b_), *window(obs["perp"], a, b_), LAGS_B,
                                              n_sim=99, seed=hh, tick=TICK)
    boot[f"30 Nov {hh:02d}:00"] = {"pvalue": float(p), "stat": float(obs_stat), "null_q95": float(np.percentile(null, 95))}
out["bootstrap"] = boot
boot

# %% [markdown]
# ## 4. Real against simulated data (example window)
# Calibration at the 60 s scale: $\hat\sigma$ from previous-tick realised variance, $\hat\rho$ from previous-tick
# realised correlation; $\hat\theta$ from the contrast. Model (1) is then simulated on the real timestamps
# (20 paths): what asynchronicity alone does at fine scales. Panels: contrast (with its conditional expectation
# given the timestamps), Epps curve, signature plot $RV_h / RV_{60\,s}$. The contrast panel compares shapes
# (each curve divided by its maximum).

# %%
th_ex = argmax_lag(LAGS, U)
s1, s2 = (np.sqrt(realised_var(t, P, 60.0) / W) for t, P in ((tX, X), (tY, Y)))
rho_hat = float(min(realised_corr(tX, X, tY, Y, 60.0), 0.99))
p_cal = ModelParams(s1, s2, rho_hat, th_ex, W)
m = np.abs(LAGS) <= 0.1
hE = np.array([0.001, 0.01, 0.1, 1.0, 10.0, 60.0])
sims = [sum(simulate_pair(p_cal, given(tX, tY), seed=s), ()) for s in range(20)]
Usim = np.array([contrast_hy(*z, LAGS[m], TICK) for z in sims])
Esim = np.array([[realised_corr(*z, h) for h in hE] for z in sims])
Ssim = np.array([[realised_var(z[0], z[1], h) / realised_var(z[0], z[1], 60.0) for h in hE] for z in sims])
E = rho_hat * s1 * s2 * expected_contrast_hy(tX, tY, th_ex, LAGS[m])
epps_real = [realised_corr(tX, X, tY, Y, h) for h in hE]
sig_real = {a: [realised_var(t, P, h) / realised_var(t, P, 60.0) for h in hE] for a, t, P in (("spot", tX, X), ("perp", tY, Y))}

fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
ax[0].plot(1e3 * LAGS[m], U[m] / U[m].max(), "k.-", ms=3, label="real")
b = np.percentile(Usim, [10, 50, 90], axis=0) / np.median(Usim, 0).max()
ax[0].plot(1e3 * LAGS[m], b[1], "C0", label="model (1), real timestamps")
ax[0].fill_between(1e3 * LAGS[m], b[0], b[2], color="C0", alpha=0.15)
ax[0].plot(1e3 * LAGS[m], E / E.max(), "C1--", label="conditional expectation")
ax[0].set(xlabel=r"$\vartheta$ (ms)", ylabel=r"$U(\vartheta)$ / its maximum")
ax[0].legend(fontsize=7)
for a_, real, sim, yl in ((ax[1], epps_real, Esim, "previous-tick realised correlation"), (ax[2], sig_real["spot"], Ssim, r"$RV_h / RV_{60\,s}$, spot")):
    a_.plot(hE, real, "ko-", label="real")
    b = np.percentile(sim, [10, 50, 90], axis=0)
    a_.plot(hE, b[1], "C0o-", label="simulated")
    a_.fill_between(hE, b[0], b[2], color="C0", alpha=0.15)
    a_.set(xscale="log", xlabel="h (s)", ylabel=yl)
    a_.legend(fontsize=7)
ax[2].plot(hE, sig_real["perp"], "k^--", label="real, perp")
fig.tight_layout()
fig.savefig(FIG / "03_real_vs_sim.pdf")
out["real_vs_sim"] = {"theta_ms": 1e3 * th_ex, "rho_hat_60s": rho_hat, "rho_hy": float(df["rho_hy"].median()),
                      "sigma_spot": float(s1), "sigma_perp": float(s2), "epps_real": epps_real,
                      "epps_sim_median": np.median(Esim, 0).tolist(), "signature_real": sig_real,
                      "signature_sim_median": np.median(Ssim, 0).tolist(),
                      "peak_real_over_sim": float(U[m].max() / np.median(Usim, 0).max())}
out["real_vs_sim"]

# %% [markdown]
# Signature plot over the 24 hours of 30 Nov: $RV_{1\,ms} / RV_{60\,s}$ (1 under model (1)).

# %%
sig_day = {}
for a, o in obs.items():
    r = []
    for hh in range(24):
        t, P = window(o, us0 + hh * 3_600_000_000, us0 + (hh + 1) * 3_600_000_000)
        r.append(np.sum(np.diff(P) ** 2) / realised_var(t, P, 60.0))
    sig_day[a] = {"median": float(np.median(r)), "q10": float(np.percentile(r, 10)), "q90": float(np.percentile(r, 90))}
out["signature_30nov"] = sig_day
sig_day

# %% [markdown]
# ## 5. Granger tests across sampling steps (Task 9), and lead against liquidity
# Share of windows where the lags-only Granger test ($p = 5$) rejects at 5 %, in each direction. Then
# $\hat\theta$ against the ratio of trade rates and against the realised variance of the window.

# %%
gh = sorted({float(c.split("_")[-1]) for c in df.columns if c.startswith("granger_xy_p_")})
gr = {f"{h:g}": {"spot->perp": float(np.mean(df[f"granger_xy_p_{h:g}"] < 0.05)),
                 "perp->spot": float(np.mean(df[f"granger_yx_p_{h:g}"] < 0.05)),
                 "median wald spot->perp": float(df[f"granger_xy_wald_{h:g}"].median()),
                 "median wald perp->spot": float(df[f"granger_yx_wald_{h:g}"].median())} for h in gh}
out["granger"] = gr
ratio = df["lam_hat_perp"] / df["lam_hat_spot"]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.5))
ax[0].plot(gh, [gr[f"{h:g}"]["median wald spot->perp"] for h in gh], "o-", label="spot → perp")
ax[0].plot(gh, [gr[f"{h:g}"]["median wald perp->spot"] for h in gh], "s-", label="perp → spot")
ax[0].set(xscale="log", yscale="log", xlabel="h (s)", ylabel="median Wald statistic")
ax[0].legend(fontsize=8)
ax[1].plot(ratio, 1e3 * df["theta_hat"], ".", ms=3)
ax[1].set(xlabel=r"$\hat\lambda_{perp} / \hat\lambda_{spot}$", ylabel=r"$\hat\theta$ (ms)")
ax[2].plot(np.sqrt(df["rv_spot"]), 1e3 * df["theta_hat"], ".", ms=3)
ax[2].set(xscale="log", xlabel="realised volatility of spot (1 h)", ylabel=r"$\hat\theta$ (ms)")
fig.tight_layout()
fig.savefig(FIG / "03_granger_liquidity.pdf")
out["liquidity"] = {"spearman_theta_rate_ratio": float(pd.Series(df["theta_hat"]).corr(ratio, method="spearman")),
                    "spearman_theta_rv": float(df["theta_hat"].corr(df["rv_spot"], method="spearman"))}
pd.DataFrame(gr).round(3), out["liquidity"]

# %%
(RES / "03_real_data.json").write_text(json.dumps(out, indent=1, default=float))
