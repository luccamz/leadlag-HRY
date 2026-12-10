# %% [markdown]
# # 02 — Simulation study (E1–E6)
#
# Reference values: $T = 23\,400$ s, daily volatility 1 % for both assets, $\rho = 0.6$, $\theta = 2$ s,
# Poisson intensities $\lambda = (1, 0.5)$ per second.
#
# - E1, E2, E5 (scale curves) run here: each simulated session is observed at every sampling step $h$.
# - E3, E4, E6 (many independent paths) run in `scripts/run_E3.py`, `run_E4.py`, `run_E6.py`; this notebook
#   loads `results/E3.json`, `E4.json`, `E6.json`.
#
# Outputs: `figures/02_*.pdf`, `results/02_simulation.json`.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate, stats

from leadlag.estimators import (argmax_lag, contrast_hy, contrast_sync, hayashi_yoshida, interpolate_lag,
                                realised_corr, realised_cov, realised_var)
from leadlag.granger import cross_correlogram, granger_both, returns_on_grid
from leadlag.grids import uniform_lag_grid
from leadlag.sim import ModelParams, daily_vol_to_sigma, poisson, regular, simulate_pair

plt.rcParams.update({"savefig.bbox": "tight", "savefig.pad_inches": 0.02})
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
out = {}

T, RHO, THETA = 23_400.0, 0.6, 2.0
SIG = daily_vol_to_sigma(0.01, T)
LAM1, LAM2 = 1.0, 0.5
D0 = 0.25                                  # finest synchronous step
N0 = int(T / D0)
H = D0 * np.array([1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 400])   # 0.25 s ... 100 s


def band(a, axis=0):
    return np.percentile(a, [10, 50, 90], axis=axis)

# %% [markdown]
# ## E1 — Realised covariance across sampling steps (synchronous data)
# For $\theta = 0$: $E[RC_h] = \rho\sigma_1\sigma_2T$, $Var(RC_h) = \sigma_1^2\sigma_2^2(1+\rho^2)Th$, and a CLT holds.
# For $\theta \ne 0$ on a grid aligned with $\theta$: $E[RC_h] = \rho\sigma_1\sigma_2T(1-|\theta|/h)_+$.
# Each of the 300 sessions is simulated once at step 0.25 s and read at every $h$.

# %%
R1 = 300
rc = {0.0: np.empty((R1, H.size)), THETA: np.empty((R1, H.size))}
rv = np.empty((R1, H.size))
for s in range(R1):
    for th in rc:
        (tX, X), (tY, Y) = simulate_pair(ModelParams(SIG, SIG, RHO, th, T), regular(N0), seed=1000 + s)
        rc[th][s] = [realised_cov(tX, X, tY, Y, h) for h in H]
        if th == 0.0:
            rv[s] = [realised_var(tY, Y, h) for h in H]
scale = RHO * SIG**2 * T
var_theory = SIG**4 * (1 + RHO**2) * T * H

fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
ax[0].plot(H, rc[0.0].mean(0) / scale, "o", label=r"mean $RC_h$ / $\rho\sigma_1\sigma_2T$, $\theta=0$")
ax[0].plot(H, rv.mean(0) / (SIG**2 * T), "s", mfc="none", label=r"mean $RV_h$ / $\sigma_2^2T$")
ax[0].plot(H, rc[THETA].mean(0) / scale, "^", label=r"mean $RC_h$ / $\rho\sigma_1\sigma_2T$, $\theta=2$ s")
ax[0].plot(H, np.clip(1 - THETA / H, 0, None), "k--", lw=1, label=r"$(1-\theta/h)_+$")
ax[0].set(xscale="log", xlabel="h (s)", ylim=(-0.05, 1.15))
ax[0].legend(fontsize=7)
ax[1].loglog(H, rc[0.0].var(0, ddof=1), "o", label="empirical")
ax[1].loglog(H, var_theory, "k--", lw=1, label=r"$\sigma_1^2\sigma_2^2(1+\rho^2)Th$")
ax[1].set(xlabel="h (s)", ylabel=r"Var$(RC_h)$")
ax[1].legend(fontsize=7)
i1 = int(np.argmin(np.abs(H - 1.0)))
z = (rc[0.0][:, i1] - scale) / np.sqrt(var_theory[i1])
stats.probplot(z, dist="norm", plot=ax[2])
ax[2].set(title=r"QQ-plot, standardised $RC_h$ at h = 1 s")
fig.tight_layout()
fig.savefig(FIG / "02_E1_realised_cov.pdf")
out["E1"] = {"h": H.tolist(), "mean_rc_over_theory": (rc[0.0].mean(0) / scale).tolist(),
             "mean_rv_over_theory": (rv.mean(0) / (SIG**2 * T)).tolist(),
             "var_rc_over_theory": (rc[0.0].var(0, ddof=1) / var_theory).tolist(),
             "mean_rc_lag_over_scale": (rc[THETA].mean(0) / scale).tolist(),
             "shapiro_p_h1": float(stats.shapiro(z).pvalue), "sessions": R1}
{k: np.round(v, 3).tolist() if isinstance(v, list) else v for k, v in out["E1"].items() if k != "h"}

# %% [markdown]
# ## E2 — Two sources of the Epps effect (Figure 1)
# Realised correlation divided by $\rho$ against $h$, 30 sessions (median, 10–90 % band):
# synchronous without lag (theory 1), synchronous with lag $\theta = 2$ s (theory $(1-\theta/h)_+$),
# Poisson times with previous tick (theory $1 - c/h$, $c = 1/\lambda_1 + 1/\lambda_2 - 2/(\lambda_1+\lambda_2)$,
# for large $h$), and Poisson times with the lag (both effects). Shaded: Hayashi–Yoshida correlation on the
# Poisson data without lag, which does not depend on $h$.

# %%
R2 = 30
curves = {k: np.empty((R2, H.size)) for k in ("sync", "sync_lag", "poisson", "poisson_lag")}
hy = np.empty(R2)
for s in range(R2):
    for key, th, sch in (("sync", 0.0, regular(N0)), ("sync_lag", THETA, regular(N0)),
                         ("poisson", 0.0, poisson(LAM1, LAM2)), ("poisson_lag", THETA, poisson(LAM1, LAM2))):
        (tX, X), (tY, Y) = simulate_pair(ModelParams(SIG, SIG, RHO, th, T), sch, seed=2000 + s)
        curves[key][s] = [realised_corr(tX, X, tY, Y, h) for h in H]
        if key == "poisson":
            hy[s] = hayashi_yoshida(tX, X, tY, Y) / np.sqrt(np.sum(np.diff(X) ** 2) * np.sum(np.diff(Y) ** 2))
c_pt = 1 / LAM1 + 1 / LAM2 - 2 / (LAM1 + LAM2)

fig, ax = plt.subplots(figsize=(5.4, 3.2))
lo, hi = np.percentile(hy / RHO, [10, 90])
ax.axhspan(lo, hi, color="0.85", label="Hayashi–Yoshida (Poisson times): 10–90 %")
labels = {"sync": "synchronous, no lag", "sync_lag": r"synchronous, lag $\theta$ = 2 s",
          "poisson": "Poisson times, previous tick", "poisson_lag": "Poisson times + lag, previous tick"}
for i, (k, lab) in enumerate(labels.items()):
    b = band(curves[k] / RHO)
    ax.plot(H, b[1], "o-", ms=3, color=f"C{i}", label=lab)
    ax.fill_between(H, b[0], b[2], color=f"C{i}", alpha=0.15)
ax.plot(H, np.ones_like(H), "C0--", lw=1)
ax.plot(H, np.clip(1 - THETA / H, 0, None), "C1--", lw=1)
ax.plot(H, np.clip(1 - c_pt / H, 0, None), "C2--", lw=1)
ax.set(xscale="log", xlabel="sampling step h (s)", ylabel=r"realised correlation / $\rho$", ylim=(-0.05, 1.25))
ax.legend(fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "02_E2_epps.pdf")
out["E2"] = {"h": H.tolist(), "c": c_pt, "sessions": R2, "hy_over_rho_median": float(np.median(hy) / RHO),
             **{f"median_{k}": (np.median(v, 0) / RHO).tolist() for k, v in curves.items()}}
{k: out["E2"][k] for k in ("c", "hy_over_rho_median")}

# %% [markdown]
# ## E3 — Contrasts and exact recovery
# ### Figure 2(a): contrast shapes (20 sessions, median and 10–90 % band)
# Synchronous contrast at $\Delta = 0.25$ s against the hat $\rho\sigma_1\sigma_2T\varphi((\vartheta-\theta)/\Delta)$,
# and the shifted Hayashi–Yoshida contrast on Poisson times.

# %%
R3 = 20
ks = np.arange(-8, 25)
lags_hy = np.round(np.arange(-2.0, 6.0 + 1e-9, 0.05), 2)
Us, Uh = np.empty((R3, ks.size)), np.empty((R3, lags_hy.size))
p_ref = ModelParams(SIG, SIG, RHO, THETA, T)
for s in range(R3):
    (tX, X), (tY, Y) = simulate_pair(p_ref, regular(N0), seed=3000 + s)
    Us[s] = contrast_sync(np.diff(X), np.diff(Y), ks)
    Uh[s] = contrast_hy(*sum(simulate_pair(p_ref, poisson(LAM1, LAM2), seed=3100 + s), ()), lags_hy)
fig, ax = plt.subplots(figsize=(5.4, 3.0))
b = band(Us / scale)
ax.errorbar(ks * D0, b[1], yerr=[b[1] - b[0], b[2] - b[1]], fmt="o", ms=3, label=r"synchronous, $\Delta$ = 0.25 s")
ax.plot(ks * D0, np.clip(1 - np.abs(ks * D0 - THETA) / D0, 0, None), "k--", lw=1, label="hat function")
b = band(Uh / scale)
ax.plot(lags_hy, b[1], "C1-", label="shifted HY, Poisson times")
ax.fill_between(lags_hy, b[0], b[2], color="C1", alpha=0.2)
ax.set(xlabel=r"candidate lag $\vartheta$ (s)", ylabel=r"$U_n(\vartheta)$ / $\rho\sigma_1\sigma_2T$")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "02_E3_fig2a_contrasts.pdf")

# %% [markdown]
# ### Exact recovery (from `scripts/run_E3.py`)
# Left: $P(\hat\theta_n = \theta)$ against $n$ for each $\rho$, with 95 % Wilson intervals; $s_n = |\rho|\sqrt n$
# governs recovery. Dashed: Gaussian approximation. In units of $\sigma_1\sigma_2\sqrt{T\Delta_n}$, $U_n(\theta)$ is
# about $N(s_n, 1 + \rho^2)$ and the $2K_n$ other values are about $N(0, 1)$, independent up to a correlation $\rho^2$,
# so $P(\hat\theta_n = \theta) \approx \int \varphi(z)\,(2\Phi(s_n + \sqrt{1+\rho^2} z) - 1)^{2K_n} dz$.
# Middle, dashed: comparison of the two neighbours alone, $\Phi(s_n(2u-1) / \sqrt{2 + \rho^2(1 - 6u + 6u^2)})$. Middle: off-grid lag $\theta = (k_0 + u)\Delta$, $\Delta = 1$ s: $P(\hat\theta = (k_0+1)\Delta)$
# against $u$. Right: errors $(\hat\theta - \theta)/\Delta$ and $(\tilde\theta - \theta)/\Delta$ pooled over $u$.
# The interpolated estimator divides by $U(k) + U(k+1)$, which is close to zero when the signal is weak, so we
# report the median absolute error beside the root mean square error.

# %%
E3 = json.loads((RES / "E3.json").read_text())
ns, rhos, P3 = np.array(E3["params"]["n"]), E3["params"]["rho"], E3["params"]["paths"]


def wilson(p, n, z=1.96):
    c = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    w = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return c - w, c + w


def p_exact(s, K, rho):
    """Gaussian approximation of P(theta_hat = theta): U(theta) beats the 2K other candidates in absolute value."""
    f = lambda z: stats.norm.pdf(z) * (2 * stats.norm.cdf(abs(s + np.sqrt(1 + rho**2) * z)) - 1) ** (2 * K)
    return integrate.quad(f, -12, 12, limit=200)[0]


def p_upper(s, u, rho):
    """P(U((k0 + 1) Delta) > U(k0 Delta)) for theta = (k0 + u) Delta, Gaussian approximation."""
    return stats.norm.cdf(s * (2 * u - 1) / np.sqrt(2 + rho**2 * (1 - 6 * u + 6 * u**2)))


A3, T3 = E3["params"]["A"], E3["params"]["T"]
rec = np.array(E3["recovery"])
pred = np.array([[p_exact(r * np.sqrt(n), round(A3 * n / T3), r) for r in rhos] for n in ns])
n_fine = np.geomspace(ns[0], ns[-1], 60)
fig, ax = plt.subplots(1, 3, figsize=(9, 2.8))
for j, rho in enumerate(rhos):
    lo, hi = wilson(rec[:, j], P3)
    ax[0].errorbar(ns, rec[:, j], yerr=np.clip([rec[:, j] - lo, hi - rec[:, j]], 0, None), fmt="o", ms=3, color=f"C{j}",
                   label=rf"$\rho$ = {rho}")
    ax[0].plot(n_fine, [p_exact(rho * np.sqrt(n), A3 * n / T3, rho) for n in n_fine], "--", lw=1, color=f"C{j}")
ax[0].set(xscale="log", xlabel="n", ylabel=r"$P(\hat\theta_n = \theta)$")
ax[0].set_xticks(ns, [f"{n:,}" for n in ns], fontsize=7)
ax[0].minorticks_off()
ax[0].legend(fontsize=8)
us = np.array(E3["params"]["u"])
pu = np.array(E3["offgrid"]["p_upper"])
u_fine = np.linspace(0, 1, 101)
s_off = np.array(E3["params"]["rho_offgrid"]) * np.sqrt(E3["params"]["n_offgrid"])
for j, rho in enumerate(E3["params"]["rho_offgrid"]):
    ax[1].plot(us, pu[j], "o", ms=3, color=f"C{j}", label=rf"$\rho$ = {rho}")
    ax[1].plot(u_fine, p_upper(s_off[j], u_fine, rho), "--", lw=1, color=f"C{j}")
ax[1].set(xlabel="u", ylabel=r"$P(\hat\theta = (k_0+1)\Delta)$")
ax[1].legend(fontsize=8)
eh, et = np.array(E3["offgrid"]["err_hat"]), np.array(E3["offgrid"]["err_tilde"])
bins = np.linspace(-1, 1, 41)
r_lo, r_hi = E3["params"]["rho_offgrid"]
ax[2].hist(eh[1].ravel(), bins=bins, alpha=0.5, density=True, label=rf"$\hat\theta$, $\rho$ = {r_hi}")
ax[2].hist(et[1].ravel(), bins=bins, alpha=0.5, density=True, label=rf"$\tilde\theta$, $\rho$ = {r_hi}")
ax[2].hist(et[0].ravel(), bins=bins, histtype="step", density=True, label=rf"$\tilde\theta$, $\rho$ = {r_lo}")
ax[2].set(xlabel=r"error / $\Delta$")
ax[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "02_E3_recovery.pdf")
out["E3"] = {"recovery": E3["recovery"], "s_n": (np.outer(np.sqrt(ns), rhos)).tolist(),
             "offgrid_p_upper": E3["offgrid"]["p_upper"],
             "rmse_hat": np.sqrt((eh**2).mean(axis=(1, 2))).tolist(),
             "rmse_tilde": np.sqrt((et**2).mean(axis=(1, 2))).tolist(),
             "mae_hat": np.median(np.abs(eh), axis=(1, 2)).tolist(),
             "mae_tilde": np.median(np.abs(et), axis=(1, 2)).tolist(),
             "pred_recovery": pred.tolist(), "pred_maxdiff": float(np.abs(pred - rec).max()),
             "pred_p_upper": [p_upper(s_off[j], us, r).tolist() for j, r in enumerate(E3["params"]["rho_offgrid"])],
             "s_offgrid": s_off.tolist(),
             "outside_share": np.mean((np.abs(eh + us[None, :, None]) > 1e-9)
                                      & (np.abs(eh - (1 - us[None, :, None])) > 1e-9), axis=2).tolist(),
             "rmse_hat_rounding": float(np.sqrt(np.mean(np.minimum(us, 1 - us) ** 2))),
             "pred_rmse_tilde": (np.sqrt(np.mean((1 - us) ** 2 + us**2 - 2 * np.array(E3["params"]["rho_offgrid"])[:, None] ** 2
                                                * us**2 * (1 - us) ** 2, axis=1)) / s_off).tolist()}
{k: np.round(out["E3"][k], 3).tolist() for k in ("recovery", "rmse_hat", "rmse_tilde", "mae_hat", "mae_tilde")}

# %% [markdown]
# ## E4 — Detection boundary (from `scripts/run_E4.py`)
# $\rho_n = \rho_0(n/n_0)^{-\gamma}$; colour = frequency of exact recovery. For each $n$, the empirical boundary
# $s_n^*$ is the value of $s_n = \rho_n\sqrt n$ at which recovery crosses 50 % (linear interpolation in $\gamma$).
# The theory predicts $s_n^* \asymp \sqrt{\log n}$ (Gaussian maximum heuristic, $\sqrt{2\log(2K_n+1)}$ with
# $K_n = A/\Delta_n$ candidate lags); the hypercontractivity hint gives only $\log n$. Each curve is fitted
# by one multiplicative constant.

# %%
E4 = json.loads((RES / "E4.json").read_text())
p4 = E4["params"]
n4, g4, r4 = np.array(p4["n"]), np.array(p4["gamma"]), np.array(E4["recovery"])
s_star = []
for i, n in enumerate(n4):
    rr = r4[i]
    k = np.where((rr[:-1] >= 0.5) & (rr[1:] < 0.5))[0]
    if k.size == 0:
        s_star.append(np.nan)
        continue
    k = k[0]
    g = g4[k] + (rr[k] - 0.5) / (rr[k] - rr[k + 1]) * (g4[k + 1] - g4[k])
    s_star.append(p4["rho0"] * (n / p4["n0"]) ** -g * np.sqrt(n))
s_star = np.array(s_star)
K4 = p4["A"] / (p4["T"] / n4)
shapes = {r"$\sqrt{2\log(2K_n+1)}$": np.sqrt(2 * np.log(2 * K4 + 1)), r"$\log n$": np.log(n4)}
ok = np.isfinite(s_star)
fits = {}
for lab, f in shapes.items():
    c = np.sum(s_star[ok] * f[ok]) / np.sum(f[ok] ** 2)
    fits[lab] = (c, float(np.sum((s_star[ok] - c * f[ok]) ** 2)))

fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.0))
im = ax[0].pcolormesh(np.arange(n4.size + 1) - 0.5, np.r_[g4 - 0.025, g4[-1] + 0.025], r4.T, cmap="viridis",
                      vmin=0, vmax=1)
ax[0].set_xticks(range(n4.size), [f"{n:,}" for n in n4], rotation=45, fontsize=7)
ax[0].set(xlabel="n", ylabel=r"$\gamma$", title="frequency of exact recovery")
fig.colorbar(im, ax=ax[0])
ax[1].plot(n4, s_star, "ko", label=r"empirical $s_n^*$")
for (lab, f), ls in zip(shapes.items(), ["-", "--"]):
    ax[1].plot(n4, fits[lab][0] * f, ls, label=f"{fits[lab][0]:.2f} × {lab}")
ax[1].set(xscale="log", xlabel="n", ylabel=r"$s_n^* = \rho_n^*\sqrt{n}$")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "02_E4_boundary.pdf")
out["E4"] = {"s_star": s_star.tolist(), "fits": {k: {"c": v[0], "rss": v[1]} for k, v in fits.items()}}
out["E4"]

# %% [markdown]
# ## E5 — Granger tests across sampling steps
# 100 sessions, each read at every $h$. Lags-only Granger tests with $p = 5$ own lags, both directions, at 5 %:
# synchronous data (prices observed every 0.25 s) and Poisson times with previous tick. Dashed: power from the
# non-central $\chi^2_p(\lambda)$, $\lambda = \frac{T}{h}\frac{R^2}{1-R^2}$, $R^2 = \rho^2\sum_{j=1}^p\varphi(j-\theta/h)^2$
# (lags-only regression without own lags, synchronous data).
# Right: lag read from the cross-correlogram at scale $h$ (argmax $j h$, and the interpolated value), against
# $\hat\theta_n$ from the shifted HY contrast on the same Poisson sessions.

# %%
R5, P_G = 100, 5
pw = {f"{sch} {d}": np.empty((R5, H.size)) for sch in ("sync", "poisson") for d in ("X->Y", "Y->X")}
cc_arg, cc_int, th_hy = np.empty((R5, H.size)), np.empty((R5, H.size)), np.empty(R5)
lags5 = uniform_lag_grid(10.0, 0.1)
for s in range(R5):
    for sch, scheme in (("sync", regular(N0)), ("poisson", poisson(LAM1, LAM2))):
        (tX, X), (tY, Y) = simulate_pair(p_ref, scheme, seed=5000 + s)
        for i, h in enumerate(H):
            rX, rY = returns_on_grid(tX, X, h, 0.0, T), returns_on_grid(tY, Y, h, 0.0, T)
            g = granger_both(rX, rY, P_G)
            pw[f"{sch} X->Y"][s, i] = g["X->Y"]["pvalue"] < 0.05
            pw[f"{sch} Y->X"][s, i] = g["Y->X"]["pvalue"] < 0.05
            if sch == "poisson":
                js, c = cross_correlogram(rX, rY, 5)
                cc_arg[s, i] = argmax_lag(js * h, c)
                cc_int[s, i] = interpolate_lag(js * h, c)
        if sch == "poisson":
            th_hy[s] = argmax_lag(lags5, contrast_hy(tX, X, tY, Y, lags5))


def power_theory(h, p=P_G, alpha=0.05):
    phi = np.clip(1 - np.abs(np.arange(1, p + 1) - THETA / h), 0, None)
    r2 = RHO**2 * np.sum(phi**2)
    lam = (T / h) * r2 / (1 - r2)
    return stats.ncx2.sf(stats.chi2.ppf(1 - alpha, p), p, lam) if lam > 0 else alpha


fig, ax = plt.subplots(1, 2, figsize=(9, 2.9))
for (k, v), st in zip(pw.items(), ["C0o-", "C0s:", "C1o-", "C1s:"]):
    ax[0].plot(H, v.mean(0), st, ms=3, label=k)
ax[0].plot(H, [power_theory(h) for h in H], "k--", lw=1, label="theory X->Y (sync, no own lags)")
ax[0].axhline(0.05, color="0.6", lw=0.8)
ax[0].set(xscale="log", xlabel="h (s)", ylabel="rejection rate at 5 %", title=f"Granger, p = {P_G}")
ax[0].legend(fontsize=7)
for a, lab, col in ((cc_arg, "correlogram argmax", "C2"), (cc_int, "correlogram interpolated", "C3")):
    b = band(a)
    ax[1].plot(H, b[1], "o-", ms=3, color=col, label=lab)
    ax[1].fill_between(H, b[0], b[2], color=col, alpha=0.15)
b = band(th_hy)
ax[1].axhspan(b[0], b[2], color="0.85", label=r"$\hat\theta_n$ (shifted HY): 10–90 %")
ax[1].axhline(THETA, color="k", ls=":", lw=1)
ax[1].set(xscale="log", xlabel="h (s)", ylabel="estimated lag (s)", title="Poisson times, previous tick")
ax[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "02_E5_granger.pdf")
out["E5"] = {"h": H.tolist(), "p": P_G, "sessions": R5, **{f"power {k}": v.mean(0).tolist() for k, v in pw.items()},
             "power_theory": [float(power_theory(h)) for h in H],
             "cc_argmax_median": np.median(cc_arg, 0).tolist(), "cc_interp_median": np.median(cc_int, 0).tolist(),
             "theta_hat_hy_median": float(np.median(th_hy))}
{k: np.round(v, 2).tolist() for k, v in out["E5"].items() if k.startswith("power")}

# %% [markdown]
# ## E6 — Robustness (from `scripts/run_E6.py`)
# One factor at a time around the reference (Poisson times, shifted HY, lag grid step 0.1 s), for a strong
# ($\rho = 0.6$) and a weak ($\rho = 0.1$) correlation, on raw and pre-averaged prices (blocks of 4 observations).
# Hypotheses: (i) independent i.i.d. noise does not move the peak but makes $\hat\theta$ more variable;
# (ii) a common stochastic volatility does not move the peak, only its height
# ($E[U(\theta)] = \rho\sigma_1\sigma_2\int_0^T v_t\,dt$). Recovery: $|\hat\theta - \theta| \le 0.5$ s.
# Top rows: median and 10–90 % range of $\hat\theta$; bottom row: recovery rate.

# %%
E6 = json.loads((RES / "E6.json").read_text())
p6 = E6["params"]
xlabels = {"noise": r"noise $\sigma_\varepsilon$ / per-observation sd", "volvol": "stationary sd of v",
           "lam2": r"$\lambda_2$ ($\lambda_1$ = 1)"}
summary = {}
fig, ax = plt.subplots(3, 3, figsize=(9, 6.4), sharex="col")
for r_i, rho in enumerate(p6["rho"]):
    summary[str(rho)] = {}
    for c, (factor, levels) in enumerate(p6["settings"].items()):
        r = E6["results"][str(rho)][factor]
        summary[str(rho)][factor] = {}
        for kind, col in (("", "C0"), ("_pre", "C1")):
            th, hgt = np.array(r["theta_hat" + kind]), np.array(r["height" + kind])
            rec = (np.abs(th - p6["theta"]) <= 0.5).mean(1)
            lab = f"{'pre-averaged' if kind else 'raw'}, rho = {rho}"
            x = np.arange(len(levels)) + (0.08 if kind else -0.08)
            b = band(th, axis=1)
            ax[r_i, c].errorbar(x, b[1], yerr=[b[1] - b[0], b[2] - b[1]], fmt="o", color=col, label=lab)
            ax[2, c].plot(np.arange(len(levels)), rec, "o-" if r_i == 0 else "s--", color=col, label=lab)
            summary[str(rho)][factor]["pre" if kind else "raw"] = {
                "median": np.median(th, 1).tolist(), "bias": (th.mean(1) - p6["theta"]).tolist(),
                "sd": th.std(1, ddof=1).tolist(), "iqr": (np.percentile(th, 75, 1) - np.percentile(th, 25, 1)).tolist(),
                "recovery": rec.tolist(), "height_mean": hgt.mean(1).tolist(), "height_sd": hgt.std(1, ddof=1).tolist()}
        ax[r_i, c].axhline(p6["theta"], color="k", ls=":", lw=1)
        ax[r_i, c].set_title(rf"$\rho$ = {rho}", fontsize=9)
        ax[2, c].set_xticks(range(len(levels)), levels)
        ax[2, c].set_xlabel(xlabels[factor])
for r_i in range(2):
    ax[r_i, 0].set_ylabel(r"$\hat\theta$ (s)")
ax[2, 0].set_ylabel("recovery rate")
ax[0, 0].legend(fontsize=7)
ax[2, 0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "02_E6_robustness.pdf")
out["E6"] = summary
{rho: {f: {k: np.round(v["recovery"], 2).tolist() for k, v in d.items()} for f, d in sm.items()}
 for rho, sm in summary.items()}

# %% [markdown]
# Peak height under a common stochastic volatility ($\rho = 0.6$, raw prices): the mean stays near 1 and the
# spread grows with the volatility of volatility, as $\int_0^T v_t\,dt / T$ varies from path to path.

# %%
{k: np.round(summary["0.6"]["volvol"]["raw"][k], 3).tolist() for k in ("median", "sd", "height_mean", "height_sd")}

# %%
(RES / "02_simulation.json").write_text(json.dumps(out, indent=1))
