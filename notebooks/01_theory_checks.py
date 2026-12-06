# %% [markdown]
# # 01 — Theory checks
#
# Closed-form predictions of the lead-lag model against simulation:
# 1. hat shape of the synchronous contrast and plateau of the asynchronous (shifted Hayashi-Yoshida) contrast;
# 2. Wald statistic of the Granger test for the lag-1 coefficient against its approximation;
# 3. size of the Granger tests in both directions;
# 4. peak p-value by circular shift under the null of no link.
#
# Model: $X_t = \sigma_1 W^1_t$, $Y_t = \sigma_2 W^2_{t-\theta}$, $d\langle W^1, W^2\rangle_t = \rho\,dt$.
# Outputs: `figures/01_*.pdf`, `results/01_theory_checks.json`.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from leadlag.estimators import contrast_hy, contrast_sync
from leadlag.granger import granger_wald, returns_on_grid, wald_lag1_theory
from leadlag.grids import uniform_lag_grid
from leadlag.significance import peak_pvalue
from leadlag.sim import ModelParams, poisson, regular, simulate_pair

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
out = {}

# %% [markdown]
# ## 1. Contrast shape
# Synchronous grid of step $\Delta$: $E[U_n(k\Delta)] = \rho\sigma_1\sigma_2 T\,\varphi((k\Delta - \theta)/\Delta)$
# with $\varphi(x) = (1-|x|)_+$. Asynchronous Poisson times: for fixed times, $U_n(\vartheta)$ is piecewise
# constant in $\vartheta$ (an overlapping pair still overlaps after a small shift); averaged over the random
# times, the peak at $\theta$ is smooth, with a width of the order of the mean durations.

# %%
T, rho, theta, Delta, reps = 100.0, 0.7, 2.4, 1.0, 400
p = ModelParams(1.0, 1.0, rho, theta, T)
ks = np.arange(-2, 7)
U_sync = np.mean([contrast_sync(*(np.diff(z[1]) for z in simulate_pair(p, regular(int(T / Delta)), seed=s)), ks)
                  for s in range(reps)], axis=0)
hat = rho * T * np.clip(1 - np.abs(ks * Delta - theta) / Delta, 0, None)

lags = uniform_lag_grid(6.0, 0.05) + 2.0
U_hy = np.mean([contrast_hy(*sum(simulate_pair(p, poisson(2.0, 1.0), seed=s), ()), lags) for s in range(reps)],
               axis=0)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
ax[0].plot(ks * Delta, hat, "k-", label="theory")
ax[0].plot(ks * Delta, U_sync, "o", label=f"mean of {reps} paths")
ax[0].set(xlabel=r"$k\Delta$ (s)", ylabel=r"$U_n$", title=r"synchronous, $\Delta = 1$ s")
ax[1].plot(lags, U_hy)
ax[1].axvline(theta, color="k", ls=":")
ax[1].set(xlabel=r"$\vartheta$ (s)", title=r"shifted HY, Poisson $\lambda = (2, 1)$")
ax[0].legend()
fig.tight_layout()
fig.savefig(FIG / "01_contrast_shape.pdf")
out["contrast_shape"] = {"max_abs_dev_sync_over_peak": float(np.max(np.abs(U_sync - hat)) / (rho * T)),
                         "hy_argmax": float(lags[np.argmax(U_hy)])}
out["contrast_shape"]

# %% [markdown]
# ## 2. Wald statistic for the lag-1 coefficient
# Regression of $r^Y_i$ on $(r^X_i, r^X_{i-1})$, $0 < \theta < h$. Approximation of the Wald statistic:
# $\frac{T}{h}\,\frac{\rho^2(\theta/h)^2}{1-\kappa_h}$, $\kappa_h = \rho^2[(1-\theta/h)^2 + (\theta/h)^2]$.
# The mean of a non-central $\chi^2(1)$ is $1 + \lambda$, so we compare mean(W) − 1 with the formula,
# without and with own lags of $r^Y$.

# %%
T, h, rho, reps = 2000.0, 1.0, 0.6, 150
us = np.array([0.1, 0.25, 0.4, 0.6, 0.8])
theo, sim_no_own, sim_own = [], [], []
for u in us:
    p = ModelParams(1.0, 1.0, rho, u * h, T)
    w0, w1 = [], []
    for s in range(reps):
        (tX, X), (tY, Y) = simulate_pair(p, regular(20_000), seed=s)
        rX, rY = returns_on_grid(tX, X, h, 0.0, T), returns_on_grid(tY, Y, h, 0.0, T)
        w0.append(granger_wald(rY, rX, p=1, own_lags=False)["wald"])
        w1.append(granger_wald(rY, rX, p=1, own_lags=True)["wald"])
    theo.append(wald_lag1_theory(T, h, rho, u * h))
    sim_no_own.append(np.mean(w0) - 1)
    sim_own.append(np.mean(w1) - 1)

fig, ax = plt.subplots(figsize=(4.5, 3.2))
ax.plot(us, theo, "k-", label="approximation")
ax.plot(us, sim_no_own, "o", label="simulated, no own lags")
ax.plot(us, sim_own, "s", mfc="none", label="simulated, with own lag")
ax.set(xlabel=r"$\theta / h$", ylabel="mean(W) − 1")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "01_wald_vs_theory.pdf")
out["wald"] = {"theta_over_h": us.tolist(), "theory": theo, "sim_no_own_lags": sim_no_own,
               "sim_with_own_lag": sim_own}
out["wald"]

# %% [markdown]
# ## 3. Size of the Granger tests ($p = 5$)
# Y does not cause X in the model. Rejection rate at 5 % of "Y → X" with and without the same-period term
# $r^Y_i$; and of "X → Y" (same-period term, no own lags) when $\theta = 0$.

# %%
T, h, rho, reps = 2000.0, 1.0, 0.6, 300
rej = {"Y->X contemporaneous": [], "Y->X lags only": [], "X->Y at theta=0": []}
for s in range(reps):
    for th in (0.4, 0.0):
        (tX, X), (tY, Y) = simulate_pair(ModelParams(1.0, 1.0, rho, th, T), regular(20_000), seed=s)
        rX, rY = returns_on_grid(tX, X, h, 0.0, T), returns_on_grid(tY, Y, h, 0.0, T)
        if th:
            rej["Y->X contemporaneous"].append(granger_wald(rX, rY, 5, contemporaneous=True)["pvalue"] < 0.05)
            rej["Y->X lags only"].append(granger_wald(rX, rY, 5, contemporaneous=False)["pvalue"] < 0.05)
        else:
            rej["X->Y at theta=0"].append(granger_wald(rY, rX, 5, own_lags=False)["pvalue"] < 0.05)
out["granger_size"] = {k: float(np.mean(v)) for k, v in rej.items()}
out["granger_size"]

# %% [markdown]
# ## 4. Peak p-value under the null of no link
# $\rho = 0$: the p-value from circular shifts of Y should be uniform on (0, 1].

# %%
T, reps = 600.0, 200
lags = uniform_lag_grid(5.0, 0.5)
p = ModelParams(1.0, 1.0, 0.0, 1.0, T)
pv = np.array([peak_pvalue(*sum(simulate_pair(p, poisson(2.0, 1.0), seed=s), ()), lags, 0.0, T, min_shift=20.0)[0]
               for s in range(reps)])
fig, ax = plt.subplots(figsize=(4.5, 3.2))
ax.hist(pv, bins=10, range=(0, 1), density=True)
ax.axhline(1, color="k", ls=":")
ax.set(xlabel="peak p-value", ylabel="density", title=r"$\rho = 0$, 29 shifts")
fig.tight_layout()
fig.savefig(FIG / "01_peak_pvalue_null.pdf")
out["peak_pvalue_null"] = {"mean": float(pv.mean()), "rejection_at_0.1": float(np.mean(pv <= 0.1))}
out["peak_pvalue_null"]

# %%
(RES / "01_theory_checks.json").write_text(json.dumps(out, indent=2))
