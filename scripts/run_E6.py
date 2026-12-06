"""E6: robustness of the shifted Hayashi-Yoshida estimator on Poisson times, one factor at a time
around the reference values: microstructure noise, common stochastic volatility (Heston), unequal
intensities, for a strong (reference) and a weak correlation. Each setting is estimated on raw prices
and on pre-averaged prices.
Writes results/E6.json (theta_hat and normalised peak height per path).
"""

import time

from _mc import pmap, save, seed  # sets BLAS threads before numpy loads

import numpy as np
from leadlag.estimators import argmax_lag, contrast_hy, pre_average
from leadlag.grids import uniform_lag_grid
from leadlag.sim import ModelParams, add_noise, daily_vol_to_sigma, heston_vol, poisson, simulate_pair

T, THETA = 23_400.0, 2.0
RHOS = [0.6, 0.1]                      # reference and weak signal
SIG = daily_vol_to_sigma(0.01, T)
LAM1, LAM2 = 1.0, 0.5
LAGS = uniform_lag_grid(10.0, 0.1)
KAPPA = 1 / 1800                       # mean reversion of v: 30 min
K_PRE = 4                              # observations per pre-averaging block
PATHS = 200

# factor -> list of levels; each level changes one thing from the reference
SETTINGS = {
    "noise": [0.0, 0.5, 1.0, 2.0, 4.0],        # sigma_eps in units of the per-observation sd of X
    "volvol": [0.0, 0.25, 0.5, 1.0],           # stationary sd of v (mean of v = 1)
    "lam2": [1.0, 0.5, 0.1, 0.02],             # intensity of Y, lam1 = 1
}


def one_path(args):
    rho, factor, level, s = args
    lam2 = level if factor == "lam2" else LAM2
    vol = None
    if factor == "volvol" and level > 0:
        vol = heston_vol(KAPPA, level * np.sqrt(2 * KAPPA))
    (tX, X), (tY, Y) = simulate_pair(ModelParams(SIG, SIG, rho, THETA, T), poisson(LAM1, lam2), seed=s, vol=vol)
    if factor == "noise" and level > 0:
        rng = np.random.default_rng(s + 1)
        eps = level * SIG * np.sqrt(1 / LAM1)
        X, Y = add_noise(X, eps, rng), add_noise(Y, eps, rng)
    scale = rho * SIG**2 * T
    out = []
    for xs, ys in (((tX, X), (tY, Y)), (pre_average(tX, X, K_PRE), pre_average(tY, Y, K_PRE))):
        U = contrast_hy(*xs, *ys, LAGS)
        out += [argmax_lag(LAGS, U), float(np.max(np.abs(U)) / scale)]
    return out


def main():
    t0 = time.time()
    out = {"params": {"T": T, "theta": THETA, "rho": RHOS, "sigma": SIG, "lam1": LAM1, "lam2": LAM2,
                      "lag_step": 0.1, "max_lag": 10.0, "kappa": KAPPA, "k_pre": K_PRE, "paths": PATHS,
                      "settings": SETTINGS}, "results": {}}
    for r_i, rho in enumerate(RHOS):
        res = out["results"][str(rho)] = {}
        for f_i, (factor, levels) in enumerate(SETTINGS.items()):
            jobs = [(rho, factor, lv, seed(6, r_i, f_i, l_i, k)) for l_i, lv in enumerate(levels) for k in range(PATHS)]
            r = np.array(pmap(one_path, jobs)).reshape(len(levels), PATHS, 4)
            res[factor] = {"theta_hat": r[..., 0].tolist(), "height": r[..., 1].tolist(),
                           "theta_hat_pre": r[..., 2].tolist(), "height_pre": r[..., 3].tolist()}
            ok = lambda th: np.mean(np.abs(th - THETA) <= 0.5, axis=1).round(2).tolist()
            print(f"rho={rho}", factor, "recovery raw / pre:", ok(r[..., 0]), ok(r[..., 2]), f"{time.time() - t0:.0f} s")
    out["seconds"] = time.time() - t0
    save("E6", out)


if __name__ == "__main__":
    main()
