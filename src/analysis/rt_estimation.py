"""Time-varying reproduction number Rt for Lassa fever in Nigeria.

Implements the renewal-equation estimator of Cori et al. (2013, EpiEstim) in
Python. For each week t the estimate over a trailing window of 4 weeks is the
posterior mean of

    Rt | I, w ~ Gamma(a0 + sum_{s in window} I_s,  b0 + sum_{s in window} Lambda_s)
    Lambda_s  = sum_{k>=1} w_k I_{s-k}

with serial interval weights w_k taken from a discretised gamma distribution
(mean 12 days, SD 5 days -> 1.71 weeks, 0.71 weeks, k = 1..10 weeks) and a
weakly informative Gamma(a0=1, b0=1) prior (prior mean Rt = 1). The same
analysis can be run in R with EpiEstim using R/rt_epiestim.R.

Outputs
-------
outputs/tables/rt_national_weekly.csv
outputs/figures/fig_rt_national.png
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

from config import PALETTE, TABLES, load_national, save_fig, setup_style

PRIOR_MEAN = 1.0
PRIOR_SD = 1.0
SI_MEAN_WEEKS = 12.0 / 7.0
SI_SD_WEEKS = 5.0 / 7.0
MAX_LAG = 10
WINDOW = 4

# Gamma(shape, rate) parameterisation used by EpiEstim.
PRIOR_SHAPE = (PRIOR_MEAN / PRIOR_SD) ** 2
PRIOR_RATE = PRIOR_MEAN / PRIOR_SD ** 2


def discretise_serial_interval(mean_w: float = SI_MEAN_WEEKS, sd_w: float = SI_SD_WEEKS,
                               max_lag: int = MAX_LAG) -> np.ndarray:
    """Discretised gamma serial interval on lags 1..max_lag weeks."""
    shape = (mean_w / sd_w) ** 2
    scale = sd_w ** 2 / mean_w
    edges = np.arange(0.5, max_lag + 1.5, 1.0)
    cdf = stats.gamma.cdf(edges, a=shape, scale=scale)
    w = np.diff(cdf)
    return w / w.sum()


def estimate_rt(incidence: np.ndarray, window: int = WINDOW) -> pd.DataFrame:
    w = discretise_serial_interval()
    n = len(incidence)
    lam = np.zeros(n)
    for t in range(n):
        for k in range(1, MAX_LAG + 1):
            if t - k >= 0:
                lam[t] += w[k - 1] * incidence[t - k]
    rows = []
    for t in range(n):
        sl = slice(max(0, t - window + 1), t + 1)
        sum_i = float(np.nansum(incidence[sl]))
        sum_lam = float(np.nansum(lam[sl]))
        if sum_lam <= 1e-9:
            rows.append({"rt_mean": np.nan, "rt_median": np.nan, "rt_lower": np.nan,
                         "rt_upper": np.nan, "p_rt_gt_1": np.nan, "lambda": sum_lam})
            continue
        a = PRIOR_SHAPE + sum_i
        b = PRIOR_RATE + sum_lam
        rows.append({
            "rt_mean": a / b,
            "rt_median": stats.gamma.ppf(0.5, a=a, scale=1.0 / b),
            "rt_lower": stats.gamma.ppf(0.025, a=a, scale=1.0 / b),
            "rt_upper": stats.gamma.ppf(0.975, a=a, scale=1.0 / b),
            "p_rt_gt_1": float(stats.gamma.sf(1.0, a=a, scale=1.0 / b)),
            "lambda": sum_lam,
        })
    return pd.DataFrame(rows)


def main() -> None:
    df = load_national()
    incidence = df["confirmed_clean"].fillna(0).to_numpy(dtype=float)
    rt = estimate_rt(incidence)
    out = pd.concat([df[["epi_year", "epi_week", "week_start", "confirmed_clean"]].reset_index(drop=True), rt], axis=1)
    out = out.rename(columns={"confirmed_clean": "incidence"})
    for c in ["rt_mean", "rt_median", "rt_lower", "rt_upper", "p_rt_gt_1", "lambda"]:
        out[c] = out[c].astype(float).round(3)
    out["rt_above_1"] = out["rt_lower"] > 1
    out.to_csv(TABLES / "rt_national_weekly.csv", index=False)

    recent = out.dropna(subset=["rt_mean"]).tail(1).iloc[0]
    print(f"latest Rt (2026 W48): mean {recent['rt_mean']:.2f}, 95% CrI {recent['rt_lower']:.2f}-{recent['rt_upper']:.2f}")
    print("weeks with Rt lower bound > 1:",
          int(out["rt_above_1"].sum()), "of", int(out["rt_mean"].notna().sum()))
    peak = out.loc[out["rt_mean"].idxmax()]
    print(f"highest Rt estimate: {peak['rt_mean']:.2f} in {int(peak['epi_year'])} W{int(peak['epi_week'])}")

    setup_style()
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.fill_between(out["week_start"], out["rt_lower"], out["rt_upper"],
                    color=PALETTE["orange"], alpha=0.22, label="95% credible interval")
    ax.plot(out["week_start"], out["rt_mean"], color=PALETTE["amber"], lw=1.8, label="Posterior mean Rt (4-week window)")
    ax.axhline(1.0, color=PALETTE["brown"], ls="--", lw=1.2)
    ax.set_ylabel("Effective reproduction number Rt")
    ax.set_xlabel("Week")
    ax.set_ylim(0, min(4.0, float(np.nanpercentile(out["rt_upper"], 99)) * 1.1))
    ax.set_title("Time-varying reproduction number of Lassa fever in Nigeria, 2021–2026")
    ax.legend(loc="upper right")
    save_fig(fig, "fig_rt_national.png")


if __name__ == "__main__":
    main()
