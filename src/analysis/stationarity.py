"""Stationarity diagnostics for the national weekly Lassa fever series.

Outputs
-------
outputs/tables/stationarity_tests.csv
outputs/figures/fig_acf_pacf.png
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller, kpss
import matplotlib.pyplot as plt

from config import PALETTE, TABLES, load_national, save_fig, setup_style


def tests_for(series: pd.Series, label: str) -> list[dict]:
    rows = []
    for transform, s in [
        ("level", series),
        ("first_difference", series.diff()),
        ("seasonal_difference_lag52", series.diff(52)),
        ("first_and_seasonal_difference", series.diff().diff(52)),
    ]:
        s = s.dropna()
        adf_stat, adf_p, lags, nobs, *_ = adfuller(s, autolag="AIC")
        try:
            kpss_stat, kpss_p, *_ = kpss(s, regression="c", nlags="auto")
        except Exception:
            kpss_stat, kpss_p = np.nan, np.nan
        rows.append({
            "series": label, "transform": transform, "n_series": int(len(s)),
            "n": int(nobs),  # observations used in the ADF regression (after lag adjustment)
            "adf_stat": round(adf_stat, 3), "adf_lags": int(lags), "adf_p": round(adf_p, 4),
            "adf_5pct_stationary": adf_p < 0.05,
            "kpss_stat": round(kpss_stat, 3), "kpss_p": round(kpss_p, 3),
            "kpss_5pct_stationary": kpss_p > 0.05,
        })
    return rows


def main() -> None:
    setup_style()
    df = load_national()
    y = df["confirmed_clean"].astype(float)
    rows = tests_for(y, "confirmed_weekly")
    rows += tests_for(df["suspected_clean"].astype(float), "suspected_weekly")
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "stationarity_tests.csv", index=False)
    print(out.to_string(index=False))

    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5))
    plot_acf(y, ax=axes[0, 0], lags=60, color=PALETTE["amber"], title="ACF: confirmed cases (level)")
    plot_pacf(y, ax=axes[0, 1], lags=60, color=PALETTE["amber"], method="ywm", title="PACF: confirmed cases (level)")
    plot_acf(y.diff().dropna(), ax=axes[1, 0], lags=60, color=PALETTE["orange"], title="ACF: first difference")
    plot_pacf(y.diff().dropna(), ax=axes[1, 1], lags=60, color=PALETTE["orange"], method="ywm", title="PACF: first difference")
    for ax in axes.ravel():
        ax.set_xlabel("Lag (weeks)")
        ax.grid(alpha=0.25)
    fig.suptitle("Autocorrelation and partial autocorrelation of weekly confirmed cases, 2021–2026", fontweight="bold")
    save_fig(fig, "fig_acf_pacf.png")


if __name__ == "__main__":
    main()
