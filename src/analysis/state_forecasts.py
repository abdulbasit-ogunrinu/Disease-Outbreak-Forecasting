"""State-level 4- and 8-week forecasts and population-adjusted burden.

The eight states with the largest confirmed burden over 2021-2026 are modelled
individually with SARIMA(1,1,1)(0,0,1,52) on weekly confirmed cases. Forecasts
are produced from 2026 W48 for the next eight epidemiological weeks: W49-W53
of 2026 and W1-W3 of 2027 (2026 has 53 ISO weeks). For reference the table
also records the 2026 year-to-date confirmed rate per 100,000 residents
(2022 NPC/NBS projection).

Outputs
-------
outputs/forecasts/state_forecasts_8w.csv
outputs/tables/state_forecast_summary.csv
outputs/figures/fig_state_forecasts.png
"""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from config import (FORECASTS, PALETTE, TABLES, load_national, load_population,
                    load_state, save_fig, setup_style)

warnings.filterwarnings("ignore")

SEASON = 52
STEPS = 8
TOP_N = 8


def sarima_state(y: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Fit a state SARIMA and return mean/lower/upper; fall back if needed."""
    try:
        res = SARIMAX(y, order=(1, 1, 1), seasonal_order=(0, 0, 1, SEASON),
                      trend="n", enforce_stationarity=False,
                      enforce_invertibility=False).fit(disp=False, maxiter=80)
        fc = res.get_forecast(steps=steps)
        mean = np.clip(np.asarray(fc.predicted_mean, dtype=float), 0, None)
        ci = np.asarray(fc.conf_int(alpha=0.05), dtype=float)
        return mean, np.clip(ci[:, 0], 0, None), np.clip(ci[:, 1], 0, None), "SARIMA(1,1,1)(0,0,1,52)"
    except Exception:
        # Fallback for a sparse state: seasonal naive with a widening interval.
        # This is recorded in the output rather than hidden.
        hist = list(np.asarray(y, dtype=float))
        mean = []
        for h in range(1, steps + 1):
            idx = len(hist) - SEASON + ((h - 1) % SEASON)
            mean.append(hist[idx] if 0 <= idx < len(hist) else float(np.mean(hist[-8:])))
        mean = np.asarray(mean, dtype=float)
        sd = float(np.nanstd(np.diff(np.asarray(y, dtype=float), n=1))) or 3.0
        band = 1.96 * sd * np.sqrt(np.arange(1, steps + 1))
        return mean, np.clip(mean - band, 0, None), mean + band, "seasonal naive fallback"


def main() -> None:
    st = load_state()
    nat = load_national()
    pop = load_population()[["state", "population_2022"]]

    agg = (st.groupby("state", as_index=False)["confirmed_clean"].sum()
             .rename(columns={"confirmed_clean": "confirmed_total_2021_2026"}))
    agg = agg.sort_values("confirmed_total_2021_2026", ascending=False).reset_index(drop=True)
    top = agg.head(TOP_N)["state"].tolist()

    last_date = nat["week_start"].iloc[-1]
    dates = pd.date_range(last_date + pd.Timedelta(weeks=1), periods=STEPS, freq="W-MON")
    iso = dates.isocalendar()

    rows, summary = [], []
    for rank, state in enumerate(top, start=1):
        g = (st[st["state"] == state].sort_values(["epi_year", "epi_week"]))
        y = g["confirmed_clean"].to_numpy(dtype=float)
        mean, lo, hi, model = sarima_state(y, STEPS)
        for h in range(1, STEPS + 1):
            rows.append({
                "state": state, "rank": rank, "horizon": h,
                "target_year": int(iso.year[h - 1]), "target_week": int(iso.week[h - 1]),
                "target_week_start": dates[h - 1].date().isoformat(),
                "forecast_confirmed": round(float(mean[h - 1]), 2),
                "lower_95": round(float(lo[h - 1]), 2),
                "upper_95": round(float(hi[h - 1]), 2),
                "model": model,
            })
        ytd26 = (st[(st["state"] == state) & (st["epi_year"] == 2026)]["confirmed_clean"].sum())
        tot = float(agg.loc[agg["state"] == state, "confirmed_total_2021_2026"].iloc[0])
        summary.append({
            "rank": rank, "state": state, "confirmed_total_2021_2026": int(round(tot)),
            "confirmed_2026_w1_w48": int(round(ytd26)),
            "forecast_w49_w52_2026": round(float(mean[:4].sum()), 1),
            "forecast_w53_2026_w1_w3_2027": round(float(mean[4:].sum()), 1),
            "forecast_next_8w": round(float(mean.sum()), 1),
            "model": model,
        })

    fc = pd.DataFrame(rows)
    fc.to_csv(FORECASTS / "state_forecasts_8w.csv", index=False)
    summ = pd.DataFrame(summary).merge(pop, on="state", how="left")
    summ["confirmed_rate_2026_per_100k"] = (summ["confirmed_2026_w1_w48"]
                                            / summ["population_2022"] * 100000).round(2)
    summ = summ.sort_values("forecast_next_8w", ascending=False).reset_index(drop=True)
    summ.to_csv(TABLES / "state_forecast_summary.csv", index=False)
    print(summ.to_string(index=False))

    # Figure: small multiples of the top six states, last 52 weeks + forecast.
    setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=False)
    for ax, state in zip(axes.ravel(), top[:6]):
        g = (st[st["state"] == state].sort_values(["epi_year", "epi_week"]))
        g = g.tail(52)
        ax.plot(g["week_start"], g["confirmed_clean"], color=PALETTE["brown"], lw=1.5, label="Reported")
        f = fc[fc["state"] == state]
        xf = pd.to_datetime(f["target_week_start"])
        ax.plot(xf, f["forecast_confirmed"], color=PALETTE["orange"], marker="o", ms=3, lw=1.8, label="SARIMA forecast")
        ax.fill_between(xf, f["lower_95"], f["upper_95"], color=PALETTE["orange"], alpha=0.18, label="95% interval")
        ax.axvline(last_date, color=PALETTE["amber"], ls="--", lw=1)
        ax.set_title(state, fontsize=10)
        ax.tick_params(axis="x", labelsize=7, rotation=25)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.suptitle("State confirmed cases: last 52 weeks and 8-week SARIMA forecasts from 2026 W48",
                 fontweight="bold", y=1.02)
    save_fig(fig, "fig_state_forecasts.png")


if __name__ == "__main__":
    main()
