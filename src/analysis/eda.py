"""Descriptive analysis of the national and state Lassa fever series.

Outputs
-------
outputs/tables/national_annual_summary.csv
outputs/tables/national_peaks.csv
outputs/tables/seasonality_by_week.csv
outputs/tables/state_burden_summary.csv        (when state data exist)
outputs/figures/fig_national_curve.png
outputs/figures/fig_annual_summary.png
outputs/figures/fig_seasonality.png
outputs/figures/fig_state_ranking.png          (when state data exist)
outputs/figures/fig_top_states_curves.png      (when state data exist)
outputs/figures/fig_map_confirmed_rate.png     (when state data exist)
"""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (PALETTE, PROCESSED, STATES, TABLES, FIGURES, load_geojson,
                    load_national, load_population, load_state, save_fig,
                    setup_style)


def national_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows, peaks = [], []
    for year, g in df.groupby("epi_year"):
        peak = g.loc[g["confirmed_clean"].idxmax()]
        conf_sum = int(g["confirmed_clean"].sum())
        conf_cum = int(g["cum_confirmed_reported"].dropna().iloc[-1])
        death_sum = int(g["deaths_clean"].sum())
        death_cum = int(g["cum_deaths_reported"].dropna().iloc[-1])
        rows.append({
            "epi_year": int(year),
            "weeks_in_window": int(len(g)),
            "weeks_with_report": int(g["report_available"].sum()),
            "confirmed_sum_weekly": conf_sum,
            "confirmed_cumulative_last": conf_cum,
            "suspected_sum_weekly": int(g["suspected_clean"].sum()),
            "deaths_sum_weekly": death_sum,
            "deaths_cumulative_last": death_cum,
            "cfr_weekly_pct": round(100 * death_sum / max(1, conf_sum), 1),
            "cfr_cumulative_pct": round(100 * death_cum / max(1, conf_cum), 1),
            "imputed_weeks_confirmed": int((g["confirmed_source"] == "imputed_from_cumulative").sum()),
            "peak_week": int(peak["epi_week"]),
            "peak_confirmed": int(peak["confirmed_clean"]),
        })
        peaks.append({
            "epi_year": int(year), "peak_week": int(peak["epi_week"]),
            "peak_week_start": peak["week_start"].date().isoformat(),
            "peak_confirmed": int(peak["confirmed_clean"]),
            "peak_suspected": int(peak["suspected_clean"]),
            "peak_deaths": int(peak["deaths_clean"]),
            "peak_month": peak["week_start"].strftime("%B"),
        })
    annual = pd.DataFrame(rows)
    peaks = pd.DataFrame(peaks)

    complete = df[df["epi_year"].between(2021, 2025)].copy()
    season = (complete.groupby("epi_week")
              .agg(mean_confirmed=("confirmed_clean", "mean"),
                   mean_suspected=("suspected_clean", "mean"),
                   years=("epi_year", "nunique"))
              .reset_index())
    season["mean_confirmed"] = season["mean_confirmed"].round(2)
    season["mean_suspected"] = season["mean_suspected"].round(1)
    return annual, peaks, season


def state_tables(st: pd.DataFrame) -> pd.DataFrame:
    pop = load_population()[["state", "population_2022"]]
    st = st.copy()
    st["state_base"] = st["state"].str.replace(r"__dup\d+$", "", regex=True)
    out = []
    for state, g in st.groupby("state_base"):
        g = g.sort_values(["epi_year", "epi_week"])
        ytd26 = g[g["epi_year"] == 2026]
        ytd25 = g[g["epi_year"] == 2025]
        out.append({
            "state": state,
            "confirmed_2021_2025": int(g[g["epi_year"].between(2021, 2025)]["cur_confirmed"].sum()),
            "confirmed_2026_ytd": int(ytd26["cur_confirmed"].sum()),
            "confirmed_2025_total": int(ytd25["cur_confirmed"].sum()),
            "suspected_2026_ytd": int(ytd26["cur_suspected"].sum()),
            "deaths_2026_ytd": int(ytd26["cur_deaths"].sum()),
            "weeks_with_clean_table_2026": int(ytd26["report_ok"].sum()),
        })
    burden = pd.DataFrame(out)
    burden["share_confirmed_2026_pct"] = (100 * burden["confirmed_2026_ytd"]
                                          / max(1, burden["confirmed_2026_ytd"].sum())).round(1)
    burden["share_confirmed_2021_2025_pct"] = (100 * burden["confirmed_2021_2025"]
                                               / max(1, burden["confirmed_2021_2025"].sum())).round(1)
    burden = burden.merge(pop, on="state", how="left")
    burden["confirmed_rate_2026_per_100k"] = (burden["confirmed_2026_ytd"]
                                              / burden["population_2022"] * 100000).round(2)
    burden["confirmed_rate_2021_2025_per_100k"] = (burden["confirmed_2021_2025"]
                                                    / burden["population_2022"] * 100000).round(1)
    burden = burden.sort_values("confirmed_2026_ytd", ascending=False).reset_index(drop=True)
    return burden


def figures(df: pd.DataFrame, annual: pd.DataFrame, season: pd.DataFrame) -> None:
    setup_style()
    df = df.copy()
    df["ma4_confirm"] = df["confirmed_clean"].rolling(4, min_periods=1).mean()
    df["ma4_susp"] = df["suspected_clean"].rolling(4, min_periods=1).mean()

    # 1. National curve: confirmed + 4-week moving average, suspected, deaths
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    ax = axes[0]
    ax.fill_between(df["week_start"], df["confirmed_clean"], color=PALETTE["orange"], alpha=0.25, label="Confirmed (weekly)")
    ax.plot(df["week_start"], df["confirmed_clean"], color=PALETTE["orange"], lw=1.0)
    ax.plot(df["week_start"], df["ma4_confirm"], color=PALETTE["amber"], lw=2.2, label="Confirmed, 4-week moving average")
    ax.set_ylabel("Confirmed cases")
    ax.set_title("Nigeria Lassa fever: weekly confirmed cases and 4-week average, 2021 W1–2026 W48")
    ax.legend(loc="upper right", ncol=2)
    ax = axes[1]
    ax.fill_between(df["week_start"], df["suspected_clean"], color=PALETTE["brown"], alpha=0.18, label="Suspected (weekly)")
    ax.plot(df["week_start"], df["ma4_susp"], color=PALETTE["brown"], lw=1.8, label="Suspected, 4-week moving average")
    ax2 = ax.twinx()
    ax2.bar(df["week_start"], df["deaths_clean"], width=5, color=PALETTE["amber"], alpha=0.7, label="Deaths")
    ax2.set_ylabel("Deaths")
    ax2.grid(False)
    ax2.spines["top"].set_visible(False)
    ax.set_ylabel("Suspected cases")
    ax.set_xlabel("Week starting")
    ax.legend(loc="upper right")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    save_fig(fig, "fig_national_curve.png")

    # 2. Annual summary: confirmed and suspected columns with CFR line
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(len(annual))
    ax.bar(x - 0.2, annual["confirmed_sum_weekly"], width=0.4, color=PALETTE["orange"], label="Confirmed")
    ax.bar(x + 0.2, annual["suspected_sum_weekly"], width=0.4, color=PALETTE["cream"], edgecolor=PALETTE["brown"], label="Suspected")
    for xi, v in zip(x, annual["confirmed_sum_weekly"]):
        ax.text(xi - 0.2, v + 60, f"{v:,}", ha="center", va="bottom", fontsize=8, color=PALETTE["brown"])
    ax.set_xticks(x, annual["epi_year"].astype(str))
    ax.set_ylabel("Cases (sum of weekly counts)")
    ax.set_title("Annual Lassa fever counts in Nigeria (2026 covers weeks 1–48)")
    ax2 = ax.twinx()
    ax2.plot(x, annual["cfr_cumulative_pct"], color=PALETTE["brown"], marker="o", lw=2, label="Cumulative CFR (%)")
    ax2.set_ylabel("CFR (%)")
    ax2.set_ylim(0, 30)
    ax2.grid(False)
    ax2.spines["top"].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right")
    save_fig(fig, "fig_annual_summary.png")

    # 3. Seasonality
    fig, ax = plt.subplots(figsize=(10, 4.3))
    ax.bar(season["epi_week"], season["mean_confirmed"], color=PALETTE["orange"], alpha=0.85)
    top = season.nlargest(5, "mean_confirmed")
    ax.plot(top["epi_week"], top["mean_confirmed"], "o", color=PALETTE["brown"])
    for _, r in top.iterrows():
        ax.annotate(f"W{int(r['epi_week'])}", (r["epi_week"], r["mean_confirmed"]),
                    textcoords="offset points", xytext=(0, 5), ha="center", fontsize=8)
    ax.set_xlabel("Epidemiological week")
    ax.set_ylabel("Mean confirmed cases per week")
    ax.set_title("Seasonality: average weekly confirmed cases by epidemiological week, 2021–2025")
    ax.set_xlim(0.2, 52.8)
    save_fig(fig, "fig_seasonality.png")


def state_figures(st: pd.DataFrame, burden: pd.DataFrame) -> None:
    setup_style()
    st = st.copy()
    st["state_base"] = st["state"].str.replace(r"__dup\d+$", "", regex=True)
    top = burden.head(10).copy()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    y = np.arange(len(top))[::-1]
    ax.barh(y, top["confirmed_2026_ytd"], color=PALETTE["orange"])
    ax.set_yticks(y, top["state"])
    for yi, v, share in zip(y, top["confirmed_2026_ytd"], top["share_confirmed_2026_pct"]):
        ax.text(v + 5, yi, f"{v:,} ({share}%)", va="center", fontsize=8)
    ax.set_xlabel("Confirmed cases, 2026 weeks 1–48")
    ax.set_title("States with the highest confirmed Lassa fever burden, 2026 year to date")
    ax.set_xlim(0, top["confirmed_2026_ytd"].max() * 1.22)
    save_fig(fig, "fig_state_ranking.png")

    # Epidemic curves for the six highest-burden states
    focus = burden.head(6)["state"].tolist()
    fig, axes = plt.subplots(3, 2, figsize=(12, 7.5), sharex=True, sharey=True)
    for ax, state in zip(axes.ravel(), focus):
        g = (st[(st["state_base"] == state) & (st["epi_year"] >= 2025)]
             .groupby(["epi_year", "epi_week"], as_index=False)
             .agg(confirmed=("cur_confirmed", "sum"), week_start=("week_start", "first"))
             .sort_values(["epi_year", "epi_week"]))
        ax.bar(g["week_start"], g["confirmed"], width=6, color=PALETTE["orange"])
        ax.set_title(state, fontsize=10)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    fig.suptitle("Weekly confirmed cases in the six highest-burden states, 2025–2026", fontweight="bold")
    fig.autofmt_xdate(rotation=30)
    save_fig(fig, "fig_top_states_curves.png")


def map_figure(burden: pd.DataFrame) -> None:
    setup_style()
    g = load_geojson().merge(burden, on="state", how="left")
    fig, ax = plt.subplots(figsize=(8.5, 7))
    g.plot(column="confirmed_rate_2026_per_100k", cmap="YlOrBr", legend=True, ax=ax,
           edgecolor="white", linewidth=0.5, missing_kwds={"color": "#EEEEEE"},
           legend_kwds={"label": "Confirmed cases per 100,000 people (2026 W1–W48)", "shrink": 0.65})
    for _, r in g.iterrows():
        pt = r.geometry.representative_point()
        ax.annotate(r["state"], (pt.x, pt.y), fontsize=5.5, ha="center", color=PALETTE["brown"])
    ax.set_axis_off()
    ax.set_title("Lassa fever confirmed incidence per 100,000 people by state, 2026 year to date")
    save_fig(fig, "fig_map_confirmed_rate.png")


def main() -> None:
    df = load_national()
    annual, peaks, season = national_tables(df)
    annual.to_csv(TABLES / "national_annual_summary.csv", index=False)
    peaks.to_csv(TABLES / "national_peaks.csv", index=False)
    season.to_csv(TABLES / "seasonality_by_week.csv", index=False)
    figures(df, annual, season)
    print(annual.to_string(index=False))
    print(peaks.to_string(index=False))
    if (PROCESSED / "lassa_state_weekly.csv").exists():
        st = load_state()
        burden = state_tables(st)
        burden.to_csv(TABLES / "state_burden_summary.csv", index=False)
        state_figures(st, burden)
        map_figure(burden)
        print(burden.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
