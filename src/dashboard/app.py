"""Interactive Streamlit + Plotly dashboard for the Lassa fever analysis.

Run from the project root:
    streamlit run src/dashboard/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
EXTERNAL = DATA / "external"
OUTPUTS = ROOT / "outputs"
TABLES = OUTPUTS / "tables"
FORECASTS = OUTPUTS / "forecasts"

AMBER = "#713600"
ORANGE = "#C05800"
CREAM = "#FDFBD4"
BROWN = "#38240D"
GRID = "#E9DFCB"

STATE_TO_GEO = {"FCT": "Abuja Federal Capital Territory"}
MODEL_ORDER = ["Naive", "Seasonal naive", "ARIMA", "SARIMA", "Prophet", "Ensemble"]
MODEL_COLOURS = {
    "Naive": "#A89F91", "Seasonal naive": "#8C6D3F", "ARIMA": AMBER,
    "SARIMA": ORANGE, "Prophet": BROWN, "Ensemble": "#4D7C0F",
}


def style_fig(fig: go.Figure, height: int | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        colorway=[AMBER, ORANGE, BROWN, "#8C6D3F", "#A89F91", "#4D7C0F"],
        font=dict(color=BROWN, family="Segoe UI, Arial, sans-serif"),
        title_font=dict(color=AMBER, size=18),
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(l=40, r=20, t=60, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=CREAM, font_color=BROWN),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    if height:
        fig.update_layout(height=height)
    return fig


@st.cache_data
def load_data():
    nat = pd.read_csv(PROCESSED / "lassa_national_weekly.csv", parse_dates=["week_start", "week_end"])
    nat["epi_week"] = nat["epi_week"].astype(int)
    nat["epi_year"] = nat["epi_year"].astype(int)
    nat = nat.sort_values(["epi_year", "epi_week"]).reset_index(drop=True)
    state = pd.read_csv(PROCESSED / "lassa_state_weekly.csv", parse_dates=["week_start", "week_end"])
    annual = pd.read_csv(TABLES / "national_annual_summary.csv")
    burden = pd.read_csv(TABLES / "state_burden_summary.csv")
    season = pd.read_csv(TABLES / "seasonality_by_week.csv")
    metrics = pd.read_csv(TABLES / "model_evaluation_metrics.csv")
    rt = pd.read_csv(TABLES / "rt_national_weekly.csv", parse_dates=["week_start"])
    fc = pd.read_csv(FORECASTS / "national_forecasts_long.csv")
    fc["target_week_start"] = pd.to_datetime(fc["target_week_start"])
    scenarios = pd.read_csv(FORECASTS / "scenarios_weekly.csv")
    scenarios["target_week_start"] = pd.to_datetime(scenarios["target_week_start"])
    scen_sum = pd.read_csv(TABLES / "scenarios_summary.csv")
    state_fc = pd.read_csv(FORECASTS / "state_forecasts_8w.csv")
    state_fc["target_week_start"] = pd.to_datetime(state_fc["target_week_start"])
    state_sum = pd.read_csv(TABLES / "state_forecast_summary.csv")
    geo = json.loads((EXTERNAL / "nga_adm1_geoboundaries.geojson").read_text(encoding="utf-8"))
    return dict(nat=nat, state=state, annual=annual, burden=burden, season=season,
                metrics=metrics, rt=rt, fc=fc, scenarios=scenarios, scen_sum=scen_sum,
                state_fc=state_fc, state_sum=state_sum, geo=geo)


def filter_years(df: pd.DataFrame, period: str) -> pd.DataFrame:
    if period == "2024–2026":
        return df[df["epi_year"] >= 2024]
    if period == "2025–2026":
        return df[df["epi_year"] >= 2025]
    if period == "2026 year to date":
        return df[df["epi_year"] == 2026]
    return df


def kpi_row(nat: pd.DataFrame, state: pd.DataFrame, period: str) -> None:
    last = nat.iloc[-1]
    prior = nat.iloc[-2]
    ytd = nat[nat["epi_year"] == 2026]
    prev = nat[(nat["epi_year"] == 2025) & (nat["epi_week"] <= int(ytd["epi_week"].max()))]
    diff = int(ytd["confirmed_clean"].sum() - prev["confirmed_clean"].sum())
    st_cols = st.columns(4)
    st_cols[0].metric("2026 confirmed cases (W1–W48)", f"{int(ytd['confirmed_clean'].sum()):,}",
                      f"{diff:+,} vs same weeks 2025")
    st_cols[1].metric("Latest week confirmed", f"{int(last['confirmed_clean'])}",
                      f"{int(last['confirmed_clean'] - prior['confirmed_clean']):+} vs previous week")
    st_cols[2].metric("Latest week suspected", f"{int(last['suspected_clean'])}")
    st_cols[3].metric("2026 deaths / cumulative CFR",
                      f"{int(last['cum_deaths_reported'])} / {last['cum_cfr_reported']:.1f}%",
                      f"weekly death sum {int(ytd['deaths_clean'].sum())}")


def tab_overview(d: dict, nat_f: pd.DataFrame, period: str) -> None:
    nat = d["nat"]
    st.subheader("National Lassa fever burden")
    kpi_row(nat, d["state"], period)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=nat_f["week_start"], y=nat_f["deaths_clean"], name="Deaths (weekly)",
                         marker_color=CREAM, marker_line_color=BROWN, marker_line_width=0.4), secondary_y=True)
    fig.add_trace(go.Scatter(x=nat_f["week_start"], y=nat_f["confirmed_clean"], mode="lines",
                             name="Confirmed (weekly)", line=dict(color=ORANGE, width=1.4),
                             fill="tozeroy", fillcolor="rgba(192,88,0,0.18)"), secondary_y=False)
    fig.add_trace(go.Scatter(x=nat_f["week_start"], y=nat_f["suspected_clean"], mode="lines",
                             name="Suspected (weekly)", line=dict(color=AMBER, width=1.6)), secondary_y=False)
    fig.add_trace(go.Scatter(x=nat_f["week_start"], y=nat_f["confirmed_clean"].rolling(4, min_periods=1).mean(),
                             mode="lines", name="Confirmed, 4-week average",
                             line=dict(color=BROWN, width=2.6)), secondary_y=False)
    fig.update_yaxes(title_text="Weekly cases", secondary_y=False, rangemode="tozero")
    fig.update_yaxes(title_text="Deaths", secondary_y=True, showgrid=False, rangemode="tozero")
    fig.update_layout(title="Weekly suspected and confirmed cases, with deaths", hovermode="x unified")
    st.plotly_chart(style_fig(fig, 460), width="stretch")

    left, right = st.columns([1.3, 1])
    with left:
        fig2 = go.Figure()
        fig2.add_bar(x=d["annual"]["epi_year"].astype(str), y=d["annual"]["confirmed_sum_weekly"],
                     name="Confirmed", marker_color=ORANGE,
                     text=d["annual"]["confirmed_sum_weekly"], textposition="outside")
        fig2.add_bar(x=d["annual"]["epi_year"].astype(str), y=d["annual"]["suspected_sum_weekly"],
                     name="Suspected", marker_color=CREAM, marker_line_color=AMBER, marker_line_width=1)
        fig2.update_layout(barmode="group", title="Annual totals (2026 covers weeks 1–48)",
                           yaxis_title="Cases", xaxis_title="Year")
        st.plotly_chart(style_fig(fig2, 360), width="stretch")
    with right:
        show = d["annual"][["epi_year", "confirmed_sum_weekly", "confirmed_cumulative_last",
                            "suspected_sum_weekly", "deaths_sum_weekly", "deaths_cumulative_last",
                            "cfr_weekly_pct", "cfr_cumulative_pct", "peak_week", "peak_confirmed"]].copy()
        show.columns = ["Year", "Confirmed (weekly sum)", "Confirmed (cumulative)", "Suspected",
                        "Deaths (weekly sum)", "Deaths (cumulative)", "CFR weekly %",
                        "CFR cumulative %", "Peak week", "Peak confirmed"]
        st.dataframe(show, hide_index=True, width="stretch", height=330)

    st.caption("National series: 296 weekly NCDC reports (2021 W1–2026 W48). Weeks without a published "
               "report are imputed from cumulative totals and flagged in data/processed/lassa_national_weekly.csv.")


def tab_curves(d: dict, state_focus: str, period: str) -> None:
    nat_f = filter_years(d["nat"], period)
    st.subheader("Epidemic curves")
    if state_focus == "All states (national)":
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=nat_f["week_start"], y=nat_f["confirmed_clean"], name="Confirmed",
                                 line=dict(color=ORANGE, width=2), fill="tozeroy", fillcolor="rgba(192,88,0,0.15)"))
        fig.add_trace(go.Scatter(x=nat_f["week_start"], y=nat_f["confirmed_clean"].rolling(4, min_periods=1).mean(),
                                 name="4-week moving average", line=dict(color=AMBER, width=2.4)))
        fig.update_layout(title="National weekly confirmed cases and 4-week moving average",
                          xaxis_title="Week starting", yaxis_title="Confirmed cases")
        st.plotly_chart(style_fig(fig, 430), width="stretch")

        top = d["burden"].head(6)["state"].tolist()
        st_f = filter_years(d["state"], period)
        fig2 = px.line(st_f[st_f["state"].isin(top)], x="week_start", y="confirmed_clean", color="state",
                       labels={"week_start": "Week starting", "confirmed_clean": "Confirmed cases", "state": "State"},
                       title="Weekly confirmed cases in the six highest-burden states",
                       color_discrete_sequence=[AMBER, ORANGE, BROWN, "#8C6D3F", "#B86B1A", "#6B4A1F"])
        st.plotly_chart(style_fig(fig2, 420), width="stretch")
    else:
        g = filter_years(d["state"][d["state"]["state"] == state_focus], period)
        g = g.sort_values(["epi_year", "epi_week"])
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=g["week_start"], y=g["confirmed_clean"], name="Confirmed",
                             marker_color=ORANGE), secondary_y=False)
        fig.add_trace(go.Scatter(x=g["week_start"], y=g["confirmed_clean"].rolling(4, min_periods=1).mean(),
                                 name="4-week moving average", line=dict(color=AMBER, width=2.4)), secondary_y=False)
        fig.add_trace(go.Scatter(x=g["week_start"], y=g["suspected_clean"], name="Suspected",
                                 line=dict(color=BROWN, width=1.5, dash="dot")), secondary_y=False)
        fig.add_trace(go.Bar(x=g["week_start"], y=g["deaths_clean"], name="Deaths",
                             marker_color=CREAM, marker_line_color=BROWN, marker_line_width=0.5), secondary_y=True)
        fig.update_yaxes(title_text="Cases", secondary_y=False, rangemode="tozero")
        fig.update_yaxes(title_text="Deaths", secondary_y=True, showgrid=False, rangemode="tozero")
        fig.update_layout(title=f"{state_focus}: weekly confirmed, suspected and deaths")
        st.plotly_chart(style_fig(fig, 440), width="stretch")

        sf = d["state_fc"][d["state_fc"]["state"] == state_focus]
        if not sf.empty:
            hist = g.tail(52)
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=hist["week_start"], y=hist["confirmed_clean"], name="Reported",
                                      line=dict(color=BROWN, width=2)))
            fig3.add_trace(go.Scatter(x=sf["target_week_start"], y=sf["upper_95"], line=dict(width=0),
                                      showlegend=False, hoverinfo="skip"))
            fig3.add_trace(go.Scatter(x=sf["target_week_start"], y=sf["lower_95"], fill="tonexty",
                                      fillcolor="rgba(192,88,0,0.20)", line=dict(width=0), name="95% interval"))
            fig3.add_trace(go.Scatter(x=sf["target_week_start"], y=sf["forecast_confirmed"], name="SARIMA forecast",
                                      line=dict(color=ORANGE, width=2.5), mode="lines+markers"))
            fig3.update_layout(title=f"{state_focus}: 8-week SARIMA forecast from 2026 W48",
                               xaxis_title="Week starting", yaxis_title="Confirmed cases")
            st.plotly_chart(style_fig(fig3, 380), width="stretch")
        else:
            st.info("State-level forecasts are shown for the eight highest-burden states. "
                    "This state is in the burden table and map but not the forecast set.")


def tab_map(d: dict) -> None:
    st.subheader("State burden and population-adjusted incidence")
    burden = d["burden"].copy()
    burden["geo_name"] = burden["state"].replace(STATE_TO_GEO)
    left, right = st.columns([1.25, 1])
    with left:
        fig = px.choropleth(
            burden, geojson=d["geo"], locations="geo_name", featureidkey="properties.shapeName",
            color="confirmed_rate_2026_per_100k", hover_name="state",
            hover_data={"confirmed_2026_ytd": ":,", "population_2022": ":,.0f",
                        "confirmed_rate_2026_per_100k": ":.2f", "geo_name": False},
            color_continuous_scale=[CREAM, "#E7B76A", ORANGE, AMBER, BROWN],
            labels={"confirmed_rate_2026_per_100k": "Confirmed per 100,000"},
            title="Confirmed Lassa fever incidence per 100,000 people, 2026 W1–W48",
        )
        fig.update_geos(fitbounds="locations", visible=False, bgcolor="white")
        fig.update_layout(margin=dict(l=0, r=0, t=55, b=0), coloraxis_colorbar=dict(title="per 100k"))
        st.plotly_chart(style_fig(fig, 520), width="stretch")
    with right:
        st.markdown("**Highest confirmed incidence, 2026 year to date**")
        top = burden.sort_values("confirmed_rate_2026_per_100k", ascending=False).head(12)
        fig2 = px.bar(top.sort_values("confirmed_rate_2026_per_100k"), x="confirmed_rate_2026_per_100k",
                      y="state", orientation="h", color="confirmed_rate_2026_per_100k",
                      color_continuous_scale=[CREAM, ORANGE, AMBER, BROWN],
                      labels={"confirmed_rate_2026_per_100k": "Confirmed per 100,000", "state": ""},
                      hover_data=["confirmed_2026_ytd", "population_2022"])
        fig2.update_coloraxes(showscale=False)
        fig2.update_layout(title="Rate per 100,000 (2022 population projection)")
        st.plotly_chart(style_fig(fig2, 480), width="stretch")

    show = burden.sort_values("confirmed_2026_ytd", ascending=False)[
        ["state", "confirmed_2026_ytd", "share_confirmed_2026_pct", "deaths_2026_ytd",
         "population_2022", "confirmed_rate_2026_per_100k", "confirmed_rate_2021_2025_per_100k"]]
    show.columns = ["State", "Confirmed 2026 YTD", "Share 2026 %", "Deaths 2026 YTD",
                    "Population 2022", "Rate 2026 /100k", "Rate 2021–25 /100k"]
    st.dataframe(show, hide_index=True, width="stretch", height=360)
    st.caption("Boundaries: geoBoundaries gbOpen NGA ADM1 (GRID3, CC BY 4.0). Population: 2022 NPC/NBS "
               "projection compiled by CityPopulation. Rates use the full state population as denominator.")


def tab_seasonality(d: dict, period: str) -> None:
    st.subheader("Seasonality and outbreak timing")
    years = d["nat"]["epi_year"].unique().tolist()
    if period == "2024–2026":
        years = [y for y in years if y >= 2024]
    elif period == "2025–2026":
        years = [y for y in years if y >= 2025]
    elif period == "2026 year to date":
        years = [2026]
    nf = d["nat"][d["nat"]["epi_year"].isin(years)]
    # Recompute the weekly seasonal profile within the period, using only
    # complete years except when the user selects 2026 alone.
    prof = (nf[nf["epi_year"] <= 2025].groupby("epi_week")["confirmed_clean"].mean()
            if any(y <= 2025 for y in years) else nf.groupby("epi_week")["confirmed_clean"].mean())
    prof = prof.reindex(range(1, 53)).fillna(0)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=prof.index, y=prof.values, name="Mean confirmed per week", marker_color=ORANGE,
                         hovertemplate="Week %{x}: %{y:.1f}<extra></extra>"))
    topw = prof.nlargest(5)
    fig.add_trace(go.Scatter(x=topw.index, y=topw.values, mode="markers+text", name="Five highest weeks",
                             marker=dict(color=BROWN, size=8),
                             text=[f"W{w}" for w in topw.index], textposition="top center"))
    fig.update_layout(title="Average weekly confirmed cases by epidemiological week",
                      xaxis_title="Epidemiological week", yaxis_title="Mean confirmed cases",
                      xaxis=dict(range=[0.5, 52.5], dtick=4))
    st.plotly_chart(style_fig(fig, 400), width="stretch")

    fig2 = px.line(nf, x="epi_week", y="confirmed_clean", color="epi_year",
                   labels={"epi_week": "Epidemiological week", "confirmed_clean": "Confirmed cases",
                           "epi_year": "Year"},
                   title="Week-by-week confirmed cases compared across years",
                   color_discrete_sequence=[AMBER, ORANGE, BROWN, "#8C6D3F", "#C88A3D", "#5B4A36"])
    fig2.update_layout(xaxis=dict(range=[0.5, 52.5], dtick=4))
    st.plotly_chart(style_fig(fig2, 380), width="stretch")
    st.caption("Case counts peak in the dry season (January–March, weeks 2–10). "
               "2026 has 53 ISO epidemiological weeks; the seasonal profile uses weeks 1–52 as reported in 2021–2025.")


def tab_forecasts(d: dict, model: str) -> None:
    st.subheader("National 4- and 8-week forecasts")
    fc = d["fc"]
    nat = d["nat"]
    g = fc[fc["model"] == model].sort_values("horizon")
    hist = nat.tail(26)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["week_start"], y=hist["confirmed_clean"], name="Reported",
                             line=dict(color=BROWN, width=2.2), mode="lines+markers", marker=dict(size=4)))
    fig.add_trace(go.Scatter(x=g["target_week_start"], y=g["upper_95"], line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=g["target_week_start"], y=g["lower_95"], fill="tonexty",
                             fillcolor="rgba(192,88,0,0.20)", line=dict(width=0), name="95% interval"))
    fig.add_trace(go.Scatter(x=g["target_week_start"], y=g["forecast_confirmed"], name=f"{model} forecast",
                             line=dict(color=ORANGE, width=2.6), mode="lines+markers+text",
                             text=[f"{v:.0f}" for v in g["forecast_confirmed"]], textposition="top center"))
    fig.add_vline(x=nat["week_start"].iloc[-1].timestamp() * 1000, line_dash="dash", line_color=AMBER)
    fig.update_layout(title=f"{model}: weekly confirmed cases, last 6 months and 8-week forecast",
                      xaxis_title="Week starting", yaxis_title="Confirmed cases")
    st.plotly_chart(style_fig(fig, 430), width="stretch")

    cols = st.columns(3)
    for col, h in zip(cols, (1, 4, 8)):
        r = g[g["horizon"] == h].iloc[0]
        col.metric(f"Week +{h}", f"{r['forecast_confirmed']:.0f}",
                   f"95% CI {r['lower_95']:.0f}–{r['upper_95']:.0f}")
    show = g[["target_year", "target_week", "forecast_confirmed", "lower_95", "upper_95"]].copy()
    show.columns = ["Year", "Epi week", "Forecast confirmed", "Lower 95%", "Upper 95%"]
    st.dataframe(show, hide_index=True, width="stretch")
    st.caption("Forecasts are fitted to the national confirmed series through 2026 W48. The eight "
               "target weeks are 2026 W49–W53 and 2027 W1–W3, so +4 weeks is 2026 W52 and +8 weeks is 2027 W3. "
              "Select the model in the sidebar; the Ensemble averages ARIMA, SARIMA and Prophet.")


def tab_rt(d: dict) -> None:
    st.subheader("Effective reproduction number (Rt)")
    rt = d["rt"].dropna(subset=["rt_mean"]).copy()
    last = rt.iloc[-1]
    cols = st.columns(3)
    cols[0].metric("Latest Rt (week ending 2026 W48)", f"{last['rt_mean']:.2f}",
                   f"95% CrI {last['rt_lower']:.2f}–{last['rt_upper']:.2f}")
    cols[1].metric("Weeks with Rt lower bound > 1", f"{int(rt['rt_above_1'].sum())}",
                   f"of {len(rt)} estimated weeks")
    cols[2].metric("Highest posterior mean Rt", f"{rt['rt_mean'].max():.2f}",
                   f"{int(rt.loc[rt['rt_mean'].idxmax(), 'epi_year'])} W{int(rt.loc[rt['rt_mean'].idxmax(), 'epi_week'])}")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rt["week_start"], y=rt["rt_upper"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=rt["week_start"], y=rt["rt_lower"], fill="tonexty",
                             fillcolor="rgba(192,88,0,0.22)", line=dict(width=0), name="95% credible interval"))
    fig.add_trace(go.Scatter(x=rt["week_start"], y=rt["rt_mean"], name="Posterior mean Rt (4-week window)",
                             line=dict(color=AMBER, width=2)))
    fig.add_hline(y=1, line_dash="dash", line_color=BROWN, annotation_text="Rt = 1")
    fig.update_layout(title="Time-varying reproduction number, renewal-equation estimator (EpiEstim equivalent)",
                      xaxis_title="Week", yaxis_title="Rt", yaxis=dict(range=[0, min(4, rt["rt_upper"].quantile(0.99) * 1.1)]))
    st.plotly_chart(style_fig(fig, 430), width="stretch")
    st.caption("Serial interval: gamma with mean 12 days (SD 5 days), discretised on lags 1–10 weeks; "
               "Gamma(1,1) prior with mean 1; 4-week trailing window. Lower bound > 1 marks sustained increase.")


def tab_evaluation(d: dict, model: str) -> None:
    st.subheader("Walk-forward forecast evaluation")
    m = d["metrics"].copy()
    m["horizon_label"] = m["horizon_weeks"].astype(str) + " weeks"
    st.markdown("Rolling origins every 4 weeks from 2025 W1 to 2026 W40 (23 origins), refitting each model "
                "at every origin. Metrics are computed separately for 4-week and 8-week horizons.")
    fig = px.bar(m, x="WAPE_pct", y="model", color="horizon_label", barmode="group", orientation="h",
                 color_discrete_map={"4 weeks": AMBER, "8 weeks": ORANGE},
                 labels={"WAPE_pct": "WAPE (%)", "model": "", "horizon_label": "Horizon"},
                 title="Weighted absolute percentage error by model and horizon",
                 hover_data=["MAE", "RMSE", "MASE"])
    fig.update_yaxes(categoryorder="array", categoryarray=list(reversed(MODEL_ORDER)))
    st.plotly_chart(style_fig(fig, 380), width="stretch")

    left, right = st.columns([1, 1])
    for col, h in zip((left, right), (4, 8)):
        with col:
            sub = m[m["horizon_weeks"] == h].sort_values("WAPE_pct")
            show = sub[["model", "MAE", "RMSE", "WAPE_pct", "MASE", "mean_error", "n_origins"]].copy()
            show.columns = ["Model", "MAE", "RMSE", "WAPE %", "MASE", "Mean error", "Origins"]
            st.markdown(f"**{h}-week horizon**")
            st.dataframe(show, hide_index=True, width="stretch", height=270)
    st.caption("WAPE = sum(|error|) / sum(actual). MASE scales by the in-sample seasonal-naive MAE at each origin. "
               f"Sidebar model selection: {model}.")


def tab_scenarios(d: dict) -> None:
    st.subheader("8-week transmission scenarios")
    sc = d["scenarios"]
    nat = d["nat"]
    hist = nat.tail(16)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["week_start"], y=hist["confirmed_clean"], name="Reported",
                             line=dict(color=BROWN, width=2.2), mode="lines+markers"))
    colours = {"Baseline": AMBER, "Increasing transmission": ORANGE, "Declining transmission": "#7A6A53"}
    for name, g in sc.groupby("scenario", sort=False):
        g = g.sort_values("horizon")
        label = f"{name} (Rt {g['rt_assumed'].iloc[0]:.2f})"
        fig.add_trace(go.Scatter(x=g["target_week_start"], y=g["projected_confirmed"], name=label,
                                 line=dict(color=colours[name], width=2.4), mode="lines+markers",
                                 fill="tozeroy", fillcolor="rgba(192,88,0,0.06)" if name == "Increasing transmission" else None))
    fig.update_layout(title="Renewal-equation projections from 2026 W48 under three Rt assumptions",
                      xaxis_title="Week starting", yaxis_title="Projected confirmed cases")
    st.plotly_chart(style_fig(fig, 430), width="stretch")
    show = d["scen_sum"][["scenario", "rt_assumed", "total_4w", "total_8w", "peak_target", "peak_projected", "description"]].copy()
    show.columns = ["Scenario", "Rt assumed", "4-week total", "8-week total", "Peak week", "Peak weekly cases", "Assumption"]
    st.dataframe(show, hide_index=True, width="stretch")
    st.caption("Baseline holds the latest posterior mean Rt at its 2026 W48 value. Increasing assumes Rt rises to 1.5; "
               "declining assumes control lowers Rt to 0.9. Projections use the same serial interval as the Rt estimates.")


def main() -> None:
    st.set_page_config(page_title="Lassa Fever in Nigeria | Outbreak Forecasting", layout="wide",
                       initial_sidebar_state="expanded")
    d = load_data()
    st.markdown(
        f"""
        <style>
        .stApp {{ background: white; color: {BROWN}; }}
        section[data-testid="stSidebar"] {{ background: {CREAM}; }}
        h1, h2, h3 {{ color: {AMBER}; }}
        div[data-testid="stMetric"] {{ background: {CREAM}; border-left: 4px solid {ORANGE}; padding: 10px 12px; }}
        </style>
        """, unsafe_allow_html=True)
    st.title("Lassa fever in Nigeria: 2021–2026 outbreak analysis and 4–8 week forecasts")
    st.caption("NCDC weekly situation reports · 296 weekly reports · 36 states and the FCT · forecasts from 2026 W48")

    with st.sidebar:
        st.header("Filters")
        disease = st.selectbox("Disease", ["Lassa fever"], index=0,
                               help="This project covers Lassa fever; the control keeps the dashboard pattern reusable.")
        state_focus = st.selectbox("State focus", ["All states (national)"] + d["burden"]["state"].tolist(), index=0)
        period = st.selectbox("Period", ["Full window (2021–2026)", "2024–2026", "2025–2026", "2026 year to date"], index=0)
        model = st.selectbox("Forecast model", ["Ensemble", "SARIMA", "ARIMA", "Prophet", "Seasonal naive", "Naive"], index=0)
        st.markdown("---")
        st.markdown(f"**Disease:** {disease}  \n**Latest report:** 2026 W48  \n**Source:** ncdc.gov.ng")
        st.markdown("Palette: `#713600`, `#C05800`, `#FDFBD4`, `#38240D`")

    nat_f = filter_years(d["nat"], period)
    tabs = st.tabs(["National overview", "Epidemic curves", "State map & incidence", "Seasonality",
                    "Forecasts", "Rt", "Model evaluation", "Scenarios"])
    with tabs[0]:
        tab_overview(d, nat_f, period)
    with tabs[1]:
        tab_curves(d, state_focus, period)
    with tabs[2]:
        tab_map(d)
    with tabs[3]:
        tab_seasonality(d, period)
    with tabs[4]:
        tab_forecasts(d, model)
    with tabs[5]:
        tab_rt(d)
    with tabs[6]:
        tab_evaluation(d, model)
    with tabs[7]:
        tab_scenarios(d)


if __name__ == "__main__":
    main()
