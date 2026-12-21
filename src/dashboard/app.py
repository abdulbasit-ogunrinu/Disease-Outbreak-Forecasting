"""Interactive Streamlit + Plotly dashboard for the Lassa fever analysis.

Run from the project root:
    streamlit run src/dashboard/app.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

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

# Project palette. Only these four colours are used; lighter series and fills
# are alpha tints of the same colours so the palette stays intact.
AMBER = "#713600"
ORANGE = "#C05800"
CREAM = "#FDFBD4"
BROWN = "#38240D"

ORANGE_MID = "rgba(192, 88, 0, 0.55)"
AMBER_MID = "rgba(113, 54, 0, 0.55)"
BROWN_MID = "rgba(56, 36, 13, 0.55)"
GRID = "rgba(56, 36, 13, 0.14)"
FONT = "Montserrat, Segoe UI, sans-serif"
SEQ_SCALE = [[0, CREAM], [0.25, "rgba(192, 88, 0, 0.35)"],
             [0.5, ORANGE], [0.75, AMBER], [1, BROWN]]

STATE_TO_GEO = {"FCT": "Abuja Federal Capital Territory"}
MODEL_ORDER = ["Naive", "Seasonal naive", "ARIMA", "SARIMA", "Prophet", "Ensemble"]
MODEL_COLOURS = {
    "Naive": BROWN_MID, "Seasonal naive": AMBER_MID, "ARIMA": AMBER,
    "SARIMA": ORANGE, "Prophet": ORANGE_MID, "Ensemble": BROWN,
}
STATE_COLOURS = [ORANGE, AMBER, BROWN, ORANGE_MID, AMBER_MID, BROWN_MID]


def plotly_geojson(geo: dict) -> dict:
    """Reverse GeoJSON ring order for Plotly's d3-geo renderer.

    d3-geo interprets winding on the sphere: the counter-clockwise exterior
    rings required by RFC 7946 (and used by geoBoundaries) are drawn as the
    complement, filling the whole map except the state. Clockwise rings render
    the state itself, so each ring is reversed here. The source file on disk
    stays unchanged.
    """
    for feature in geo["features"]:
        geom = feature["geometry"]
        if geom["type"] == "Polygon":
            geom["coordinates"] = [ring[::-1] for ring in geom["coordinates"]]
        elif geom["type"] == "MultiPolygon":
            geom["coordinates"] = [[ring[::-1] for ring in poly]
                                   for poly in geom["coordinates"]]
    return geo


def style_fig(fig: go.Figure, height: int | None = None,
              top: int = 70) -> go.Figure:
    bottom = 88 if fig.layout.sliders else 45
    fig.update_layout(
        template="plotly_white",
        colorway=[ORANGE, AMBER, BROWN, ORANGE_MID, AMBER_MID, BROWN_MID],
        font=dict(color=BROWN, size=12, family=FONT),
        title_font=dict(color=AMBER, size=16, family=FONT),
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(l=55, r=25, t=top, b=bottom),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0,
                    bgcolor="rgba(255,255,255,0.75)", font=dict(family=FONT)),
        hoverlabel=dict(bgcolor=CREAM, font=dict(color=BROWN, family=FONT),
                        bordercolor=AMBER),
        transition=dict(duration=350, easing="cubic-in-out"),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID,
                     tickfont=dict(family=FONT, color=BROWN),
                     title_font=dict(family=FONT, color=BROWN))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID,
                     tickfont=dict(family=FONT, color=BROWN),
                     title_font=dict(family=FONT, color=BROWN))
    if height:
        fig.update_layout(height=height)
    return fig


def show_fig(fig: go.Figure, height: int | None = None,
             top: int = 70) -> None:
    st.plotly_chart(style_fig(fig, height, top), width="stretch",
                    config={"displayModeBar": False, "responsive": True})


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
                state_fc=state_fc, state_sum=state_sum, geo=plotly_geojson(geo))


def filter_years(df: pd.DataFrame, period: str) -> pd.DataFrame:
    if period == "2024–2026":
        return df[df["epi_year"] >= 2024]
    if period == "2025–2026":
        return df[df["epi_year"] >= 2025]
    if period == "2026 year to date":
        return df[df["epi_year"] == 2026]
    return df


def kpi_row(nat: pd.DataFrame) -> None:
    last = nat.iloc[-1]
    prior = nat.iloc[-2]
    ytd = nat[nat["epi_year"] == 2026]
    prev = nat[(nat["epi_year"] == 2025) & (nat["epi_week"] <= int(ytd["epi_week"].max()))]
    diff = int(ytd["confirmed_clean"].sum() - prev["confirmed_clean"].sum())
    cols = st.columns(4)
    cols[0].metric("Confirmed, 2026 W1–W48", f"{int(ytd['confirmed_clean'].sum()):,}",
                   f"{diff:+,} vs 2025 same weeks", delta_color="off")
    cols[1].metric("Confirmed, latest week", f"{int(last['confirmed_clean'])}",
                   f"{int(last['confirmed_clean'] - prior['confirmed_clean']):+} vs previous week",
                   delta_color="off")
    cols[2].metric("Suspected, latest week", f"{int(last['suspected_clean'])}",
                   f"{int(last['suspected_clean'] - prior['suspected_clean']):+} vs previous week",
                   delta_color="off")
    cols[3].metric("Deaths / cumulative CFR",
                   f"{int(last['cum_deaths_reported'])} / {last['cum_cfr_reported']:.1f}%",
                   f"{int(ytd['deaths_clean'].sum())} in weekly reports", delta_color="off")


def tab_overview(d: dict, nat_f: pd.DataFrame) -> None:
    with st.container(key="kpi_cards"):
        kpi_row(d["nat"])
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09,
        row_heights=[0.62, 0.38],
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
        subplot_titles=("Confirmed cases", "Suspected cases and deaths"),
    )
    fig.add_trace(go.Scatter(x=nat_f["week_start"], y=nat_f["confirmed_clean"], name="Confirmed",
                            line=dict(color=ORANGE, width=1.5), fill="tozeroy",
                            fillcolor="rgba(192,88,0,0.20)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=nat_f["week_start"],
                            y=nat_f["confirmed_clean"].rolling(4, min_periods=1).mean(),
                            name="Confirmed, 4-week average",
                            line=dict(color=AMBER, width=2.6)), row=1, col=1)
    fig.add_trace(go.Scatter(x=nat_f["week_start"], y=nat_f["suspected_clean"], name="Suspected",
                            line=dict(color=BROWN, width=1.6)), row=2, col=1)
    fig.add_trace(go.Bar(x=nat_f["week_start"], y=nat_f["deaths_clean"], name="Deaths",
                        marker_color=ORANGE_MID, marker_line_color=BROWN,
                        marker_line_width=0.5),
                  row=2, col=1, secondary_y=True)
    fig.update_yaxes(title_text="Confirmed", row=1, col=1)
    fig.update_yaxes(title_text="Suspected", row=2, col=1)
    fig.update_yaxes(title_text="Deaths", row=2, col=1, secondary_y=True,
                     showgrid=False, rangemode="tozero")
    fig.update_layout(title="Weekly national cases, 2021 W1–2026 W48", hovermode="x unified",
                      bargap=0.45)
    show_fig(fig, 540)

    annual = d["annual"]
    fig2 = go.Figure()
    fig2.add_bar(x=annual["epi_year"].astype(str), y=annual["confirmed_sum_weekly"],
                 name="Confirmed (weekly sum)", marker_color=ORANGE,
                 text=annual["confirmed_sum_weekly"], textposition="outside",
                 textfont=dict(color=BROWN))
    fig2.add_trace(go.Scatter(x=annual["epi_year"].astype(str), y=annual["cfr_cumulative_pct"],
                             name="Cumulative CFR (%)", mode="lines+markers",
                             line=dict(color=BROWN, width=2.2), marker=dict(size=8),
                             yaxis="y2"))
    fig2.update_layout(title="Annual confirmed cases and cumulative case fatality ratio",
                       xaxis_title="Year", yaxis=dict(title="Confirmed cases", rangemode="tozero"),
                       yaxis2=dict(title="CFR (%)", overlaying="y", side="right",
                                   range=[0, 30], showgrid=False))

    show_fig(fig2, 400)
    with st.expander("Annual summary table"):
        show = annual[["epi_year", "confirmed_sum_weekly", "confirmed_cumulative_last",
                       "suspected_sum_weekly", "deaths_sum_weekly", "deaths_cumulative_last",
                       "cfr_weekly_pct", "cfr_cumulative_pct", "peak_week", "peak_confirmed"]].copy()
        show.columns = ["Year", "Confirmed (weekly sum)", "Confirmed (cumulative)", "Suspected",
                        "Deaths (weekly sum)", "Deaths (cumulative)", "CFR weekly %",
                        "CFR cumulative %", "Peak week", "Peak confirmed"]
        st.dataframe(show, hide_index=True, width="stretch")

    st.caption("296 of 308 weeks have an NCDC report; the other 12 are imputed from cumulative totals.")


def animated_curve(nat_f: pd.DataFrame) -> go.Figure:
    """National curve revealed month by month with play/pause and a slider."""
    df = nat_f.sort_values("week_start").copy()
    df["month"] = df["week_start"].dt.to_period("M")
    months = list(dict.fromkeys(df["month"]))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["week_start"], y=df["confirmed_clean"], name="Confirmed",
                             line=dict(color=ORANGE, width=1.8), fill="tozeroy",
                             fillcolor="rgba(192, 88, 0, 0.18)"))
    fig.add_trace(go.Scatter(
        x=df["week_start"],
        y=df["confirmed_clean"].rolling(4, min_periods=1).mean(),
        name="4-week moving average", line=dict(color=AMBER, width=2.6)))
    frames = []
    for m in months:
        part = df[df["month"] <= m]
        frames.append(go.Frame(
            name=str(m), traces=[0, 1],
            data=[go.Scatter(x=part["week_start"], y=part["confirmed_clean"]),
                  go.Scatter(x=part["week_start"],
                             y=part["confirmed_clean"].rolling(4, min_periods=1).mean())]))
    fig.frames = frames
    steps = [dict(
        args=[[str(m)], dict(frame=dict(duration=220, redraw=True), mode="immediate",
                             transition=dict(duration=220, easing="cubic-in-out"))],
        label=m.to_timestamp().strftime("%b %Y") if i % 6 == 0 or i == len(months) - 1 else "",
        method="animate") for i, m in enumerate(months)]
    fig.update_layout(
        title="National weekly confirmed cases and 4-week moving average",
        yaxis_title="Confirmed cases", showlegend=True,
        updatemenus=[dict(
            type="buttons", direction="left", x=1.0, y=1.16, xanchor="right", yanchor="top",
            showactive=False, pad=dict(t=0, r=8),
            bgcolor=CREAM, bordercolor=AMBER, borderwidth=1,
            font=dict(size=12, color=BROWN, family=FONT),
            buttons=[
                dict(label="Play", method="animate",
                     args=[None, dict(frame=dict(duration=220, redraw=True), fromcurrent=False,
                                      transition=dict(duration=220, easing="cubic-in-out"))]),
                dict(label="Pause", method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate",
                                        transition=dict(duration=0))]),
            ])],
        sliders=[dict(active=len(months) - 1,
                      currentvalue=dict(prefix="Month: ", xanchor="center", visible=True,
                                        font=dict(size=13, color=BROWN, family=FONT)),
                      bgcolor=CREAM, bordercolor=AMBER, borderwidth=1, activebgcolor=ORANGE,
                      tickcolor=AMBER,
                      steps=steps, pad=dict(t=30, b=0), len=0.98, x=0.01,
                      ticklen=0, font=dict(size=10, color=BROWN, family=FONT))])
    return fig


def tab_curves(d: dict, state_focus: str, period: str) -> None:
    nat_f = filter_years(d["nat"], period)
    if state_focus == "All states (national)":
        show_fig(animated_curve(nat_f), 460, top=95)

        top = d["burden"].head(6)["state"].tolist()
        st_f = filter_years(d["state"], period)
        fig2 = px.line(st_f[st_f["state"].isin(top)], x="week_start", y="confirmed_clean",
                       color="state",
                       labels={"week_start": "Week starting", "confirmed_clean": "Confirmed cases",
                               "state": "State"},
                       title="Weekly confirmed cases in the six highest-burden states",
                       color_discrete_sequence=STATE_COLOURS)
        show_fig(fig2, 420)
    else:
        g = filter_years(d["state"][d["state"]["state"] == state_focus], period)
        g = g.sort_values(["epi_year", "epi_week"])
        fig = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09,
            row_heights=[0.62, 0.38],
            specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
            subplot_titles=("Confirmed cases", "Suspected cases and deaths"),
        )
        fig.add_trace(go.Bar(x=g["week_start"], y=g["confirmed_clean"], name="Confirmed",
                            marker_color=ORANGE), row=1, col=1)
        fig.add_trace(go.Scatter(x=g["week_start"],
                                y=g["confirmed_clean"].rolling(4, min_periods=1).mean(),
                                name="4-week moving average",
                                line=dict(color=AMBER, width=2.6)), row=1, col=1)
        fig.add_trace(go.Scatter(x=g["week_start"], y=g["suspected_clean"], name="Suspected",
                                line=dict(color=BROWN, width=1.6)), row=2, col=1)
        fig.add_trace(go.Bar(x=g["week_start"], y=g["deaths_clean"], name="Deaths",
                            marker_color=ORANGE_MID, marker_line_color=BROWN,
                            marker_line_width=0.5),
                      row=2, col=1, secondary_y=True)
        fig.update_yaxes(title_text="Confirmed", row=1, col=1)
        fig.update_yaxes(title_text="Suspected", row=2, col=1)
        fig.update_yaxes(title_text="Deaths", row=2, col=1, secondary_y=True,
                         showgrid=False, rangemode="tozero")
        fig.update_layout(title=f"{state_focus}: weekly cases", hovermode="x unified", bargap=0.45)
        show_fig(fig, 540)

        sf = d["state_fc"][d["state_fc"]["state"] == state_focus]
        if not sf.empty:
            hist = g.tail(52)
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=hist["week_start"], y=hist["confirmed_clean"],
                                      name="Reported", line=dict(color=BROWN, width=2)))
            fig3.add_trace(go.Scatter(x=sf["target_week_start"], y=sf["upper_95"],
                                      line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig3.add_trace(go.Scatter(x=sf["target_week_start"], y=sf["lower_95"], fill="tonexty",
                                      fillcolor="rgba(192,88,0,0.22)", line=dict(width=0),
                                      name="95% interval"))
            fig3.add_trace(go.Scatter(x=sf["target_week_start"], y=sf["forecast_confirmed"],
                                      name="SARIMA forecast", line=dict(color=ORANGE, width=2.6),
                                      mode="lines+markers"))
            fig3.update_layout(title=f"{state_focus}: 8-week SARIMA forecast from 2026 W48",
                               xaxis_title="Week starting", yaxis_title="Confirmed cases")
            show_fig(fig3, 380)
        else:
            st.info("State forecasts cover the eight highest-burden states; this state is in the "
                    "map and table but not the forecast set.")


def monthly_state_rates(state: pd.DataFrame, burden: pd.DataFrame) -> pd.DataFrame:
    """Confirmed cases per 100,000 by state (rows) and month (columns)."""
    s = state.copy()
    s["month"] = s["week_start"].dt.to_period("M")
    counts = s.groupby(["month", "state"], as_index=False)["confirmed_clean"].sum()
    months = pd.period_range(counts["month"].min(), counts["month"].max(), freq="M")
    wide = (counts.pivot(index="state", columns="month", values="confirmed_clean")
            .reindex(columns=months).fillna(0.0))
    pop = burden.set_index("state")["population_2022"]
    rates = wide.div(pop, axis=0).mul(1e5).round(3)
    return rates.reindex(burden["state"])


def animated_map(state: pd.DataFrame, burden: pd.DataFrame, geo: dict) -> go.Figure:
    """Monthly choropleth with play/pause and a month slider."""
    rates = monthly_state_rates(state, burden)
    months = list(rates.columns)
    locations = [STATE_TO_GEO.get(s, s) for s in rates.index]
    zmax = max(0.1, math.ceil(float(rates.max().max()) * 10) / 10)
    fig = go.Figure(go.Choropleth(
        geojson=geo, locations=locations, z=rates[months[0]],
        featureidkey="properties.shapeName", colorscale=SEQ_SCALE,
        zmin=0, zmax=zmax, marker_line_color=BROWN, marker_line_width=0.4,
        colorbar=dict(title="per 100k", thickness=14, len=0.6,
                      tickfont=dict(family=FONT, color=BROWN)),
        hovertemplate="%{location}<br>%{z:.2f} per 100k<extra></extra>"))
    fig.frames = [
        go.Frame(name=str(m), data=[go.Choropleth(locations=locations, z=rates[m])])
        for m in months
    ]
    steps = [dict(
        args=[[str(m)], dict(frame=dict(duration=250, redraw=True), mode="immediate",
                            transition=dict(duration=250, easing="cubic-in-out"))],
        label=m.to_timestamp().strftime("%b %Y") if i % 6 == 0 or i == len(months) - 1 else "",
        method="animate") for i, m in enumerate(months)]
    fig.update_layout(
        title="Monthly confirmed incidence per 100,000, 2021–2026",
        height=620,
        margin=dict(l=0, r=0, t=95, b=10),
        updatemenus=[dict(
            type="buttons", direction="left", x=1.0, y=1.16, xanchor="right", yanchor="top",
            showactive=False, pad=dict(t=0, r=8),
            bgcolor=CREAM, bordercolor=AMBER, borderwidth=1,
            font=dict(size=12, color=BROWN, family=FONT),
            buttons=[
                dict(label="Play", method="animate",
                     args=[None, dict(frame=dict(duration=250, redraw=True), fromcurrent=True,
                                      transition=dict(duration=250, easing="cubic-in-out"))]),
                dict(label="Pause", method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate",
                                        transition=dict(duration=0))]),
            ])],
        sliders=[dict(active=0,
                      currentvalue=dict(prefix="Month: ", xanchor="center", visible=True,
                                        font=dict(size=13, color=BROWN, family=FONT)),
                      bgcolor=CREAM, bordercolor=AMBER, borderwidth=1, activebgcolor=ORANGE,
                      tickcolor=AMBER,
                      steps=steps, pad=dict(t=30, b=0), len=0.98, x=0.01,
                      ticklen=0, font=dict(size=10, color=BROWN, family=FONT))])
    fig.update_geos(fitbounds="locations", visible=False, bgcolor="white")
    return fig


def tab_map(d: dict) -> None:
    burden = d["burden"].copy()
    burden["geo_name"] = burden["state"].replace(STATE_TO_GEO)
    left, right = st.columns([1.2, 1])
    with left:
        fig = px.choropleth(
            burden, geojson=d["geo"], locations="geo_name",
            featureidkey="properties.shapeName",
            color="confirmed_rate_2026_per_100k", hover_name="state",
            hover_data={"confirmed_2026_ytd": ":,", "population_2022": ":,.0f",
                        "confirmed_rate_2026_per_100k": ":.2f", "geo_name": False},
            color_continuous_scale=SEQ_SCALE,
            labels={"confirmed_rate_2026_per_100k": "Confirmed per 100,000"},
            title="Confirmed incidence per 100,000 people, 2026 W1–W48",
        )
        fig.update_traces(marker_line_color=BROWN, marker_line_width=0.5)
        fig.update_geos(fitbounds="locations", visible=False, bgcolor="white")
        fig.update_layout(margin=dict(l=0, r=0, t=55, b=0),
                          coloraxis_colorbar=dict(title="per 100k", thickness=14, len=0.6))
        show_fig(fig, 540)
    with right:
        top = burden.sort_values("confirmed_rate_2026_per_100k", ascending=False).head(12)
        fig2 = px.bar(top.sort_values("confirmed_rate_2026_per_100k"),
                      x="confirmed_rate_2026_per_100k", y="state", orientation="h",
                      color="confirmed_rate_2026_per_100k",
                      color_continuous_scale=[CREAM, ORANGE, AMBER, BROWN],
                      labels={"confirmed_rate_2026_per_100k": "Confirmed per 100,000",
                              "state": ""},
                      hover_data=["confirmed_2026_ytd", "population_2022"],
                      title="Highest rates, 2026 year to date")
        fig2.update_coloraxes(showscale=False)
        show_fig(fig2, 500)

    anim = style_fig(animated_map(d["state"], burden, d["geo"]))
    anim.update_layout(height=620, margin=dict(l=0, r=0, t=95, b=10))
    show_fig(anim, top=95)
    st.caption("Confirmed cases per 100,000 residents by month. Press Play or drag the slider.")

    show = burden.sort_values("confirmed_2026_ytd", ascending=False)[
        ["state", "confirmed_2026_ytd", "share_confirmed_2026_pct", "deaths_2026_ytd",
         "population_2022", "confirmed_rate_2026_per_100k", "confirmed_rate_2021_2025_per_100k"]]
    show.columns = ["State", "Confirmed 2026 YTD", "Share 2026 %", "Deaths 2026 YTD",
                    "Population 2022", "Rate 2026 /100k", "Rate 2021–25 (5 y) /100k"]
    st.dataframe(show, hide_index=True, width="stretch", height=380)
    st.caption("Boundaries: geoBoundaries gbOpen NGA ADM1 (GRID3, CC BY 4.0). Population: "
               "2022 NPC/NBS projection via CityPopulation.")


def tab_seasonality(d: dict, period: str) -> None:
    years = d["nat"]["epi_year"].unique().tolist()
    if period == "2024–2026":
        years = [y for y in years if y >= 2024]
    elif period == "2025–2026":
        years = [y for y in years if y >= 2025]
    elif period == "2026 year to date":
        years = [2026]
    nf = d["nat"][d["nat"]["epi_year"].isin(years)]
    # Average over complete years when any are selected; 2026 alone uses its
    # 48 reported weeks (later weeks stay empty rather than being zero).
    prof = (nf[nf["epi_year"] <= 2025].groupby("epi_week")["confirmed_clean"].mean()
            if any(y <= 2025 for y in years) else nf.groupby("epi_week")["confirmed_clean"].mean())
    prof = prof.reindex(range(1, 53))
    fig = go.Figure()
    fig.add_trace(go.Bar(x=prof.index, y=prof.values, name="Mean confirmed per week",
                        marker_color=ORANGE,
                        hovertemplate="Week %{x}: %{y:.1f}<extra></extra>"))
    topw = prof.nlargest(5)
    fig.add_trace(go.Scatter(x=topw.index, y=topw.values, mode="markers+text",
                            name="Five highest weeks", marker=dict(color=BROWN, size=9),
                            text=[f"W{w}" for w in topw.index], textposition="top center"))
    fig.update_layout(title="Average weekly confirmed cases by epidemiological week",
                      xaxis_title="Epidemiological week", yaxis_title="Mean confirmed cases",
                      xaxis=dict(range=[0.5, 52.5], dtick=4), bargap=0.3)
    show_fig(fig, 400)

    nf = nf.copy()
    nf["year_label"] = nf["epi_year"].astype(str)
    fig2 = px.line(nf, x="epi_week", y="confirmed_clean", color="year_label",
                   labels={"epi_week": "Epidemiological week",
                           "confirmed_clean": "Confirmed cases", "year_label": "Year"},
                   title="Week-by-week confirmed cases compared across years",
                   color_discrete_sequence=STATE_COLOURS)
    fig2.update_layout(xaxis=dict(range=[0.5, 52.5], dtick=4))
    show_fig(fig2, 400)
    st.caption("Profile averages complete years (2021–2025) unless only 2026 is selected.")


def tab_forecasts(d: dict, model: str) -> None:
    fc = d["fc"]
    nat = d["nat"]
    g = fc[fc["model"] == model].sort_values("horizon")
    colour = MODEL_COLOURS.get(model, ORANGE)
    hist = nat.tail(26)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["week_start"], y=hist["confirmed_clean"], name="Reported",
                            line=dict(color=BROWN, width=2.2), mode="lines+markers",
                            marker=dict(size=4)))
    fig.add_trace(go.Scatter(x=g["target_week_start"], y=g["upper_95"], line=dict(width=0),
                            showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=g["target_week_start"], y=g["lower_95"], fill="tonexty",
                            fillcolor="rgba(192,88,0,0.22)", line=dict(width=0),
                            name="95% interval"))
    fig.add_trace(go.Scatter(x=g["target_week_start"], y=g["forecast_confirmed"],
                            name=f"{model} forecast",
                            line=dict(color=colour, width=2.6),
                            mode="lines+markers+text",
                            text=[f"{v:.0f}" for v in g["forecast_confirmed"]],
                            textposition="top center", textfont=dict(color=BROWN)))
    fig.add_vline(x=nat["week_start"].iloc[-1], line_dash="dash", line_color=AMBER)
    fig.update_layout(title=f"{model}: last 26 weeks and 8-week forecast",
                      xaxis_title="Week starting", yaxis_title="Confirmed cases")
    show_fig(fig, 430)

    cols = st.columns(3)
    for col, h in zip(cols, (1, 4, 8)):
        r = g[g["horizon"] == h].iloc[0]
        col.metric(f"+{h} weeks: {int(r['target_year'])} W{int(r['target_week']):02d}",
                   f"{r['forecast_confirmed']:.0f}",
                   f"95% interval {r['lower_95']:.0f}–{r['upper_95']:.0f}", delta_color="off")

    show = g[["target_year", "target_week", "forecast_confirmed", "lower_95", "upper_95"]].copy()
    show.columns = ["Year", "Epi week", "Forecast confirmed", "Lower 95%", "Upper 95%"]
    st.dataframe(show, hide_index=True, width="stretch")
    st.caption("Target weeks: 2026 W49–W53 and 2027 W1–W3 (2026 has 53 ISO weeks). "
               "Ensemble = mean of ARIMA, SARIMA and Prophet.")


def tab_rt(d: dict) -> None:
    rt = d["rt"].dropna(subset=["rt_mean"]).copy()
    last = rt.iloc[-1]
    cols = st.columns(3)
    cols[0].metric("Latest Rt, 2026 W48", f"{last['rt_mean']:.2f}",
                   f"95% credible interval {last['rt_lower']:.2f}–{last['rt_upper']:.2f}",
                   delta_color="off")
    cols[1].metric("Weeks with lower bound > 1", f"{int(rt['rt_above_1'].sum())}",
                   f"of {len(rt)} estimated weeks", delta_color="off")
    peak = rt.loc[rt["rt_mean"].idxmax()]
    cols[2].metric("Highest posterior mean", f"{peak['rt_mean']:.2f}",
                   f"{int(peak['epi_year'])} W{int(peak['epi_week'])}", delta_color="off")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rt["week_start"], y=rt["rt_upper"], line=dict(width=0),
                            showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=rt["week_start"], y=rt["rt_lower"], fill="tonexty",
                            fillcolor="rgba(192,88,0,0.22)", line=dict(width=0),
                            name="95% credible interval"))
    fig.add_trace(go.Scatter(x=rt["week_start"], y=rt["rt_mean"],
                            name="Posterior mean Rt (4-week window)",
                            line=dict(color=AMBER, width=2)))
    fig.add_hline(y=1, line_dash="dash", line_color=BROWN, annotation_text="Rt = 1",
                  annotation_position="top left")
    fig.update_layout(title="Time-varying reproduction number (renewal equation)",
                      xaxis_title="Week", yaxis_title="Rt")
    show_fig(fig, 430)
    st.caption("Serial interval: gamma, mean 12 days (SD 5), lags 1–10 weeks. "
               "Gamma(1,1) prior; 4-week trailing window.")


def tab_evaluation(d: dict) -> None:
    m = d["metrics"].copy()
    m["horizon_label"] = m["horizon_weeks"].astype(str) + " weeks"
    st.markdown("23 rolling origins, 2025 W1 to 2026 W40; every model is refit every 4 weeks. "
                "Errors are scored at 4 and 8 weeks.")
    fig = px.bar(m, x="WAPE_pct", y="model", color="horizon_label", barmode="group",
                 orientation="h", color_discrete_map={"4 weeks": AMBER, "8 weeks": ORANGE},
                 labels={"WAPE_pct": "WAPE (%)", "model": "", "horizon_label": "Horizon"},
                 title="Weighted absolute percentage error by model and horizon",
                 hover_data=["MAE", "RMSE", "MASE"])
    fig.update_yaxes(categoryorder="array", categoryarray=list(reversed(MODEL_ORDER)))
    show_fig(fig, 400)

    left, right = st.columns([1, 1])
    for col, h in zip((left, right), (4, 8)):
        with col:
            sub = m[m["horizon_weeks"] == h].sort_values("WAPE_pct")
            show = sub[["model", "MAE", "RMSE", "WAPE_pct", "MASE", "mean_error",
                        "n_origins"]].copy()
            show.columns = ["Model", "MAE", "RMSE", "WAPE %", "MASE", "Mean error", "Origins"]
            st.markdown(f"**{h}-week horizon**")
            st.dataframe(show, hide_index=True, width="stretch", height=270)
    st.caption("WAPE = sum(|error|) / sum(actual). MASE uses the in-sample seasonal-naive MAE. "
               "Mean error = forecast − actual.")


def tab_scenarios(d: dict) -> None:
    sc = d["scenarios"]
    hist = d["nat"].tail(16)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["week_start"], y=hist["confirmed_clean"], name="Reported",
                            line=dict(color=BROWN, width=2.2), mode="lines+markers"))
    styles = {
        "Baseline": dict(color=AMBER, dash="solid"),
        "Increasing transmission": dict(color=ORANGE, dash="solid"),
        "Declining transmission": dict(color=BROWN_MID, dash="dash"),
    }
    for name, g in sc.groupby("scenario", sort=False):
        g = g.sort_values("horizon")
        style = styles[name]
        fig.add_trace(go.Scatter(
            x=g["target_week_start"], y=g["projected_confirmed"],
            name=f"{name} (Rt {g['rt_assumed'].iloc[0]:.2f})",
            line=dict(color=style["color"], width=2.4, dash=style["dash"]),
            mode="lines+markers"))
    fig.update_layout(title="Projections from 2026 W48 under three Rt assumptions",
                      xaxis_title="Week starting", yaxis_title="Projected confirmed cases")
    show_fig(fig, 430)
    show = d["scen_sum"][["scenario", "rt_assumed", "total_4w", "total_8w", "peak_target",
                          "peak_projected", "description"]].copy()
    show.columns = ["Scenario", "Rt assumed", "4-week total", "8-week total", "Peak week",
                    "Peak weekly cases", "Assumption"]
    st.dataframe(show, hide_index=True, width="stretch")
    st.caption("Baseline holds Rt at its latest value. Increasing assumes Rt 1.5; declining, "
               "0.9. Same serial interval as the Rt estimates.")


def main() -> None:
    st.set_page_config(page_title="Lassa fever in Nigeria | Outbreak Forecasting",
                       layout="wide", initial_sidebar_state="expanded")
    d = load_data()
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;500;600;700&display=swap');
        html {{ scroll-behavior: smooth; }}
        .stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea,
        .stApp button, .stApp select, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stApp table, div[data-testid="stMetricValue"], div[data-testid="stMetricLabel"],
        div[data-testid="stMarkdownContainer"] {{
            font-family: 'Montserrat', 'Segoe UI', sans-serif;
        }}
        .stApp {{ background: #FFFFFF; color: {BROWN}; }}
        h1 {{ color: {AMBER}; font-weight: 700; letter-spacing: -0.02em; }}
        h2, h3 {{ color: {AMBER}; font-weight: 600; }}
        section[data-testid="stSidebar"] {{
            background: {CREAM}; border-right: 1px solid rgba(113, 54, 0, .18);
        }}
        section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] h2 {{ color: {BROWN}; }}
        section[data-testid="stSidebar"] a {{ color: {ORANGE}; transition: color .2s ease; }}
        section[data-testid="stSidebar"] a:hover {{ color: {AMBER}; }}

        @keyframes riseIn {{
            from {{ opacity: 0; transform: translateY(10px); }}
            to {{ opacity: 1; transform: none; }}
        }}
        @keyframes fadeIn {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}

        div[data-testid="stMetric"] {{
            background: {CREAM}; border: 1px solid rgba(113, 54, 0, .22);
            border-left: 4px solid {ORANGE}; border-radius: 8px; padding: 12px 14px;
            animation: riseIn .45s cubic-bezier(.22, .7, .3, 1) both;
            transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease;
        }}
        div[data-testid="stMetric"]:hover {{
            transform: translateY(-3px); border-color: {ORANGE};
            box-shadow: 0 8px 20px rgba(56, 36, 13, .16);
        }}
        div[data-testid="stColumn"]:nth-child(1) div[data-testid="stMetric"] {{ animation-delay: .03s; }}
        div[data-testid="stColumn"]:nth-child(2) div[data-testid="stMetric"] {{ animation-delay: .09s; }}
        div[data-testid="stColumn"]:nth-child(3) div[data-testid="stMetric"] {{ animation-delay: .15s; }}
        div[data-testid="stColumn"]:nth-child(4) div[data-testid="stMetric"] {{ animation-delay: .21s; }}
        div[data-testid="stMetricLabel"] p {{ color: {AMBER}; font-weight: 500; }}
        div[data-testid="stMetricValue"] {{ color: {BROWN}; font-weight: 600; }}

        .st-key-kpi_cards div[data-testid="stHorizontalBlock"] {{ align-items: stretch; }}
        .st-key-kpi_cards div[data-testid="stColumn"] {{
            display: flex; flex-direction: column;
            flex: 1 1 0 !important; width: 0 !important; min-width: 0;
        }}
        .st-key-kpi_cards div[data-testid="stColumn"] > div {{ flex: 1 1 auto; }}
        .st-key-kpi_cards div[data-testid="stMetric"] {{
            flex: 1 1 auto; height: 100%; min-height: 116px;
            display: flex; flex-direction: column; justify-content: center;
            box-sizing: border-box;
        }}

        div[data-testid="stPlotlyChart"] {{
            border-radius: 10px; animation: fadeIn .5s ease both;
            transition: box-shadow .25s ease;
        }}
        div[data-testid="stPlotlyChart"]:hover {{
            box-shadow: 0 10px 26px rgba(56, 36, 13, .12);
        }}
        div[data-testid="stDataFrame"] {{
            border: 1px solid rgba(113, 54, 0, .18); border-radius: 8px;
            transition: box-shadow .25s ease;
        }}
        div[data-testid="stDataFrame"]:hover {{
            box-shadow: 0 6px 16px rgba(56, 36, 13, .10);
        }}

        button[data-baseweb="tab"] {{
            color: {AMBER}; border-radius: 6px 6px 0 0;
            transition: color .2s ease, background-color .2s ease;
        }}
        button[data-baseweb="tab"]:hover {{
            color: {ORANGE}; background: rgba(192, 88, 0, .07);
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {ORANGE}; font-weight: 600;
        }}
        div[data-baseweb="tab-highlight"] {{
            background-color: {ORANGE} !important;
            transition: width .25s ease, transform .25s ease;
        }}
        div[data-baseweb="select"] > div {{
            border-color: rgba(113, 54, 0, .30) !important;
            transition: border-color .2s ease, box-shadow .2s ease;
        }}
        div[data-baseweb="select"] > div:hover {{
            border-color: {ORANGE} !important;
            box-shadow: 0 0 0 2px rgba(192, 88, 0, .12);
        }}
        .stButton > button, .stDownloadButton > button {{
            transition: transform .15s ease, box-shadow .15s ease, background-color .15s ease;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            transform: translateY(-2px); box-shadow: 0 5px 14px rgba(56, 36, 13, .18);
        }}
        @media (prefers-reduced-motion: reduce) {{
            *, *::before, *::after {{
                animation-duration: .01ms !important; transition-duration: .01ms !important;
            }}
        }}
        </style>
        """, unsafe_allow_html=True)
    st.title("Lassa fever in Nigeria, 2021–2026")
    st.caption("NCDC weekly situation reports. Latest report: 2026 W48.")

    with st.sidebar:
        st.header("Filters")
        st.selectbox("Disease", ["Lassa fever"], index=0)
        state_focus = st.selectbox("State focus",
                                   ["All states (national)"] + d["burden"]["state"].tolist(),
                                   index=0)
        period = st.selectbox("Period", ["Full window (2021–2026)", "2024–2026", "2025–2026",
                                         "2026 year to date"], index=0)
        model = st.selectbox("Forecast model",
                             ["Ensemble", "SARIMA", "ARIMA", "Prophet", "Seasonal naive", "Naive"],
                             index=0)
        st.divider()
        st.markdown("[NCDC situation reports]"
                    "(https://ncdc.gov.ng/diseases/sitreps/?cat=5&name=An%20update%20of%20Lassa%20fever%20outbreak%20in%20Nigeria)")

    nat_f = filter_years(d["nat"], period)
    tabs = st.tabs(["National overview", "Epidemic curves", "State map & rates",
                    "Seasonality", "Forecasts", "Rt", "Model evaluation", "Scenarios"])
    with tabs[0]:
        tab_overview(d, nat_f)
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
        tab_evaluation(d)
    with tabs[7]:
        tab_scenarios(d)


if __name__ == "__main__":
    main()
