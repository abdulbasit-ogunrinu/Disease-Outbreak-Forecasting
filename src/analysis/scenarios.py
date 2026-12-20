"""Three transmission scenarios for the national 8-week Lassa fever outlook.

Scenarios are generated with the same renewal equation and serial-interval
distribution used for Rt estimation. The recent posterior mean Rt (4-week
trailing window ending 2026 W48) sets the baseline; the increasing and
declining scenarios assume Rt rises to 1.5 or falls to 0.9 respectively.
Weekly projections are deterministic conditional on the assumed Rt.

Outputs
-------
outputs/forecasts/scenarios_weekly.csv
outputs/tables/scenarios_summary.csv
outputs/figures/fig_scenarios.png
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (FORECASTS, PALETTE, TABLES, load_national, save_fig,
                    setup_style)
from rt_estimation import MAX_LAG, discretise_serial_interval

STEPS = 8
SCENARIOS = {
    "Baseline": {"rt": None, "description": "Latest posterior mean Rt held constant for 8 weeks"},
    "Increasing transmission": {"rt": 1.5, "description": "Rt rises to 1.5 (each case infects 1.5 others on average)"},
    "Declining transmission": {"rt": 0.9, "description": "Rt falls to 0.9 through control measures"},
}


def project(incidence: np.ndarray, rt: float, steps: int = STEPS) -> np.ndarray:
    """Renewal-equation projection with a constant Rt."""
    w = discretise_serial_interval()
    hist = list(np.asarray(incidence, dtype=float))
    out = []
    for _ in range(steps):
        n = len(hist)
        lam = 0.0
        for k in range(1, MAX_LAG + 1):
            if n - k >= 0:
                lam += w[k - 1] * hist[n - k]
        val = rt * lam
        out.append(val)
        hist.append(val)
    return np.asarray(out, dtype=float)


def main() -> None:
    df = load_national()
    rt = pd.read_csv(TABLES / "rt_national_weekly.csv")
    recent = rt.dropna(subset=["rt_mean"]).iloc[-1]
    rt_base = float(recent["rt_mean"])
    last_date = df["week_start"].iloc[-1]
    dates = pd.date_range(last_date + pd.Timedelta(weeks=1), periods=STEPS, freq="W-MON")
    iso_year = np.asarray(dates.isocalendar().year)
    iso_week = np.asarray(dates.isocalendar().week)
    incidence = df["confirmed_clean"].to_numpy(dtype=float)

    rows = []
    for name, spec in SCENARIOS.items():
        r = rt_base if spec["rt"] is None else float(spec["rt"])
        proj = project(incidence, r, STEPS)
        for h in range(1, STEPS + 1):
            rows.append({
                "scenario": name, "horizon": h,
                "target_year": int(iso_year[h - 1]), "target_week": int(iso_week[h - 1]),
                "target_week_start": dates[h - 1].date().isoformat(),
                "rt_assumed": round(r, 3),
                "projected_confirmed": round(float(proj[h - 1]), 2),
                "description": spec["description"],
            })
    out = pd.DataFrame(rows)
    out.to_csv(FORECASTS / "scenarios_weekly.csv", index=False)

    summary = (out.groupby(["scenario", "rt_assumed", "description"], as_index=False)
               .agg(total_4w=("projected_confirmed", lambda s: round(float(s.iloc[:4].sum()), 1)),
                    total_8w=("projected_confirmed", lambda s: round(float(s.sum()), 1)),
                    peak_week=("projected_confirmed", lambda s: int(
                        out.loc[s.idxmax(), "target_week"]) if len(s) else None),
                    peak_projected=("projected_confirmed", "max")))
    peak_rows = out.loc[out.groupby("scenario")["projected_confirmed"].idxmax(),
                        ["scenario", "target_year", "target_week"]].copy()
    peak_rows["peak_target"] = (peak_rows["target_year"].astype(str) + " W"
                                + peak_rows["target_week"].astype(str).str.zfill(2))
    summary = summary.merge(peak_rows[["scenario", "peak_target"]], on="scenario", how="left")
    summary["total_4w"] = summary["total_4w"].round(1)
    summary["total_8w"] = summary["total_8w"].round(1)
    summary["peak_projected"] = summary["peak_projected"].round(1)
    cols = ["scenario", "rt_assumed", "total_4w", "total_8w", "peak_target",
            "peak_week", "peak_projected", "description"]
    summary = summary[cols]
    summary.to_csv(TABLES / "scenarios_summary.csv", index=False)
    print("baseline Rt used:", round(rt_base, 3))
    print(summary.to_string(index=False))
    print(out.pivot(index="horizon", columns="scenario", values="projected_confirmed").round(1).to_string())

    setup_style()
    fig, ax = plt.subplots(figsize=(11, 4.8))
    hist = df.tail(16)
    ax.plot(hist["week_start"], hist["confirmed_clean"], color=PALETTE["brown"], marker="o",
            ms=3, lw=1.8, label="Reported weekly confirmed cases")
    colours = {"Baseline": PALETTE["amber"], "Increasing transmission": PALETTE["orange"],
               "Declining transmission": "#7A6A53"}
    for name, g in out.groupby("scenario"):
        g = g.sort_values("horizon")
        x = pd.to_datetime(g["target_week_start"])
        ax.plot(x, g["projected_confirmed"], marker="o", ms=3, lw=2, color=colours[name],
                label=f"{name} (Rt={g['rt_assumed'].iloc[0]:.2f})")
        ax.fill_between(x, 0, g["projected_confirmed"], color=colours[name], alpha=0.08)
    ax.axvline(last_date, color=PALETTE["brown"], ls="--", lw=1)
    ax.set_title("National confirmed cases: 8-week scenarios from 2026 W48")
    ax.set_ylabel("Weekly confirmed cases")
    ax.set_xlabel("Week starting")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_ylim(bottom=0)
    save_fig(fig, "fig_scenarios.png")


if __name__ == "__main__":
    main()
