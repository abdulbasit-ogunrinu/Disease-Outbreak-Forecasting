"""Forecasting models, walk-forward evaluation and final 4/8-week forecasts.

Models
------
Naive             last observed weekly confirmed count (flat)
Seasonal naive    count from 52 weeks earlier
ARIMA             order selected by AIC on 2021-2024, refitted at each origin
SARIMA            ARIMA order plus seasonal (P, 0, Q, 52) selected by AIC
Prophet           additive trend + yearly seasonality + uncertainty interval

Evaluation
----------
Rolling origins every 4 weeks from 2025 W1 to 2026 W40 (23 origins). Each
model is refitted on data up to the origin and evaluated separately at horizon
h=4 and h=8 weeks with MAE, RMSE, WAPE and MASE (in-sample seasonal-naive
scaling). A final refit on 2021 W1-2026 W48 produces forecasts for the next
8 weeks.

Outputs
-------
outputs/forecasts/walk_forward_predictions.csv
outputs/forecasts/national_forecasts_4_8w.csv
outputs/forecasts/national_forecasts_long.csv
outputs/tables/model_evaluation_metrics.csv
outputs/tables/forecast_order_selection.csv
outputs/figures/fig_walk_forward.png
outputs/figures/fig_model_metrics.png
"""

from __future__ import annotations

import logging
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from config import (FORECASTS, MODEL_COLOURS, PALETTE, TABLES, load_national,
                    save_fig, setup_style)

warnings.filterwarnings("ignore")
logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

HORIZONS = [4, 8]
ORIGIN_STEP = 4
FIRST_ORIGIN = (2025, 1)
LAST_ORIGIN = (2026, 40)
SEASON = 52
MODELS = ["Naive", "Seasonal naive", "ARIMA", "SARIMA", "Prophet", "Ensemble"]


# ---------------------------------------------------------------------------
# Model fitting helpers
# ---------------------------------------------------------------------------

def select_orders(y_train: pd.Series) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Pick ARIMA (p,d,q) and SARIMA seasonal (P,0,Q,52) by AIC."""
    rows = []
    best_aic, best_order, best_d = np.inf, (1, 1, 1), 1
    for d in (0, 1):
        for p in range(0, 4):
            for q in range(0, 4):
                if p + q > 4:
                    continue
                try:
                    res = ARIMA(y_train, order=(p, d, q),
                                trend="c" if d == 0 else "n").fit()
                    rows.append({"model": "ARIMA", "p": p, "d": d, "q": q,
                                 "P": 0, "D": 0, "Q": 0, "aic": round(float(res.aic), 2)})
                    if res.aic < best_aic:
                        best_aic, best_order, best_d = res.aic, (p, d, q), d
                except Exception:
                    continue
    order = best_order
    best_s_aic, best_seasonal = np.inf, (1, 0, 1)
    for P in (0, 1):
        for Q in (0, 1):
            if P == 0 and Q == 0:
                continue
            try:
                res = SARIMAX(y_train, order=order, seasonal_order=(P, 0, Q, SEASON),
                              trend="c" if best_d == 0 else "n",
                              enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                rows.append({"model": "SARIMA", "p": order[0], "d": order[1], "q": order[2],
                             "P": P, "D": 0, "Q": Q, "aic": round(float(res.aic), 2)})
                if res.aic < best_s_aic:
                    best_s_aic, best_seasonal = res.aic, (P, 0, Q)
            except Exception:
                continue
    return order, best_seasonal


def arima_forecast(y: pd.Series, order: tuple[int, int, int], steps: int):
    res = ARIMA(y, order=order, trend="c" if order[1] == 0 else "n").fit()
    fc = res.get_forecast(steps=steps)
    mean = np.clip(np.asarray(fc.predicted_mean, dtype=float), 0, None)
    ci = np.asarray(fc.conf_int(alpha=0.05), dtype=float)
    return mean, np.clip(ci[:, 0], 0, None), ci[:, 1]


def sarima_forecast(y: pd.Series, order, seasonal, steps: int):
    res = SARIMAX(y, order=order, seasonal_order=(*seasonal[:3], SEASON),
                  trend="c" if order[1] == 0 else "n",
                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    fc = res.get_forecast(steps=steps)
    mean = np.clip(np.asarray(fc.predicted_mean, dtype=float), 0, None)
    ci = np.asarray(fc.conf_int(alpha=0.05), dtype=float)
    return mean, np.clip(ci[:, 0], 0, None), ci[:, 1]


def prophet_forecast(df: pd.DataFrame, steps: int, dates: pd.DatetimeIndex):
    from prophet import Prophet

    train = pd.DataFrame({"ds": df["week_start"].values, "y": df["confirmed_clean"].values})
    model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False,
                    seasonality_mode="additive", interval_width=0.95,
                    seasonality_prior_scale=10)
    model.fit(train)
    future = pd.DataFrame({"ds": dates})
    fc = model.predict(future)
    mean = np.clip(fc["yhat"].to_numpy(), 0, None)
    lower = np.clip(fc["yhat_lower"].to_numpy(), 0, None)
    upper = np.clip(fc["yhat_upper"].to_numpy(), 0, None)
    return mean, lower, upper


def naive_forecast(y: pd.Series, steps: int):
    v = float(y.iloc[-1])
    arr = np.full(steps, v)
    return arr, arr.copy(), arr.copy()


def seasonal_naive_forecast(y: pd.Series, steps: int):
    hist = y.to_numpy(dtype=float)
    out = []
    for h in range(1, steps + 1):
        idx = len(hist) - SEASON + ((h - 1) % SEASON)
        out.append(float(hist[idx]) if idx >= 0 else float(np.mean(hist)))
    arr = np.asarray(out, dtype=float)
    return arr, arr.copy(), arr.copy()


# ---------------------------------------------------------------------------
# Walk-forward evaluation
# ---------------------------------------------------------------------------

def walk_forward(df: pd.DataFrame, order, seasonal) -> pd.DataFrame:
    idx = df.set_index(["epi_year", "epi_week"])
    origins = []
    y, w = FIRST_ORIGIN
    while (y, w) <= LAST_ORIGIN:
        if (y, w) in idx.index:
            pos = int(idx.index.get_loc((y, w)))
            if pos + max(HORIZONS) < len(df):
                origins.append(pos)
        w += ORIGIN_STEP
        if w > 52:
            w -= 52
            y += 1

    records = []
    for k, pos in enumerate(origins, start=1):
        hist = df.iloc[: pos + 1]
        y_train = hist["confirmed_clean"].astype(float).reset_index(drop=True)
        dates = pd.DatetimeIndex(df["week_start"].iloc[pos + 1: pos + 1 + max(HORIZONS)])
        actual = df["confirmed_clean"].to_numpy(dtype=float)[pos + 1: pos + 1 + max(HORIZONS)]
        steps = len(dates)
        preds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        preds["Naive"] = naive_forecast(y_train, steps)
        preds["Seasonal naive"] = seasonal_naive_forecast(y_train, steps)
        try:
            preds["ARIMA"] = arima_forecast(y_train, order, steps)
        except Exception as exc:
            print("  ARIMA failed at origin", k, exc)
        try:
            preds["SARIMA"] = sarima_forecast(y_train, order, seasonal, steps)
        except Exception as exc:
            print("  SARIMA failed at origin", k, exc)
        try:
            preds["Prophet"] = prophet_forecast(hist, steps, dates)
        except Exception as exc:
            print("  Prophet failed at origin", k, exc)
        if all(m in preds for m in ("ARIMA", "SARIMA", "Prophet")):
            stacked = np.vstack([preds[m][0] for m in ("ARIMA", "SARIMA", "Prophet")])
            lo = np.vstack([preds[m][1] for m in ("ARIMA", "SARIMA", "Prophet")])
            hi = np.vstack([preds[m][2] for m in ("ARIMA", "SARIMA", "Prophet")])
            preds["Ensemble"] = (stacked.mean(axis=0), lo.min(axis=0), hi.max(axis=0))
        for model, (mean, lo, hi) in preds.items():
            for h in range(1, steps + 1):
                records.append({
                    "origin_year": int(hist["epi_year"].iloc[-1]),
                    "origin_week": int(hist["epi_week"].iloc[-1]),
                    "origin_index": pos,
                    "horizon": h,
                    "model": model,
                    "target_year": int(df["epi_year"].iloc[pos + h]),
                    "target_week": int(df["epi_week"].iloc[pos + h]),
                    "target_week_start": df["week_start"].iloc[pos + h],
                    "forecast": round(float(mean[h - 1]), 3),
                    "lower_95": round(float(lo[h - 1]), 3),
                    "upper_95": round(float(hi[h - 1]), 3),
                    "actual": float(actual[h - 1]),
                })
        print(f"walk-forward origin {k}/{len(origins)}: {hist['period'].iloc[-1]}")
    return pd.DataFrame(records)


def metrics_table(wf: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    y_all = df["confirmed_clean"].astype(float)
    for h in HORIZONS:
        sub_h = wf[wf["horizon"] == h]
        for model in MODELS:
            g = sub_h[sub_h["model"] == model].dropna(subset=["forecast"])
            if g.empty:
                continue
            err = g["forecast"] - g["actual"]
            # MASE scaling: seasonal-naive MAE on the training history at each
            # origin (use the full series up to 2026 W40 as a stable proxy is
            # avoided; compute per-origin and average).
            scales = []
            for _, row in g.iterrows():
                origin_pos = int(row["origin_index"])
                hist = y_all.iloc[max(0, origin_pos - len(y_all)): origin_pos + 1]
                denom = hist.diff(SEASON).abs().dropna().mean() if len(hist) > SEASON else hist.diff().abs().dropna().mean()
                scales.append(denom)
            mase = float(np.mean(np.abs(err) / np.asarray(scales)))
            rows.append({
                "horizon_weeks": h, "model": model, "n_origins": int(g["origin_index"].nunique()),
                "MAE": round(float(np.mean(np.abs(err))), 2),
                "RMSE": round(float(np.sqrt(np.mean(err ** 2))), 2),
                "WAPE_pct": round(float(100 * np.abs(err).sum() / max(1e-9, g["actual"].sum())), 1),
                "MASE": round(mase, 2),
                "mean_error": round(float(err.mean()), 2),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Final forecasts
# ---------------------------------------------------------------------------

def final_forecasts(df: pd.DataFrame, order, seasonal) -> pd.DataFrame:
    y = df["confirmed_clean"].astype(float).reset_index(drop=True)
    last_date = df["week_start"].iloc[-1]
    dates = pd.date_range(last_date + pd.Timedelta(weeks=1), periods=max(HORIZONS), freq="W-MON")
    steps = len(dates)
    preds = {
        "Naive": naive_forecast(y, steps),
        "Seasonal naive": seasonal_naive_forecast(y, steps),
        "ARIMA": arima_forecast(y, order, steps),
        "SARIMA": sarima_forecast(y, order, seasonal, steps),
        "Prophet": prophet_forecast(df, steps, dates),
    }
    stacked = np.vstack([preds[m][0] for m in ("ARIMA", "SARIMA", "Prophet")])
    lo = np.vstack([preds[m][1] for m in ("ARIMA", "SARIMA", "Prophet")])
    hi = np.vstack([preds[m][2] for m in ("ARIMA", "SARIMA", "Prophet")])
    preds["Ensemble"] = (stacked.mean(axis=0), lo.min(axis=0), hi.max(axis=0))

    records = []
    for model in MODELS:
        mean, lo_, hi_ = preds[model]
        for h in range(1, steps + 1):
            d = dates[h - 1]
            records.append({
                "model": model, "horizon": h,
                "target_year": int(d.isocalendar().year), "target_week": int(d.isocalendar().week),
                "target_week_start": d.date().isoformat(),
                "forecast_confirmed": round(float(mean[h - 1]), 2),
                "lower_95": round(float(lo_[h - 1]), 2),
                "upper_95": round(float(hi_[h - 1]), 2),
            })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plots(df: pd.DataFrame, wf: pd.DataFrame, metrics: pd.DataFrame, fc: pd.DataFrame) -> None:
    setup_style()
    # Walk-forward at h=4: actual vs each model's 4-week-ahead forecasts
    sub = wf[wf["horizon"] == 4].copy()
    sub["target_date"] = pd.to_datetime(sub["target_week_start"])
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df["week_start"], df["confirmed_clean"], color="#9C8A70", lw=1.0, label="Actual (weekly)")
    for model in ["ARIMA", "SARIMA", "Prophet", "Seasonal naive"]:
        g = sub[sub["model"] == model].sort_values("target_date")
        ax.plot(g["target_date"], g["forecast"], color=MODEL_COLOURS.get(model, PALETTE["brown"]),
                lw=1.6, marker="o", ms=2.5, label=f"{model} (4-week ahead)")
    ax.set_xlim(pd.Timestamp("2024-10-01"), df["week_start"].max() + pd.Timedelta(weeks=4))
    ax.set_ylabel("Confirmed cases")
    ax.set_xlabel("Target week")
    ax.set_title("Walk-forward 4-week-ahead forecasts versus reported confirmed cases")
    ax.legend(loc="upper left", ncol=3, fontsize=8)
    save_fig(fig, "fig_walk_forward.png")

    # Final forecast fan
    fig, ax = plt.subplots(figsize=(12, 5))
    hist = df.tail(60)
    ax.plot(hist["week_start"], hist["confirmed_clean"], color=PALETTE["brown"], lw=1.8, label="Reported (last 60 weeks)")
    dates = pd.to_datetime(fc["target_week_start"])
    for model in ["ARIMA", "SARIMA", "Prophet", "Ensemble"]:
        g = fc[fc["model"] == model].sort_values("horizon")
        xg = pd.to_datetime(g["target_week_start"])
        ax.plot(xg, g["forecast_confirmed"], color=MODEL_COLOURS.get(model),
                marker="o", ms=3, lw=1.8, label=model)
        if model in ("SARIMA", "Prophet", "Ensemble"):
            ax.fill_between(xg, g["lower_95"], g["upper_95"],
                            color=MODEL_COLOURS.get(model), alpha=0.10)
    ax.axvline(df["week_start"].iloc[-1], color=PALETTE["orange"], ls="--", lw=1)
    ax.set_title("National confirmed cases: final 8-week forecasts from 2026 W48")
    ax.set_ylabel("Confirmed cases per week")
    ax.set_xlabel("Week starting")
    ax.legend(ncol=5, fontsize=8, loc="upper left")
    save_fig(fig, "fig_forecast_final.png")

    # Metric bars
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, h in zip(axes, HORIZONS):
        m = metrics[metrics["horizon_weeks"] == h].sort_values("WAPE_pct")
        ax.barh(m["model"], m["WAPE_pct"], color=[MODEL_COLOURS.get(x, PALETTE["amber"]) for x in m["model"]])
        for yi, v in enumerate(m["WAPE_pct"]):
            ax.text(v + 0.3, yi, f"{v:.1f}%", va="center", fontsize=8)
        ax.set_title(f"{h}-week-ahead WAPE (%)")
        ax.set_xlabel("Weighted absolute percentage error (lower is better)")
    fig.suptitle("Walk-forward forecast error by model and horizon", fontweight="bold")
    save_fig(fig, "fig_model_metrics.png")


def main() -> None:
    df = load_national()
    train = df[df["epi_year"] <= 2024]
    order, seasonal = select_orders(train["confirmed_clean"].astype(float).reset_index(drop=True))
    orders = pd.DataFrame([
        {"component": "ARIMA", "p": order[0], "d": order[1], "q": order[2], "P": 0, "D": 0, "Q": 0, "Q_season": 0},
        {"component": "SARIMA", "p": order[0], "d": order[1], "q": order[2],
         "P": seasonal[0], "D": seasonal[1], "Q_season": seasonal[2], "Q": seasonal[2]},
    ])
    orders.to_csv(TABLES / "forecast_order_selection.csv", index=False)
    print("selected ARIMA order", order, "seasonal", seasonal)

    wf = walk_forward(df, order, seasonal)
    wf.to_csv(FORECASTS / "walk_forward_predictions.csv", index=False)
    metrics = metrics_table(wf, df)
    metrics.to_csv(TABLES / "model_evaluation_metrics.csv", index=False)
    print(metrics.to_string(index=False))

    fc = final_forecasts(df, order, seasonal)
    fc.to_csv(FORECASTS / "national_forecasts_long.csv", index=False)
    wide = fc[fc["horizon"].isin(HORIZONS)].copy()
    wide["target"] = wide["target_year"].astype(str) + " W" + wide["target_week"].astype(str).str.zfill(2)
    summary = wide.pivot_table(index=["model"], columns="horizon",
                               values=["forecast_confirmed", "lower_95", "upper_95"], aggfunc="first")
    summary.columns = [f"{a}_h{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(FORECASTS / "national_forecasts_4_8w.csv", index=False)
    print(wide[["model", "horizon", "target", "forecast_confirmed", "lower_95", "upper_95"]].to_string(index=False))

    plots(df, wf, metrics, fc)


if __name__ == "__main__":
    main()
