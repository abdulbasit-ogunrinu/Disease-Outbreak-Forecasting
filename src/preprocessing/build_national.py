"""Build the cleaned national weekly Lassa fever series (2021-2026).

Input : data/interim/national_weekly_as_reported.csv (one parsed row per report)
Output: data/processed/lassa_national_weekly.csv
        outputs/tables/cleaning_log_national.csv
        data/processed/data_dictionary_national.csv

Cleaning rules
--------------
* Analysis window: epidemiological weeks 2021 W1 to 2026 W48. Pre-2021 reports
  use earlier layouts without a consistent Table 1 and are excluded.
* A week with no usable report is "unreported", not zero.
* For unreported weeks, counts are recovered from year-to-date cumulative totals:
  within each interval between two reported cumulative totals, the residual left
  after subtracting all reported current-week values is split equally across the
  unreported weeks in that interval. Each filled value is flagged
  ``imputed_from_cumulative``.
* Reported current-week values are kept as published. Retrospective revisions are
  quantified separately as the difference between the reported current-week count
  and the increment in the cumulative total over the same week.
* A reported zero stays zero and is flagged ``reported_zero``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "interim" / "national_weekly_as_reported.csv"
OUT = ROOT / "data" / "processed" / "lassa_national_weekly.csv"
LOG = ROOT / "outputs" / "tables" / "cleaning_log_national.csv"
DICT = ROOT / "data" / "processed" / "data_dictionary_national.csv"

YEARS = {2021: 52, 2022: 52, 2023: 52, 2024: 52, 2025: 52, 2026: 48}
METRICS = ["suspected", "confirmed", "probable", "deaths"]


def full_grid() -> pd.DataFrame:
    rows = []
    for year, last_week in YEARS.items():
        for week in range(1, last_week + 1):
            rows.append({"epi_year": year, "epi_week": week})
    return pd.DataFrame(rows)


def week_dates(year: int, week: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Monday-Sunday reporting week. NCDC week 1 is the ISO week that contains 4 January."""
    try:
        start = pd.Timestamp(year=year, month=1, day=4) - pd.Timedelta(days=pd.Timestamp(year=year, month=1, day=4).weekday())
        start = start + pd.Timedelta(weeks=week - 1)
    except ValueError:
        start = pd.NaT
    return start, start + pd.Timedelta(days=6)


def fill_from_cumulative(cur: pd.Series, cum: pd.Series) -> pd.Series:
    """Fill gaps in current-week values using the cumulative totals at reported weeks."""
    filled = cur.copy()
    known_cum_weeks = [i for i in range(len(cum)) if pd.notna(cum.iloc[i])]
    for a, b in zip(known_cum_weeks[:-1], known_cum_weeks[1:]):
        total = float(cum.iloc[b] - cum.iloc[a])
        idx = list(range(a + 1, b + 1))
        observed_sum = float(np.nansum([cur.iloc[i] for i in idx]))
        missing = [i for i in idx if pd.isna(cur.iloc[i])]
        if not missing:
            continue
        residual = total - observed_sum
        # Negative residual means the reported current-week values exceed the
        # cumulative increase (retrospective downward revision). Set to zero
        # rather than inventing negative case counts; the log records the event.
        per_week = max(residual, 0.0) / len(missing)
        for i in missing:
            filled.iloc[i] = per_week
    return filled


def main() -> None:
    raw = pd.read_csv(RAW, dtype={"manifest_week": str, "manifest_date": str})
    ok = raw[(raw["status"] == "ok") & raw["epi_year"].between(2021, 2026)].copy()
    ok["epi_year"] = ok["epi_year"].astype(int)
    ok["epi_week"] = ok["epi_week"].astype(int)
    assert not ok.duplicated(["epi_year", "epi_week"]).any(), "duplicate epi_year/epi_week after parsing"

    grid = full_grid()
    keep = ["epi_year", "epi_week", "epi_year", "file", "pdf_url", "week_start", "week_end", "format",
            "manifest_week", "manifest_date"]
    # Build a clean merge frame with unambiguous column names.
    rep = ok.copy()
    cur_cols = {m: f"current_{m}" for m in METRICS}
    rename_map = {
        "file": "source_pdf",
        "week_start": "reported_week_start",
        "week_end": "reported_week_end",
        **{f"cum_{m}": f"cum_{m}_reported" for m in METRICS},
        "current_cfr": "current_cfr_reported", "current_states": "current_states_reported",
        "current_lgas": "current_lgas_reported",
        "cum_cfr": "cum_cfr_reported", "cum_states": "cum_states_reported",
        "cum_lgas": "cum_lgas_reported",
        **{f"prev_cum_{k}": f"prev_cum_{k}_reported" for k in ["suspected", "confirmed", "probable", "deaths", "cfr", "states", "lgas"]},
    }
    rep = rep.rename(columns=rename_map)
    rep = rep[["epi_year", "epi_week", "source_pdf", "pdf_url", "reported_week_start", "reported_week_end",
               "format"] + list(cur_cols.values()) + [f"cum_{m}_reported" for m in METRICS]
              + [f"current_{k}_reported" for k in ["cfr", "states", "lgas"]]
              + [f"cum_{k}_reported" for k in ["cfr", "states", "lgas"]]
              + [f"prev_cum_{k}_reported" for k in ["suspected", "confirmed", "probable", "deaths", "cfr", "states", "lgas"]]]
    df = grid.merge(rep, on=["epi_year", "epi_week"], how="left")
    df["report_available"] = df["source_pdf"].notna()

    log_rows = []
    for m in METRICS:
        df[f"{m}_reported"] = df[cur_cols[m]]
        # cumulative column was named cum_{m}_reported in the merge frame
        df[f"{m}_clean"] = np.nan
        for year, g in df.groupby("epi_year", sort=True):
            cur = g[f"{m}_reported"].reset_index(drop=True)
            cum = g[f"cum_{m}_reported"].reset_index(drop=True)
            fill = fill_from_cumulative(cur, cum)
            df.loc[g.index, f"{m}_clean"] = fill.values
            # Log every imputed week and any negative residual interval.
            known = [i for i in range(len(cum)) if pd.notna(cum.iloc[i])]
            for i in range(len(fill)):
                if pd.isna(cur.iloc[i]) and pd.notna(fill.iloc[i]):
                    log_rows.append({
                        "epi_year": int(year), "epi_week": int(g["epi_week"].iloc[i]), "metric": m,
                        "issue": "unreported_week_imputed_from_cumulative",
                        "original_value": np.nan, "clean_value": float(fill.iloc[i]),
                    })
                elif pd.isna(cur.iloc[i]):
                    log_rows.append({
                        "epi_year": int(year), "epi_week": int(g["epi_week"].iloc[i]), "metric": m,
                        "issue": "unreported_week_no_cumulative_bracket",
                        "original_value": np.nan, "clean_value": np.nan,
                    })
            for a, b in zip(known[:-1], known[1:]):
                idx = list(range(a + 1, b + 1))
                missing = [i for i in idx if pd.isna(cur.iloc[i])]
                if not missing:
                    continue
                residual = float(cum.iloc[b] - cum.iloc[a] - np.nansum([cur.iloc[i] for i in idx]))
                if residual < 0:
                    log_rows.append({
                        "epi_year": int(year), "epi_week": int(g["epi_week"].iloc[missing[0]]), "metric": m,
                        "issue": f"negative_cumulative_residual_{residual:.0f}_set_to_zero",
                        "original_value": np.nan, "clean_value": 0.0,
                    })
        if m == "confirmed":
            df["confirmed_source"] = np.where(df[f"{m}_reported"].notna(), "reported",
                                              np.where(df[f"{m}_clean"].notna(), "imputed_from_cumulative", "missing"))
            df["confirmed_is_reported_zero"] = (df[f"{m}_reported"] == 0)
        if m == "suspected":
            df["suspected_source"] = np.where(df[f"{m}_reported"].notna(), "reported",
                                              np.where(df[f"{m}_clean"].notna(), "imputed_from_cumulative", "missing"))
        if m == "deaths":
            df["deaths_source"] = np.where(df[f"{m}_reported"].notna(), "reported",
                                           np.where(df[f"{m}_clean"].notna(), "imputed_from_cumulative", "missing"))

    # Reporting dates: use the printed range where present; otherwise the ISO Monday.
    iso_start = []
    for y, w in zip(df["epi_year"], df["epi_week"]):
        s, _ = week_dates(int(y), int(w))
        iso_start.append(s)
    df["iso_week_start"] = iso_start
    df["week_start"] = pd.to_datetime(df["reported_week_start"]).fillna(df["iso_week_start"])
    df["week_end"] = pd.to_datetime(df["reported_week_end"]).fillna(df["week_start"] + pd.Timedelta(days=6))
    df["week_start"] = df["week_start"].dt.strftime("%Y-%m-%d")
    df["week_end"] = df["week_end"].dt.strftime("%Y-%m-%d")
    # Use the printed week_start as date anchor for display and time-series index.
    df["date"] = pd.to_datetime(df["week_start"])

    # Retrospective revision diagnostics for confirmed cases: compare each
    # report's current-week confirmed count with the cumulative increment that
    # the following/neighbouring reports imply for the same week.
    df["confirmed_cum_increment"] = df["cum_confirmed_reported"].diff()
    # reset at each year boundary
    first_of_year = df.groupby("epi_year").head(1).index
    df.loc[first_of_year, "confirmed_cum_increment"] = np.nan
    df["confirmed_reported_minus_increment"] = df["confirmed_reported"] - df["confirmed_cum_increment"]
    df["confirmed_revision_flag"] = np.select(
        [df["confirmed_reported_minus_increment"].abs() > 0,
         df["confirmed_reported_minus_increment"].isna()],
        ["revision_or_gap", "not_computable"], default="consistent")

    # Order and select final documented columns.
    df = df.sort_values(["epi_year", "epi_week"]).reset_index(drop=True)
    cols = [
        "epi_year", "epi_week", "week_start", "week_end", "date",
        "confirmed_reported", "confirmed_clean", "confirmed_source", "confirmed_is_reported_zero",
        "suspected_reported", "suspected_clean", "suspected_source",
        "deaths_reported", "deaths_clean", "deaths_source",
        "probable_reported", "probable_clean",
        "cum_confirmed_reported", "cum_suspected_reported", "cum_deaths_reported", "cum_probable_reported",
        "cum_cfr_reported", "cum_states_reported", "cum_lgas_reported",
        "current_cfr_reported", "current_states_reported", "current_lgas_reported",
        "prev_cum_confirmed_reported", "prev_cum_suspected_reported", "prev_cum_deaths_reported",
        "prev_cum_cfr_reported", "prev_cum_states_reported", "prev_cum_lgas_reported",
        "report_available", "source_pdf", "pdf_url", "reported_week_start", "reported_week_end", "format",
        "confirmed_cum_increment", "confirmed_reported_minus_increment", "confirmed_revision_flag",
    ]
    out = df[cols].copy()
    # Friendly aliases for the four analysis-ready count columns.
    out["confirmed_weekly"] = out["confirmed_clean"]
    out["suspected_weekly"] = out["suspected_clean"]
    out["deaths_weekly"] = out["deaths_clean"]
    out["probable_weekly"] = out["probable_clean"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)

    log = pd.DataFrame(log_rows)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(LOG, index=False)

    # Data dictionary
    dictionary = [
        ("epi_year", "Calendar year of the epidemiological week"),
        ("epi_week", "NCDC epidemiological week number (1-52; 2026 ends at week 48)"),
        ("week_start", "Start date (Monday) of the reporting week; printed date where available, otherwise ISO week Monday"),
        ("week_end", "End date (Sunday) of the reporting week"),
        ("date", "Alias of week_start as a datetime"),
        ("confirmed_reported", "Current-week confirmed cases in the report's Table 1; blank when the week is unreported"),
        ("confirmed_clean", "Analysis-ready weekly confirmed cases: reported value, or imputed from cumulative totals for unreported weeks"),
        ("confirmed_source", "reported, imputed_from_cumulative, or missing"),
        ("confirmed_is_reported_zero", "True when the report was available and reported zero confirmed cases"),
        ("suspected_reported / suspected_clean / suspected_source", "Same structure for suspected cases"),
        ("deaths_reported / deaths_clean / deaths_source", "Same structure for deaths among confirmed cases"),
        ("probable_reported / probable_clean", "Suspected cases classified as probable where reported"),
        ("cum_confirmed_reported", "Year-to-date confirmed cases as printed in the report's cumulative row"),
        ("cum_suspected_reported / cum_deaths_reported / cum_probable_reported", "Other year-to-date cumulative indicators"),
        ("cum_cfr_reported", "Cumulative case fatality ratio (%) as printed"),
        ("cum_states_reported / cum_lgas_reported", "Cumulative number of states and LGAs affected, as printed"),
        ("current_cfr_reported / current_states_reported / current_lgas_reported", "Current-week CFR and affected jurisdictions"),
        ("prev_cum_*", "Same-period cumulative values for the previous year, as printed in the same report"),
        ("report_available", "True when a parsed sitrep exists for the epidemiological week"),
        ("source_pdf", "File name of the parsed NCDC PDF"),
        ("pdf_url", "URL of the PDF on ncdc.gov.ng"),
        ("confirmed_cum_increment", "Week-on-week increase in the reported cumulative confirmed total"),
        ("confirmed_reported_minus_increment", "Reported current-week confirmed cases minus cumulative increment; non-zero values mark retrospective revisions or gaps"),
        ("confirmed_revision_flag", "consistent, revision_or_gap, or not_computable"),
        ("confirmed_weekly / suspected_weekly / deaths_weekly / probable_weekly", "Convenience aliases of the *_clean columns"),
    ]
    pd.DataFrame(dictionary, columns=["column", "description"]).to_csv(DICT, index=False)

    # Console summary
    print(f"clean national rows: {len(out)} | observed reports: {out['report_available'].sum()} | imputed confirmed weeks: {(out['confirmed_source'] == 'imputed_from_cumulative').sum()}")
    for y, g in out.groupby("epi_year"):
        print(f"  {y}: weeks={len(g)} reported={int(g['report_available'].sum())} "
              f"confirmed_sum={g['confirmed_weekly'].sum():.0f} "
              f"last_cum={g['cum_confirmed_reported'].dropna().iloc[-1] if g['cum_confirmed_reported'].notna().any() else float('nan'):.0f} "
              f"peak={int(g.loc[g['confirmed_weekly'].idxmax(), 'epi_week'])} ({g['confirmed_weekly'].max():.0f})")
    print("\nImputation log:")
    print(log.to_string(index=False) if len(log) else "  none")


if __name__ == "__main__":
    main()
