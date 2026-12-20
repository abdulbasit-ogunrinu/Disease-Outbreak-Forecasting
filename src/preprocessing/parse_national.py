"""Parse the NCDC page-1 summary table into a tidy national weekly series.

Input : data/interim/national_table1_raw.csv (page-1 text and table per report)
Output: data/interim/national_weekly_as_reported.csv

Each report is parsed independently. Where the report was published with the
current-week row ("as reported") that value is kept, and the report's
year-to-date cumulative figure is kept alongside it so that retrospective
revisions can be quantified later.
"""

from __future__ import annotations

import json
import re
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "interim" / "national_table1_raw.csv"
OUT = ROOT / "data" / "interim" / "national_weekly_as_reported.csv"

MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}

# A standalone summary line: 4 integer counts followed by a percentage.
SUMMARY_LINE = re.compile(
    r"^(Cumulative\s+)?(\d[\d,]*)\s+(\d[\d,]*)\s+(\d[\d,]*)\s+(\d[\d,]*)\s+(\d+(?:\.\d+)?)\s*%\s*$",
    re.IGNORECASE,
)
# Anywhere on a line: four integer counts, followed by a percentage when deaths > 0.
NUMBER_SUMMARY = re.compile(
    r"^(?:[^0-9]*?)?(\d[\d,]*)\s+(\d[\d,]*)\s+(\d[\d,]*)\s+(\d[\d,]*)(?:\s+(\d+(?:\.\d+)?)\s*%)?"
)
# Same figures printed on the label line, e.g. "Current week 217 24 0 6 25.0% State(s): 6".
INLINE_SUMMARY = re.compile(
    r"^(Current\s*week|Cumulative)\s+(\d[\d,]*)\s+(\d[\d,]*)\s+(\d[\d,]*)\s+(\d[\d,]*)\s+(\d+(?:\.\d+)?)\s*%",
    re.IGNORECASE,
)
# Early-2020 cumulative line: two years interleaved (2019 and 2020).
PAIR_LINE = re.compile(
    r"^(\d[\d,]*)\s+(\d[\d,]*)\s+(\d[\d,]*)\s+(\d[\d,]*)\s+(\d[\d,]*)\s+(\d[\d,]*)\s+"
    r"(\d+(?:\.\d+)?)\s*%\s+(\d+(?:\.\d+)?)\s*%$"
)

WEEK_RE_1 = re.compile(r"Epi\s*[Ww]eek\s*[:\-]?\s*(\d{1,2})\s*[:\-]\s*\d{1,2}")
WEEK_RE_2 = re.compile(r"Epi\s*[Ww]eek\s*[:\-]?\s*(\d{1,2})\s*[,\s]\s*(20\d{2})")
WEEK_RE_3 = re.compile(r"Epi\s*[Ww]eek\s*[:\-]?\s*(\d{1,2})")
YEAR_RE = re.compile(r"\b(20(?:1[7-9]|2\d))\b")


def to_int(text: str) -> int:
    return int(text.replace(",", ""))


def _num_tokens(s: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)?", s)


def normalise_dates(text: str) -> str:
    """Insert spaces around digits/letters so that tightly set PDFs still parse.

    'EpiWeek49:6-12December2021' becomes 'EpiWeek 49:6 - 12 December 2021'.
    """
    t = text.replace("\u2013", "-").replace("\u2014", "-")
    t = re.sub(r"(?<=[A-Za-z])(?=\d)", " ", t)
    t = re.sub(r"(?<=\d)(?=[A-Za-z])", " ", t)
    t = re.sub(r"\s*-\s*", " - ", t)
    t = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", t)
    t = t.replace(",", " ")
    return re.sub(r"\s+", " ", t)


def parse_header(p1_text: str, manifest_week: str, manifest_date: str) -> dict:
    """Pull epidemiological week and year from the PDF header, falling back to the file name."""
    head = normalise_dates(p1_text[:700])
    out: dict = {}
    week = None
    for pattern in (WEEK_RE_1, WEEK_RE_2, WEEK_RE_3):
        m = pattern.search(head)
        if m and 1 <= int(m.group(1)) <= 53:
            week = int(m.group(1))
            break
    out["epi_week"] = week
    start, end = parse_week_range(head)
    if out["epi_week"] is None:
        out["epi_week"] = int(manifest_week)
        out["week_from_filename"] = True

    # Anchor the epidemiological year on the publication date in the file name. Week 1
    # published in December belongs to the following year; weeks 50-53 published in
    # January belong to the previous year.
    month = int(manifest_date[2:4])
    year = 2000 + int(manifest_date[4:6])
    if out["epi_week"] == 1 and month == 12:
        year += 1
    elif out["epi_week"] >= 50 and month == 1:
        year -= 1
    out["epi_year"] = year

    # Use the printed reporting dates only when they agree with that year.
    if start and end and int(start[:4]) == year:
        out["week_start_header"] = start
        out["week_end_header"] = end
    else:
        out["week_start_header"] = None
        out["week_end_header"] = None
    return out


def parse_week_range(text: str) -> tuple[str | None, str | None]:
    """Parse reporting-week ranges such as
    '06 March - 12 March 2023', '23rd November - 29th November 2026',
    '05-11 April 2021', '9 - 15 January 2023', '20th December, 2020 - 3rd January, 2021'.
    """
    t = text.replace("\u2013", "-").replace("\u2014", "-")
    t = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", t)
    t = t.replace(",", " ")
    t = re.sub(r"\s+", " ", t)

    # Both dates carry a year.
    m = re.search(r"(\d{1,2})\s+([A-Za-z]+)\s+(20\d{2})\s*-\s*(\d{1,2})\s+([A-Za-z]+)\s+(20\d{2})", t)
    if m:
        d1, mon1, y1, d2, mon2, y2 = m.groups()
        if mon1.lower() in MONTHS and mon2.lower() in MONTHS:
            try:
                return (date(int(y1), MONTHS[mon1.lower()], int(d1)).isoformat(),
                        date(int(y2), MONTHS[mon2.lower()], int(d2)).isoformat())
            except ValueError:
                return None, None

    # A year only at the end; the start date may fall in the previous year.
    m = re.search(r"(\d{1,2})\s+([A-Za-z]+)\s*-\s*(\d{1,2})\s+([A-Za-z]+)\s+(20\d{2})", t)
    if m:
        d1, mon1, d2, mon2, year = m.groups()
        if mon1.lower() in MONTHS and mon2.lower() in MONTHS:
            month1, month2 = MONTHS[mon1.lower()], MONTHS[mon2.lower()]
            year1 = int(year) - 1 if month1 > month2 else int(year)
            try:
                return (date(year1, month1, int(d1)).isoformat(),
                        date(int(year), month2, int(d2)).isoformat())
            except ValueError:
                return None, None

    # Same month written once: '05-11 April 2021'.
    m = re.search(r"(\d{1,2})\s*-\s*(\d{1,2})\s+([A-Za-z]+)\s+(20\d{2})", t)
    if m:
        d1, d2, mon, year = m.groups()
        if mon.lower() in MONTHS:
            try:
                return (date(int(year), MONTHS[mon.lower()], int(d1)).isoformat(),
                        date(int(year), MONTHS[mon.lower()], int(d2)).isoformat())
            except ValueError:
                return None, None
    return None, None


def parse_report(row: pd.Series) -> dict:
    p1 = str(row["p1_text"]).replace("\u2013", "-").replace("\u2014", "-")
    lines = [ln.strip() for ln in p1.split("\n") if ln.strip()]
    header = parse_header(p1, str(row["manifest_week"]), str(row["manifest_date"]).zfill(6))

    out: dict = {
        "file": row["file"], "pdf_url": row["pdf_url"],
        "manifest_week": row["manifest_week"], "manifest_date": row["manifest_date"],
        "epi_week": header["epi_week"], "epi_year": header["epi_year"],
        "week_start": header["week_start_header"], "week_end": header["week_end_header"],
    }

    # Limit the search to the section before "Highlights" where the summary table lives.
    cut = len(lines)
    for i, line in enumerate(lines):
        if re.match(r"^Highlights?", line, re.IGNORECASE):
            cut = i
            break
    section = lines[:cut] if cut > 5 else lines[:45]

    summaries = []
    pair_line = None
    for i, line in enumerate(section):
        compact = re.sub(r"\s+", " ", line)
        pair = PAIR_LINE.match(compact)
        if pair:
            pair_line = pair
            continue
        m = NUMBER_SUMMARY.search(compact)
        if not m:
            continue
        is_cumulative = bool(re.match(r"^cumulative\b", compact, re.IGNORECASE))
        if not is_cumulative and len(section) > 1:
            prev = " ".join(section[max(0, i - 2): i])
            if re.search(r"\bCumulative\b", prev, re.IGNORECASE) and not re.search(r"Current", prev, re.IGNORECASE):
                is_cumulative = True
        ctx = " ".join(section[max(0, i - 3): i + 4]).lower()
        states = re.search(r"state\(s\)\s*:?\s*(\d+)", ctx)
        lgas = re.search(r"lga\(s\)\s*:?\s*(\d+)", ctx)
        deaths = to_int(m.group(4))
        confirmed = to_int(m.group(2))
        if m.group(5) is not None:
            cfr = float(m.group(5))
        elif confirmed > 0:
            cfr = round(100.0 * deaths / confirmed, 1)
        else:
            cfr = None
        summaries.append({
            "explicit_cumulative": is_cumulative,
            "suspected": to_int(m.group(1)), "confirmed": confirmed,
            "probable": to_int(m.group(3)), "deaths": deaths,
            "cfr": cfr,
            "states": int(states.group(1)) if states else None,
            "lgas": int(lgas.group(1)) if lgas else None,
            "line_index": i,
        })
    out["n_summary_lines"] = len(summaries)

    current_rows = [s for s in summaries if not s["explicit_cumulative"]]
    cumulative_rows = [s for s in summaries if s["explicit_cumulative"]]
    keys = ("suspected", "confirmed", "probable", "deaths", "cfr", "states", "lgas")
    if current_rows:
        for key in keys:
            out[f"current_{key}"] = current_rows[0][key]
    if len(cumulative_rows) >= 1:
        for key in keys:
            out[f"cum_{key}"] = cumulative_rows[0][key]
    if len(cumulative_rows) >= 2:
        for key in keys:
            out[f"prev_cum_{key}"] = cumulative_rows[1][key]

    out["n_summary_lines"] = len(summaries)
    if pair_line is not None and current_rows:
        # Early 2020 format: cumulative pair line is interleaved 2019, 2020.
        s19, s20, c19, c20, d19, d20, cfr19, cfr20 = pair_line.groups()
        out.update({
            "cum_suspected": to_int(s20), "cum_confirmed": to_int(c20),
            "cum_deaths": to_int(d20), "cum_cfr": float(cfr20),
            "cum_probable": None, "cum_states": None, "cum_lgas": None,
            "prev_cum_suspected": to_int(s19), "prev_cum_confirmed": to_int(c19),
            "prev_cum_deaths": to_int(d19), "prev_cum_cfr": float(cfr19),
            "format": "pair_2020",
        })
    elif len(summaries) >= 3:
        out["format"] = "three_rows"
    elif len(summaries) == 2:
        out["format"] = "two_rows"
    elif len(summaries) == 1:
        out["format"] = "one_row"
    else:
        out["format"] = "unparsed"

    # Table lookup variant (some reports have a 'current week' row but the numeric
    # summary line breaks across lines) is handled by the text parser above; report
    # rows that only exist in the table payload are flagged for manual review.
    out["status"] = "ok" if len(summaries) >= 1 else "no_summary_line"
    return out


def main() -> None:
    raw = pd.read_csv(RAW, dtype={"manifest_week": str, "manifest_date": str})
    records = [parse_report(row) for _, row in raw.iterrows()]
    df = pd.DataFrame(records)
    df["epi_year"] = df["epi_year"].astype("Int64")
    df["epi_week"] = df["epi_week"].astype("Int64")

    # The pre-2021 reports use several different layouts and are not part of the
    # analysis window. Mark them so that they cannot be mistaken for clean rows.
    legacy = df["epi_year"] < 2021
    numeric_cols = [c for c in df.columns if c.startswith(("current_", "cum_", "prev_cum_"))]
    df.loc[legacy, numeric_cols] = pd.NA
    df.loc[legacy, "format"] = "legacy_layout"
    df.loc[legacy, "status"] = "excluded_legacy"

    # Fill week_start / week_end from the ISO week when the header range could not be read.
    def iso_start(year, week):
        try:
            return date.fromisocalendar(int(year), int(week), 1).isoformat()
        except ValueError:
            return None

    df["iso_week_start"] = [iso_start(y, w) for y, w in zip(df["epi_year"], df["epi_week"])]
    df["week_start"] = df["week_start"].fillna(df["iso_week_start"])
    df["week_end"] = df["week_end"].fillna((pd.to_datetime(df["week_start"]) + pd.Timedelta(days=6)).dt.date.astype(str))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"reports parsed: {len(df)}; with current-week numbers: {(df['status'] == 'ok').sum()}")
    print(df.groupby("epi_year")["status"].value_counts().unstack(fill_value=0))
    print(df[df["status"] == "ok"].groupby("epi_year")["format"].value_counts().unstack(fill_value=0))


if __name__ == "__main__":
    main()
