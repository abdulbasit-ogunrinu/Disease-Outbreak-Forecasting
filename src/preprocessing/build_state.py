"""Build the cleaned state-week Lassa fever panel from the OCR results.

Inputs
------
data/interim/state_ocr_results.jsonl   per-report Table 3 extraction + QA
data/processed/lassa_national_weekly.csv   national truth and week calendar
data/external/nigeria_state_population.csv

Outputs
-------
data/processed/lassa_state_weekly.csv     36 states + FCT x 308 weeks (2021 W1-2026 W48)
data/processed/data_dictionary_state.csv
outputs/tables/qa_state_extraction.csv    one row per extracted report
outputs/tables/cleaning_log_state.csv     imputed / deduplicated state-weeks

Rules
-----
* A state not printed in an available Table 3 has zero cases that week
  (the table lists affected states; blanks in a printed row are also zero).
* Duplicate printed state rows (e.g. "Plateau" and "Plateu" in 2021 W52) are
  kept in the raw QA but only the first canonical row enters the panel.
* Reports that fail OCR reconciliation (rows do not sum to the printed Total
  row, or a name stays unresolved) are kept in the QA table but are not used
  as anchors in the panel; their weeks are reconstructed from cumulative
  changes between the surrounding clean reports, like any other missing week.
* Weeks without a clean state table are imputed from the change in the
  state's cumulative total between the surrounding clean reports, split
  equally over the gap. The national series is the reference for totals.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)

CANONICAL_STATES = [
    "Abia", "Adamawa", "Akwa Ibom", "Anambra", "Bauchi", "Bayelsa", "Benue",
    "Borno", "Cross River", "Delta", "Ebonyi", "Edo", "Ekiti", "Enugu", "FCT",
    "Gombe", "Imo", "Jigawa", "Kaduna", "Kano", "Katsina", "Kebbi", "Kogi",
    "Kwara", "Lagos", "Nasarawa", "Niger", "Ogun", "Ondo", "Osun", "Oyo",
    "Plateau", "Rivers", "Sokoto", "Taraba", "Yobe", "Zamfara",
]

METRICS = ["suspected", "confirmed", "probable", "hcw", "deaths"]


def base_state(label: str) -> str:
    return re.sub(r"__dup\d+$", "", label)


def load_records(path: Path) -> list[dict]:
    """Read OCR JSONL, keeping one record per PDF (clean/latest wins)."""
    best: dict[str, dict] = {}
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            f = rec.get("file")
            if not f:
                continue
            prev = best.get(f)
            if prev is None:
                best[f] = rec
                continue
            rank_new = (bool(rec.get("ok")), bool(rec.get("qa", {}).get("clean")))
            rank_old = (bool(prev.get("ok")), bool(prev.get("qa", {}).get("clean")))
            if rank_new >= rank_old:
                best[f] = rec
    return list(best.values())


def report_rows(rec: dict) -> list[dict]:
    """Return one deduplicated row per canonical state for one report."""
    out: dict[str, dict] = {}
    for row in rec.get("rows", []):
        label = row.get("state", "")
        if not label or label.startswith("UNKNOWN"):
            continue
        state = base_state(label)
        if state not in CANONICAL_STATES:
            continue
        row = dict(row)
        row["state"] = state
        row["source_duplicate"] = "__dup" in label
        # Keep the canonical naming row over a duplicate printed row.
        if state not in out or (out[state]["source_duplicate"] and not row["source_duplicate"]):
            out[state] = row
    return list(out.values())


def main() -> None:
    national = pd.read_csv(PROCESSED / "lassa_national_weekly.csv",
                           parse_dates=["week_start", "week_end"])
    national = national.sort_values(["epi_year", "epi_week"]).reset_index(drop=True)
    nat_weekly = national.set_index(["epi_year", "epi_week"])
    records = load_records(INTERIM / "state_ocr_results.jsonl")

    # Index clean records by (year, week); failed reconciliations stay in QA only.
    by_week: dict[tuple[int, int], dict] = {}
    qa_rows = []
    for rec in records:
        y, w = rec.get("epi_year"), rec.get("epi_week")
        if rec.get("ok") and rec.get("qa", {}).get("clean") and y is not None and w is not None:
            by_week[(int(y), int(w))] = rec
        q = rec.get("qa", {})
        n_dup = sum(1 for r in rec.get("rows", []) if "__dup" in r.get("state", ""))
        qa_rows.append({
            "file": rec.get("file"), "epi_year": y, "epi_week": w,
            "ok": bool(rec.get("ok")), "clean": bool(q.get("clean")),
            "error": rec.get("error"), "page_index": rec.get("page_index"),
            "n_states": q.get("n_states", len(rec.get("rows", []))),
            "n_duplicate_rows": n_dup, "n_passes": q.get("n_passes"),
            "ocr_scale": rec.get("ocr_scale"), "seconds": q.get("seconds"),
            "unresolved_metrics": ";".join(u["metric"] for u in q.get("unresolved_metrics", [])),
            "table1_mismatches": ";".join(f"{k}:{v.get('table3_total')}vs{v.get('table1')}"
                                          for k, v in (q.get("table1_mismatches") or {}).items()),
            "name_issues": ";".join(f"{i.get('ocr')}->{i.get('assigned')}" for i in q.get("name_issues", [])),
            "source_duplicates": ";".join(f"{d.get('ocr')}->{d.get('state')}" for d in q.get("source_duplicates", [])),
            "cur_confirmed_sum": (q.get("sums") or {}).get("cur_confirmed"),
            "cur_suspected_sum": (q.get("sums") or {}).get("cur_suspected"),
            "cur_deaths_sum": (q.get("sums") or {}).get("cur_deaths"),
            "cum_confirmed_sum": (q.get("sums") or {}).get("cum_confirmed"),
            "cum_suspected_sum": (q.get("sums") or {}).get("cum_suspected"),
            "cum_deaths_sum": (q.get("sums") or {}).get("cum_deaths"),
        })
    qa = pd.DataFrame(qa_rows)
    if not qa.empty:
        qa = qa.sort_values(["epi_year", "epi_week", "clean"], ascending=[True, True, False])
        # Keep the latest record per file for the QA table.
        qa = qa.drop_duplicates("file", keep="first")
        qa.to_csv(TABLES / "qa_state_extraction.csv", index=False)

    # Long skeleton: every state x every week in the national calendar.
    weeks = national[["epi_year", "epi_week", "week_start", "week_end"]].copy()
    skeleton = weeks.merge(pd.DataFrame({"state": CANONICAL_STATES}), how="cross")
    skeleton = skeleton.sort_values(["state", "epi_year", "epi_week"]).reset_index(drop=True)

    reported = []
    for key, rec in sorted(by_week.items()):
        y, w = key
        q = rec.get("qa", {})
        rec_rows = report_rows(rec)
        seen = {r["state"] for r in rec_rows}
        for r in rec_rows:
            reported.append({
                "epi_year": y, "epi_week": w, "state": r["state"],
                "cur_suspected": float(r.get("cur_suspected", 0) or 0),
                "cur_confirmed": float(r.get("cur_confirmed", 0) or 0),
                "cur_probable": float(r.get("cur_probable", 0) or 0),
                "cur_hcw": float(r.get("cur_hcw", 0) or 0),
                "cur_deaths": float(r.get("cur_deaths", 0) or 0),
                "cum_suspected": float(r.get("cum_suspected", 0) or 0),
                "cum_confirmed": float(r.get("cum_confirmed", 0) or 0),
                "cum_probable": float(r.get("cum_probable", 0) or 0),
                "cum_hcw": float(r.get("cum_hcw", 0) or 0),
                "cum_deaths": float(r.get("cum_deaths", 0) or 0),
                "report_file": rec.get("file"), "report_clean": bool(q.get("clean")),
                "report_ok": True, "source": "reported",
                "source_duplicate_row": False,
            })
        # States not printed in an available table are zero that week.
        for state in CANONICAL_STATES:
            if state not in seen:
                reported.append({
                    "epi_year": y, "epi_week": w, "state": state,
                    "cur_suspected": 0.0, "cur_confirmed": 0.0, "cur_probable": 0.0,
                    "cur_hcw": 0.0, "cur_deaths": 0.0,
                    "cum_suspected": 0.0, "cum_confirmed": 0.0, "cum_probable": 0.0,
                    "cum_hcw": 0.0, "cum_deaths": 0.0,
                    "report_file": rec.get("file"), "report_clean": bool(q.get("clean")),
                    "report_ok": True, "source": "reported_absent_zero",
                    "source_duplicate_row": False,
                })

    rep = pd.DataFrame(reported)
    panel = skeleton.merge(rep, on=["epi_year", "epi_week", "state"], how="left")
    panel["report_ok"] = panel["report_ok"].eq(True)
    panel["report_clean"] = panel["report_clean"].eq(True)
    panel["source"] = panel["source"].fillna("missing")

    # Weeks with no usable report: impute each state's weekly count from the
    # cumulative change between the nearest usable reports, split evenly over
    # the gap, then subtract the weekly values already reported inside it.
    log_rows = []
    panel = panel.sort_values(["state", "epi_year", "epi_week"]).reset_index(drop=True)
    for (state, year), g in panel.groupby(["state", "epi_year"], sort=False):
        g = g.sort_values("epi_week")
        usable = g[g["report_ok"]]
        if usable.empty:
            continue
        cum_cols = {"confirmed": "cum_confirmed", "suspected": "cum_suspected",
                    "deaths": "cum_deaths", "probable": "cum_probable"}
        for idx in g.index[g["source"].eq("missing")]:
            if panel.at[idx, "source"] != "missing":
                continue  # already handled as part of an edge gap
            w = int(panel.at[idx, "epi_week"])
            before = usable[usable["epi_week"] < w]
            after = usable[usable["epi_week"] > w]
            if before.empty or after.empty:
                # Missing weeks at the start or end of a calendar year where a
                # two-sided cumulative change is not available. The state total
                # is spread over the national weekly shape (leading gap) or the
                # state's recent share of the national weekly count (trailing gap).
                missing_idx = [j for j in g.index[g["source"].eq("missing")]]
                if before.empty:
                    anchor = usable.iloc[0]
                    edge = [j for j in missing_idx if int(panel.at[j, "epi_week"]) < int(anchor["epi_week"])]
                    if edge:
                        weeks_e = [int(panel.at[j, "epi_week"]) for j in edge]
                        running = {m: 0.0 for m in cum_cols}
                        prior = {m: max(0.0, float(anchor[cm]) - float(anchor[f"cur_{m}"]))
                                 for m, cm in cum_cols.items()}
                        weight = {m: np.array([float(nat_weekly.loc[(year, w), f"{m}_clean"]) for w in weeks_e])
                                  for m in cum_cols}
                        for k, j in enumerate(edge):
                            for m, cm in cum_cols.items():
                                tot = float(weight[m].sum())
                                est = (prior[m] * weight[m][k] / tot if tot > 0
                                       else prior[m] / len(edge))
                                running[m] += est
                                panel.at[j, f"cur_{m}"] = est
                                panel.at[j, cm] = running[m]
                            panel.at[j, "source"] = "imputed_edge"
                            log_rows.append({"state": state, "epi_year": year,
                                             "epi_week": int(panel.at[j, "epi_week"]),
                                             "method": "leading_gap_national_shape",
                                             "gap_weeks": len(edge)})
                else:
                    anchor = usable.iloc[-1]
                    last_w = int(anchor["epi_week"])
                    edge = [j for j in missing_idx if int(panel.at[j, "epi_week"]) > last_w]
                    if edge:
                        window = usable.tail(4)
                        w0 = int(window["epi_week"].iloc[0])
                        share = {}
                        for m in cum_cols:
                            num = float(window[f"cur_{m}"].sum())
                            den = float(national[(national["epi_year"] == year)
                                                 & (national["epi_week"].between(w0, last_w))][f"{m}_clean"].sum())
                            share[m] = min(1.0, num / den) if den > 0 else 0.0
                        running = {m: float(anchor[cm]) for m, cm in cum_cols.items()}
                        for j in edge:
                            wj = int(panel.at[j, "epi_week"])
                            for m, cm in cum_cols.items():
                                est = share[m] * float(nat_weekly.loc[(year, wj), f"{m}_clean"])
                                running[m] += est
                                panel.at[j, f"cur_{m}"] = est
                                panel.at[j, cm] = running[m]
                            panel.at[j, "source"] = "imputed_edge"
                            log_rows.append({"state": state, "epi_year": year,
                                             "epi_week": int(panel.at[j, "epi_week"]),
                                             "method": "trailing_gap_share_national",
                                             "gap_weeks": int(wj - last_w)})
                continue
            b = before.iloc[-1]
            a = after.iloc[0]
            w_b, w_a = int(b["epi_week"]), int(a["epi_week"])
            gap = w_a - w_b
            # Weekly values already reported from the week after the earlier
            # anchor through the later anchor (including the later week).
            known_after = usable[(usable["epi_week"] > w_b) & (usable["epi_week"] <= w_a)]
            for m, cm in cum_cols.items():
                increment = max(0.0, float(a[cm]) - float(b[cm]))
                known = float(known_after[f"cur_{m}"].sum())
                est = max(0.0, (increment - known) / max(1, gap - 1))
                panel.at[idx, f"cur_{m}"] = est
                panel.at[idx, cm] = float(b[cm]) + (float(a[cm]) - float(b[cm])) / gap
                panel.at[idx, f"cum_{m}_imputed"] = True
            panel.at[idx, "source"] = "imputed_from_cumulative"
            log_rows.append({"state": state, "epi_year": year, "epi_week": w,
                             "method": "cumulative_change_split", "gap_weeks": int(gap),
                             "anchor_before_week": w_b, "anchor_after_week": w_a})
        # Fill cumulative YTD for imputed weeks where column missing.
        for cm in cum_cols.values():
            if cm not in panel.columns:
                panel[cm] = np.nan

    # Final column naming and flags.
    for m in ("suspected", "confirmed", "probable", "deaths"):
        panel[f"{m}_reported"] = np.where(panel["source"].eq("reported") | panel["source"].eq("reported_absent_zero"),
                                          panel[f"cur_{m}"], np.nan)
        panel[f"{m}_clean"] = panel[f"cur_{m}"].astype(float)
        panel[f"{m}_source"] = panel["source"]
    panel["epi_year"] = panel["epi_year"].astype(int)
    panel["epi_week"] = panel["epi_week"].astype(int)

    # Consistency: state sum vs printed national weekly count for usable reports.
    nat = national.set_index(["epi_year", "epi_week"])[
        ["confirmed_clean", "suspected_clean", "deaths_clean", "probable_clean"]]
    sums = (panel[panel["report_ok"]].groupby(["epi_year", "epi_week"])[
        ["cur_confirmed", "cur_suspected", "cur_deaths", "cur_probable"]].sum())
    comp = sums.join(nat, how="inner")
    comp["confirmed_diff"] = comp["cur_confirmed"] - comp["confirmed_clean"]
    comp["suspected_diff"] = comp["cur_suspected"] - comp["suspected_clean"]
    comp["deaths_diff"] = comp["cur_deaths"] - comp["deaths_clean"]
    comp["probable_diff"] = comp["cur_probable"] - comp["probable_clean"]
    comp.reset_index().to_csv(TABLES / "state_vs_national_weekly_check.csv", index=False)

    # Cleaning log: imputations plus report-level notes.
    log = pd.DataFrame(log_rows)
    if not log.empty:
        log["epi_year"] = log["epi_year"].astype(int)
    log.to_csv(TABLES / "cleaning_log_state.csv", index=False)

    out_cols = [
        "epi_year", "epi_week", "week_start", "week_end", "state",
        "confirmed_clean", "suspected_clean", "deaths_clean", "probable_clean",
        "confirmed_reported", "suspected_reported", "deaths_reported", "probable_reported",
        "confirmed_source", "suspected_source", "deaths_source", "probable_source",
        "cum_confirmed", "cum_suspected", "cum_deaths", "cum_probable",
        "cur_confirmed", "cur_suspected", "cur_deaths", "cur_probable", "cur_hcw",
        "report_file", "report_ok", "report_clean", "source",
    ]
    panel = panel[out_cols].sort_values(["epi_year", "epi_week", "state"]).reset_index(drop=True)
    panel.to_csv(PROCESSED / "lassa_state_weekly.csv", index=False)

    dictionary = pd.DataFrame([
        {"column": "epi_year", "description": "Calendar year of the epidemiological week"},
        {"column": "epi_week", "description": "NCDC epidemiological week (1-52; 2026 ends at week 48)"},
        {"column": "week_start / week_end", "description": "Monday-Sunday dates of the reporting week"},
        {"column": "state", "description": "One of Nigeria's 36 states plus the FCT"},
        {"column": "confirmed_clean / suspected_clean / deaths_clean / probable_clean",
         "description": "Analysis-ready weekly state counts (reported current-week values, or imputed for missing table weeks)"},
        {"column": "confirmed_reported / suspected_reported / deaths_reported / probable_reported",
         "description": "Current-week values as printed; blank when imputed"},
        {"column": "confirmed_source / suspected_source / deaths_source / probable_source",
         "description": "reported, reported_absent_zero, imputed_from_cumulative, imputed_edge, or missing"},
        {"column": "cum_confirmed / cum_suspected / cum_deaths / cum_probable",
         "description": "Year-to-date cumulative counts printed in the same Table 3 row"},
        {"column": "cur_confirmed / cur_suspected / cur_deaths / cur_probable / cur_hcw",
         "description": "Raw current-week columns as extracted from Table 3"},
        {"column": "report_file", "description": "Source NCDC PDF from which the state-week was extracted"},
        {"column": "report_ok", "description": "True when a clean Table 3 extraction exists for the week"},
        {"column": "report_clean", "description": "True when state rows reconciled to the printed Total row and all state names resolved"},
        {"column": "source", "description": "Origin of the row: reported, reported_absent_zero, imputed_from_cumulative, imputed_edge, or missing"},
    ])
    dictionary.to_csv(PROCESSED / "data_dictionary_state.csv", index=False)

    n_ok = panel.groupby(["epi_year", "epi_week"])["report_ok"].first().sum()
    n_clean = panel.groupby(["epi_year", "epi_week"])["report_clean"].first().sum()
    print(f"weeks in panel: {panel[['epi_year', 'epi_week']].drop_duplicates().shape[0]} | "
          f"with state table: {int(n_ok)} | clean tables: {int(n_clean)}")
    print("state-source rows:\n", panel["source"].value_counts().to_string())
    print("imputed state-weeks:", len(log))
    if not comp.empty:
        print("reports compared with national weekly counts:", len(comp),
              "| confirmed exact:", int((comp["confirmed_diff"] == 0).sum()),
              "| suspected exact:", int((comp["suspected_diff"] == 0).sum()))
    print(panel.head(4).to_string(index=False))


if __name__ == "__main__":
    main()
