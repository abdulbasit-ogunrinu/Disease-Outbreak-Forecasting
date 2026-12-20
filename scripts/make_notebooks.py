"""Create the eight analysis notebooks (run once, kept as a build helper)."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
NB = ROOT / "notebooks"
NB.mkdir(exist_ok=True)


def make(name, title, cells):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    out = [nbf.v4.new_markdown_cell(f"# {title}")]
    for kind, text in cells:
        out.append(nbf.v4.new_markdown_cell(text) if kind == "md" else nbf.v4.new_code_cell(text))
    nb.cells = out
    nbf.write(nb, NB / name)


SETUP = """from pathlib import Path
import sys
import pandas as pd
from IPython.display import Image, display
ROOT = Path.cwd()
if not (ROOT / "data" / "processed").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src" / "analysis"))
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 160)
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
FORECASTS = ROOT / "outputs" / "forecasts"
"""

make("01_data_extraction_and_cleaning.ipynb", "01 · Data extraction and cleaning", [
    ("md", "This notebook checks the harvested NCDC situation reports and the cleaned national and state-week panels. "
           "The raw PDFs are in `data/raw/sitreps/`; extraction tables live in `data/interim/` and the analysis-ready files in `data/processed/`."),
    ("code", SETUP + """raw = pd.read_csv(ROOT / "data/interim/national_weekly_as_reported.csv")
print("Parsed report rows:", len(raw))
print(raw["status"].value_counts().to_string())
nat = pd.read_csv(ROOT / "data/processed/lassa_national_weekly.csv", parse_dates=["week_start"])
print("\\nNational weekly rows:", len(nat), "| weeks in window:", nat[["epi_year", "epi_week"]].drop_duplicates().shape[0])
print(nat.groupby("epi_year").agg(weeks=("epi_week", "count"),
      reports=("report_available", "sum"),
      confirmed=("confirmed_clean", "sum"),
      imputed=("confirmed_source", lambda s: (s == "imputed_from_cumulative").sum())).to_string())
"""),
    ("md", "### Cleaned national series and cleaning log"),
    ("code", """log = pd.read_csv(TABLES / "cleaning_log_national.csv")
print("Cleaning log rows:", len(log))
display(log.head(12))
print("\\nImputed weeks (confirmed):")
display(nat.loc[nat["confirmed_source"] == "imputed_from_cumulative",
                ["epi_year", "epi_week", "confirmed_reported", "confirmed_clean", "cum_confirmed_reported"]])
"""),
    ("md", "### State extraction quality"),
    ("code", """qa = pd.read_csv(TABLES / "qa_state_extraction.csv")
print("Extracted reports:", len(qa), "| ok:", int(qa["ok"].sum()), "| clean:", int(qa["clean"].sum()))
print(qa["clean"].value_counts().to_string())
print("\\nDuplicate printed state rows:", int(qa["n_duplicate_rows"].sum()))
display(qa.loc[~qa["clean"], ["epi_year", "epi_week", "file", "ok", "clean", "n_states", "unresolved_metrics", "table1_mismatches", "error"]].head(20))
"""),
    ("md", "Rows flagged `table1_mismatches` are differences between the printed Table 3 Total row and Table 1 on page 1 of the same report; "
           "they are publication inconsistencies, not extraction errors. The state panel keeps them visible through the QA table."),
])

make("02_eda_national.ipynb", "02 · National exploratory analysis", [
    ("md", "Annual totals, peaks, and the national epidemic curve from 2021 W1 to 2026 W48."),
    ("code", SETUP + """annual = pd.read_csv(TABLES / "national_annual_summary.csv")
peaks = pd.read_csv(TABLES / "national_peaks.csv")
display(annual)
display(peaks)
"""),
    ("md", "The 2026 annual total covers weeks 1–48 only. Five complete years (2021–2025) are available for seasonality and model selection."),
    ("code", """display(Image(filename=str(FIGURES / "fig_national_curve.png"), width=900))
display(Image(filename=str(FIGURES / "fig_annual_summary.png"), width=760))
"""),
    ("md", "### Weekly revisions and cumulative checks"),
    ("code", """nat = pd.read_csv(ROOT / "data/processed/lassa_national_weekly.csv", parse_dates=["week_start"])
cols = ["epi_year", "epi_week", "confirmed_reported", "confirmed_clean", "confirmed_source",
        "cum_confirmed_reported", "confirmed_cum_increment", "confirmed_reported_minus_increment", "confirmed_revision_flag"]
print(nat["confirmed_revision_flag"].value_counts().to_string())
display(nat.loc[nat["confirmed_revision_flag"] == "revision_or_gap", cols].head(15))
"""),
])

make("03_seasonality_and_stationarity.ipynb", "03 · Seasonality, ACF/PACF and stationarity", [
    ("md", "Average weekly seasonality uses 2021–2025 (2026 is incomplete). Stationarity tests cover the level, first difference, "
           "52-week seasonal difference and both differences together."),
    ("code", SETUP + """season = pd.read_csv(TABLES / "seasonality_by_week.csv")
print("Five highest seasonal weeks:")
display(season.nlargest(5, "mean_confirmed"))
tests = pd.read_csv(TABLES / "stationarity_tests.csv")
display(tests)
"""),
    ("code", """display(Image(filename=str(FIGURES / "fig_seasonality.png"), width=850))
display(Image(filename=str(FIGURES / "fig_acf_pacf.png"), width=900))
"""),
    ("md", "The ADF null is non-stationarity; the KPSS null is stationarity. Read the two together before differencing."),
])

make("04_state_burden_and_maps.ipynb", "04 · State burden, epidemic curves and geospatial view", [
    ("md", "State rankings combine absolute confirmed burden with population-adjusted incidence (2022 NPC/NBS projection). "
           "Map polygons come from geoBoundaries gbOpen NGA ADM1."),
    ("code", SETUP + """burden = pd.read_csv(TABLES / "state_burden_summary.csv")
cols = ["state", "confirmed_2021_2025", "confirmed_2026_ytd", "share_confirmed_2026_pct",
        "deaths_2026_ytd", "population_2022", "confirmed_rate_2026_per_100k", "confirmed_rate_2021_2025_per_100k"]
display(burden[cols].head(12))
print("Top five by confirmed rate per 100,000 in 2026:")
display(burden.sort_values("confirmed_rate_2026_per_100k", ascending=False)[cols].head(8))
"""),
    ("code", """display(Image(filename=str(FIGURES / "fig_state_ranking.png"), width=760))
display(Image(filename=str(FIGURES / "fig_map_confirmed_rate.png"), width=650))
display(Image(filename=str(FIGURES / "fig_top_states_curves.png"), width=900))
"""),
    ("md", "The state-week panel starts with 37 states and 296 epidemiological weeks. State extraction QA and any missing table weeks are documented in `outputs/tables/qa_state_extraction.csv` and `outputs/tables/cleaning_log_state.csv`."),
])

make("05_forecasting_models.ipynb", "05 · National 4- and 8-week forecasts", [
    ("md", "Selected model orders (AIC search on 2021–2024), final forecasts from 2026 W48 and the coverage intervals."),
    ("code", SETUP + """orders = pd.read_csv(TABLES / "forecast_order_selection.csv")
display(orders)
fc = pd.read_csv(FORECASTS / "national_forecasts_long.csv")
wide = pd.read_csv(FORECASTS / "national_forecasts_4_8w.csv")
display(wide[["model", "forecast_confirmed_h4", "lower_95_h4", "upper_95_h4",
              "forecast_confirmed_h8", "lower_95_h8", "upper_95_h8"]])
"""),
    ("code", """display(Image(filename=str(FIGURES / "fig_forecast_final.png"), width=900))
sel = fc[fc["model"].isin(["SARIMA", "Prophet", "Ensemble"]) & fc["horizon"].isin([4, 8])]
display(sel)
"""),
    ("md", "Forecasts cover the next eight epidemiological weeks from 2026 W48: 2026 W49–W53 and 2027 W1–W3 (2026 has 53 ISO weeks). The ensemble averages ARIMA, SARIMA and Prophet means and takes the outer envelope of their intervals."),
])

make("06_model_evaluation.ipynb", "06 · Walk-forward model evaluation", [
    ("md", "Models are refitted at 23 origins spaced four weeks apart (2025 W1 to 2026 W40). Accuracy is reported separately for 4-week and 8-week horizons."),
    ("code", SETUP + """metrics = pd.read_csv(TABLES / "model_evaluation_metrics.csv")
for h in (4, 8):
    print(f"Horizon {h} weeks")
    display(metrics[metrics["horizon_weeks"] == h].sort_values("WAPE_pct"))
wf = pd.read_csv(FORECASTS / "walk_forward_predictions.csv", parse_dates=["target_week_start"])
print("Walk-forward prediction rows:", len(wf), "| origins:", wf["origin_index"].nunique())
"""),
    ("code", """display(Image(filename=str(FIGURES / "fig_walk_forward.png"), width=900))
display(Image(filename=str(FIGURES / "fig_model_metrics.png"), width=900))
"""),
])

make("07_rt_estimation.ipynb", "07 · Effective reproduction number Rt", [
    ("md", "Rt uses the renewal equation with a gamma serial interval (mean 12 days, SD 5 days) and a 4-week trailing window, matching EpiEstim's Gamma posterior."),
    ("code", SETUP + """rt = pd.read_csv(TABLES / "rt_national_weekly.csv", parse_dates=["week_start"])
print(rt[["epi_year", "epi_week", "incidence", "rt_mean", "rt_lower", "rt_upper", "p_rt_gt_1"]].tail(8).to_string(index=False))
print("\\nWeeks with Rt lower 95% bound > 1:", int(rt["rt_above_1"].sum()), "of", int(rt["rt_mean"].notna().sum()))
print("Peak posterior mean Rt:")
print(rt.loc[rt["rt_mean"].idxmax(), ["epi_year", "epi_week", "rt_mean", "rt_lower", "rt_upper"]].to_string())
"""),
    ("code", """display(Image(filename=str(FIGURES / "fig_rt_national.png"), width=900))
"""),
    ("md", "The R translation is in `R/rt_epiestim.R` for environments with EpiEstim installed."),
])

make("08_state_forecasts_and_scenarios.ipynb", "08 · State forecasts and national scenarios", [
    ("md", "State forecasts use SARIMA(1,1,1)(0,0,1,52) for the eight highest-burden states. National scenarios use the renewal equation with three Rt assumptions."),
    ("code", SETUP + """state_sum = pd.read_csv(TABLES / "state_forecast_summary.csv")
display(state_sum[["rank", "state", "confirmed_total_2021_2026", "confirmed_2026_w1_w48",
                   "forecast_w49_w52_2026", "forecast_w53_2026_w1_w3_2027", "forecast_next_8w", "confirmed_rate_2026_per_100k"]])
scen = pd.read_csv(TABLES / "scenarios_summary.csv")
display(scen[["scenario", "rt_assumed", "total_4w", "total_8w", "peak_target", "peak_projected"]])
weekly = pd.read_csv(FORECASTS / "scenarios_weekly.csv")
display(weekly.pivot(index="horizon", columns="scenario", values="projected_confirmed").round(1))
"""),
    ("code", """display(Image(filename=str(FIGURES / "fig_state_forecasts.png"), width=900))
display(Image(filename=str(FIGURES / "fig_scenarios.png"), width=900))
"""),
    ("md", "Run the interactive dashboard with `streamlit run src/dashboard/app.py`."),
])

print("notebooks written:", len(list(NB.glob("*.ipynb"))))
