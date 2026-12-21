# Lassa fever in Nigeria, 2021–2026

Weekly burden, state comparison and 4–8 week forecasts from the Nigeria Centre for Disease Control and Prevention (NCDC) Lassa fever situation reports.

This repository contains the downloaded report manifest, extraction and cleaning code, cleaned national and state-week datasets, exploratory and geospatial analysis, ARIMA/SARIMA/Prophet forecasts with walk-forward evaluation, renewal-equation Rt estimates, three transmission scenarios, eight Jupyter notebooks, a Streamlit dashboard and this report.

**Live dashboard:** <https://largest-colour-lucas-bundle.trycloudflare.com>  
**GitHub repository:** <https://github.com/abdulbasit-ogunrinu/Disease-Outbreak-Forecasting>

## At a glance

- **Window:** 2021 epidemiological week (W) 1 to 2026 W48 (308 weeks).
- **Reports used:** 296 weekly NCDC Lassa fever situation reports with a readable national summary line; 188 older reports (2007 and 2017–2020) were outside the analysis window and 9 listed PDFs could not be retrieved.
- **National burden:** confirmed cases rose from 511 in 2021 to 1,271 in 2023 and 1,308 in 2024, fell to 1,131 in 2025, and reached 1,224 in 2026 W1–W48 (1,266 as printed in the latest cumulative total). That is 202 more confirmed cases than the same weeks of 2025 (1,022).
- **Latest report (2026 W48):** 20 confirmed cases, 158 suspected cases and 1 death in the week; official cumulative totals of 1,266 confirmed cases, 283 deaths (case fatality ratio 22.4%), 9,570 suspected cases and 26 affected states with 123 local government areas.
- **Timing:** weekly confirmed cases peak in the dry season, mostly between weeks 2 and 9. The five highest mean weeks over 2021–2025 were W3 (75.2 confirmed cases), W8 (66.6), W5 (62.8), W2 (61.8) and W6 (59.8).
- **Models:** ARIMA(2,0,1), SARIMA(2,0,1)(1,0,0,52), Prophet, naive and seasonal-naive benchmarks, and a mean ensemble of the three fitted models.
- **Walk-forward accuracy:** the ensemble had the lowest error at both horizons (4 weeks: WAPE 37.7%, MAE 7.83, RMSE 10.59; 8 weeks: WAPE 40.5%, MAE 7.53, RMSE 10.21) across 23 rolling origins from 2025 W1 to 2026 W40.
- **Final 4- and 8-week forecasts:** ensemble mean 25.0 confirmed cases in 2026 W52 (4 weeks ahead, 95% interval 0–59.0) and 37.5 in 2027 W3 (8 weeks ahead, 95% interval 0–92.3). Prophet projects the largest rise because of the January–February seasonal peak (32.2 at 4 weeks and 68.1 at 8 weeks).
- **Transmission:** latest Rt estimate is 1.24 (95% credible interval 0.98–1.52) for 2026 W48. Rt has been above 1 with a lower credible bound above 1 in 53 of 307 weeks; the highest estimate was 4.97 in 2021 W2.
- **State burden:** Ondo (466 confirmed cases, 37.8% of the 2026 total), Bauchi (301, 24.4%), Taraba (134, 10.9%) and Edo (129, 10.5%) account for 83.6% of 2026 confirmed cases. Per 100,000 residents Ondo leads with 8.77, then Taraba (3.71) and Bauchi (3.62).
- **Scenarios (8 weeks):** baseline (Rt 1.238) 315.8 projected confirmed cases, increasing transmission (Rt 1.5) 633.1, declining transmission (Rt 0.9) 119.9.

## 1. Aim and objectives

**Aim.** Describe the 2021–2026 Lassa fever trajectory in Nigeria from NCDC weekly situation reports, compare the burden across states after adjusting for population size, and produce 4- and 8-week forecasts with explicit uncertainty and transmission assumptions.

**Objectives**

1. Build a reproducible pipeline that downloads NCDC Lassa fever situation reports and extracts the national summary (Table 1) and the state table (Table 3).
2. Clean the national and state series, distinguish genuinely reported zeros from unreported weeks, and reconcile weekly counts with printed cumulative totals and printed table totals.
3. Describe annual totals, peaks, seasonality, 4-week moving averages, epidemic curves and the timing of the dry-season peak.
4. Map state burden and population-adjusted incidence per 100,000 residents using the 2022 NPC/NBS population projection.
5. Test stationarity and autocorrelation, then compare ARIMA, SARIMA, Prophet, naive and seasonal-naive forecasts with a mean ensemble.
6. Evaluate all models with rolling-origin walk-forward forecasting at 4-week and 8-week horizons using MAE, RMSE, WAPE and MASE.
7. Estimate the time-varying reproduction number Rt with the renewal-equation estimator of Cori et al. (2013) and translate three Rt assumptions into 8-week scenarios.
8. Deliver analysis notebooks and an interactive dashboard that filter by disease, state, period and model.

## 2. Data and provenance

### 2.1 Lassa fever situation reports

- **Source:** NCDC Lassa fever situation report listing, category 5: <https://ncdc.gov.ng/diseases/sitreps/?cat=5&name=An%20update%20of%20Lassa%20fever%20outbreak%20in%20Nigeria>
- **Listing snapshot:** `data/raw/listing/lassa_listing.html` (saved by the scraper); the manifest `data/raw/sitreps_manifest.csv` has 494 rows (PDF URL, download file name, date label, week label, local path).
- **Downloaded PDFs:** 485 reports were retrieved as valid PDFs; 9 listed files were unavailable (404 or not a valid PDF) and are excluded. The scraper and repair scripts are `src/data_collection/scrape_ncdc_sitreps.py` and `src/data_collection/repair_sitreps.py`.
- **Raw PDF folder:** `data/raw/sitreps/`. The PDFs are not committed to git because of size; rerun the scraper to download them, or use the processed datasets committed in `data/processed/`.
- **Analysis window:** 2021 W1 to 2026 W48. Reports from 2007 and 2017–2020 (188 files) were parsed only to verify the harvest and are marked `excluded_legacy`; the single 2022 report without a parseable national summary line is marked `no_summary_line`. The remaining 296 reports are marked `ok`.

### 2.2 External data

| Data | File | Source and licence | Use |
|---|---|---|---|
| State boundaries | `data/external/nga_adm1_geoboundaries.geojson` | geoBoundaries gbOpen NGA ADM1 (GRID3 source, CC BY 4.0); 37 features (36 states and the Federal Capital Territory) | Maps |
| State population | `data/external/nigeria_state_population.csv` | 2006 census and 2022-03-21 projections from the National Population Commission / National Bureau of Statistics, compiled by CityPopulation (citypopulation.de/en/nigeria/admin) | Rates per 100,000 |

The 2022 state population projections sum to 216,798,900 (2006 census total: 140,431,790). The FCT is stored as `FCT` in the case data and mapped to `Abuja Federal Capital Territory` in the boundary file. `src/data_collection/fetch_external.py` rebuilds both files.

### 2.3 Data dictionary

Processed columns are documented in `data/processed/data_dictionary_national.csv` and `data/processed/data_dictionary_state.csv`.

Key national fields:

- `confirmed_reported`, `suspected_reported`, `deaths_reported`, `probable_reported`: current-week values printed in the report; blank for unreported weeks.
- `confirmed_clean`, `suspected_clean`, `deaths_clean`, `probable_clean`: analysis series, equal to the reported value or an imputed value for unreported weeks.
- `confirmed_source`, `suspected_source`, `deaths_source`, `probable_source`: `reported`, `imputed_from_cumulative` or `missing`.
- `confirmed_is_reported_zero`: true when a report exists and printed zero confirmed cases, which is different from an unreported week.
- `cum_*_reported`: year-to-date cumulative values printed in the same report.
- `confirmed_revision_flag`: `consistent`, `revision_or_gap` or `not_computable`, comparing the printed weekly count with the change in the cumulative total.

## 3. Extraction and cleaning

### 3.1 National series (Table 1)

`src/data_collection/extract_national_table1.py` extracts page-1 text and tables from every PDF and writes `data/interim/national_table1_raw.csv`. `src/preprocessing/parse_national.py` parses the national summary line and cumulative block into `data/interim/national_weekly_as_reported.csv` (one row per parsed report, status included). `src/preprocessing/build_national.py` assembles the 296-week calendar and writes `data/processed/lassa_national_weekly.csv` plus `outputs/tables/cleaning_log_national.csv`.

Rules applied:

- A missing weekly report is **not** treated as zero. The 12 weeks without a published or parsable report in the window are 2021 W21, W23, W24, W30 and W32; 2022 W19–W23; 2023 W38; and 2024 W16.
- For those 12 weeks, suspected, confirmed, deaths and probable counts were imputed from the change in the year-to-date cumulative totals between the surrounding reported weeks, split equally across the gap. Each imputed value is flagged `imputed_from_cumulative`, and each adjustment is logged in `outputs/tables/cleaning_log_national.csv`.
- Where a report was published with a blank current-week cell, the printed value is kept as zero only when the report and row exist (`confirmed_is_reported_zero`).
- 2026 is incomplete by design: only W1–W48 were published at extraction time; no weeks after W48 are imputed.

### 3.2 State series (Table 3)

Table 3 is embedded as an image in the NCDC PDFs, so text extractors such as Camelot or Tabula cannot read it. `src/data_collection/extract_state_tables.py` performs a cell-level OCR extraction with RapidOCR:

1. locate the page containing Table 3 and detect the 14 vertical grid lines that define rank, state name, 10 numeric columns and the trend-icon column;
2. read the state-name column and map names to the 36 states and FCT, re-reading ambiguous cells and keeping duplicate printed rows with a `__dup` suffix for audit;
3. crop every numeric cell, remove cell-border ink, normalise contrast, and read the cell at native size or 2× upscaling depending on the ink width-to-height ratio;
4. sum state rows and compare them with the printed Total row; render again at other scales when the first pass does not reconcile and choose the per-column candidate values that sum to the printed Total.

QA and cleaning rules (`src/preprocessing/build_state.py`):

- A clean state table is one whose state rows reconcile to the printed Total row for every metric and whose state names all resolve.
- A state that is not printed in a clean table is recorded as zero for that week (`reported_absent_zero`), because Table 3 lists affected states.
- Reports that fail reconciliation or have unresolved names remain in `outputs/tables/qa_state_extraction.csv` but are not used as data anchors.
- PDFs whose Table 3 page is blank, overlaid by charts or without a detectable grid (2022 W2, 2022 W14 and 2026 W1) are marked `table_unavailable`; their weeks are reconstructed from cumulative changes between the surrounding clean state tables, in the same way as other missing weeks.
- State weeks without a clean table are imputed from the change in that state's cumulative total between the surrounding clean reports, split over the gap; these are flagged `imputed_from_cumulative` and logged in `outputs/tables/cleaning_log_state.csv` with `outputs/tables/state_vs_national_weekly_check.csv` comparing state sums with the national weekly series.

### 3.3 State extraction quality

Of the 296 reports in the window, **227 produced a clean Table 3** (every state row reconciled to the printed Total row and every name resolved), 66 were extracted but failed reconciliation or had an unresolved name, and 3 had no usable table (`table_unavailable`: 2022 W2, 2022 W14 and 2026 W1, where the Table 3 page is blank, covered by charts or missing its grid). Clean tables by year: 2021 44/47, 2022 41/47, 2023 41/51, 2024 24/51, 2025 35/52 and 2026 42/48.

The state-week panel has 11,396 rows (36 states + FCT, 308 weeks):

| Source of the state-week value | Rows | Share |
|---|---:|---:|
| Clean printed Table 3 row | 7,751 | 68.0% |
| State absent from a clean table (zero) | 648 | 5.7% |
| Imputed from cumulative change between clean reports | 2,738 | 24.0% |
| Edge week at the start/end of a year, spread over the national weekly shape | 259 | 2.3% |
| **Imputed in total** | **2,997** | **26.3%** |

The 227 clean tables were compared with the national weekly series: the state sum equals the national count exactly in 223 weeks for confirmed cases, 220 for suspected cases, 227 for deaths and 219 for probable cases. The remaining differences (at most 7 confirmed, 20 suspected and 4 probable cases) come from reports whose Table 3 Total row differs from Table 1 on page 1, not from a lost state row.

Annual state sums track the national totals closely:

| Year | State sum confirmed | National confirmed | State sum suspected | National suspected |
|---|---:|---:|---:|---:|
| 2021 | 511 | 511 | 4,645 | 4,640 |
| 2022 | 1,044 | 1,042 | 7,989 | 7,984 |
| 2023 | 1,269 | 1,271 | 9,141 | 9,123 |
| 2024 | 1,307 | 1,308 | 10,096 | 10,111 |
| 2025 | 1,135 | 1,131 | 9,199 | 9,148 |
| 2026 W1–W48 | 1,232 | 1,224 | 9,214 | 9,137 |

A further 91 clean reports have at least one Table 1 vs Table 3 mismatch (most often cumulative suspected cases); they are publication inconsistencies recorded in `outputs/tables/qa_state_extraction.csv` and are not treated as OCR failures.

### 3.4 Weekly, cumulative and cross-table consistency

For each year, the sum of reported weekly confirmed cases is close to, but not identical with, the final printed cumulative total (Table 1). The gaps reflect retrospective revisions and reporting differences in the published reports; they are kept, not smoothed away.

| Year | Weekly sum confirmed | Printed cumulative confirmed (last report) | Difference | Weekly deaths sum | Printed cumulative deaths (last report) | Weekly CFR % | Cumulative CFR % | Peak week | Peak confirmed |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2021 | 511 | 510 | +1 | 79 | 102 | 15.5 | 20.0 | W8 | 34 |
| 2022 | 1,042 | 1,067 | −25 | 144 | 189 | 13.8 | 17.7 | W7 | 91 |
| 2023 | 1,271 | 1,270 | +1 | 209 | 227 | 16.4 | 17.9 | W3 | 137 |
| 2024 | 1,308 | 1,309 | −1 | 209 | 214 | 16.0 | 16.3 | W9 | 109 |
| 2025 | 1,131 | 1,148 | −17 | 211 | 215 | 18.7 | 18.7 | W2 | 89 |
| 2026 (W1–W48) | 1,224 | 1,266 | −42 | 212 | 283 | 17.3 | 22.4 | W7 | 83 |

The weekly death sum is consistently below the printed cumulative deaths because deaths are revised upward after the week they are first reported (2026: 212 vs 283). The cumulative CFR (cumulative deaths divided by cumulative confirmed cases at the last report of the period) is the appropriate annual fatality summary; the weekly-sum CFR is shown only to make the reporting gap visible. The final section of the 2026 report prints 283 deaths among 1,266 confirmed cases (22.4%).

### 3.5 Case definitions

The analysis uses the case definitions printed in the NCDC reports: suspected, probable and laboratory-confirmed cases. Confirmed cases are the primary series because they depend less on suspected-case definitions. The reports do not provide a consistent machine-readable case-definition history, so no formal adjustment for changes in case definitions or surveillance practice is applied; year-on-year comparisons should be read as reported programme burden. A small number of reports have internal inconsistencies between Table 1 and the Total row of Table 3; these are recorded per report in `outputs/tables/qa_state_extraction.csv` (`table1_mismatches`), not treated as OCR failures.

## 4. Exploratory analysis of the national series

Outputs: `src/analysis/eda.py`, `outputs/tables/national_annual_summary.csv`, `national_peaks.csv`, `seasonality_by_week.csv`, and `outputs/figures/fig_national_curve.png`, `fig_annual_summary.png`, `fig_seasonality.png`.

- **2021:** 511 confirmed cases, 79 deaths recorded in weekly reports, peak W8 (34 cases, week starting 22 February 2021).
- **2022:** 1,042 confirmed cases, peak W7 (91 cases, 14 February 2022).
- **2023:** 1,271 confirmed cases, the highest annual total in the window, peak W3 (137 cases, 16 January 2023).
- **2024:** 1,308 confirmed cases (weekly sum), peak W9 (109 cases, 26 February 2024).
- **2025:** 1,131 confirmed cases, peak W2 (89 cases, 6 January 2025).
- **2026 W1–W48:** 1,224 confirmed cases and 1,266 as printed cumulative; peak W7 (83 cases, 9 February 2026). This is 202 more cases (+19.8%) than the same weeks of 2025 (1,022).
- **Suspected cases:** annual totals rose from 4,640 in 2021 to a high of 10,111 in 2024, then 9,148 in 2025 and 9,137 in 2026 W1–W48.
- **Seasonality:** the five highest mean confirmed counts over 2021–2025 are W3 (75.2), W8 (66.6), W5 (62.8), W2 (61.8) and W6 (59.8). The seasonal surge sits in January–March (weeks 2–9); transmission falls through the rainy season and rises again from December.
- **Short-term trend:** the 4-week moving average of confirmed cases smooths weekly reporting noise and makes the dry-season rise and decline visible (see `fig_national_curve.png`).

![National weekly confirmed and suspected cases, deaths and 4-week moving average](outputs/figures/fig_national_curve.png)

![Annual confirmed and suspected cases with cumulative CFR](outputs/figures/fig_annual_summary.png)

![Mean confirmed cases by epidemiological week, 2021–2025](outputs/figures/fig_seasonality.png)

## 5. Stationarity, ACF and PACF

`src/analysis/stationarity.py` tests the confirmed and suspected weekly series at level, first difference, 52-week seasonal difference and both differences together. ADF tests the null of a unit root (reject at 5% for stationarity); KPSS tests the null of stationarity (reject at 5% when the p-value is below 0.05). The `n` column is the number of observations used in the ADF regression after lag adjustment; the full input length is in `n_series` (`outputs/tables/stationarity_tests.csv`).

| Series | Transform | n | ADF stat | ADF p | ADF stationary at 5% | KPSS stat | KPSS p | KPSS stationary at 5% |
|---|---|---:|---:|---:|---|---:|---:|---|
| Confirmed | Level | 298 | −5.37 | 0.000 | Yes | 0.073 | 0.100 | Yes |
| Confirmed | First difference | 297 | −6.42 | 0.000 | Yes | 0.015 | 0.100 | Yes |
| Confirmed | Seasonal difference (52) | 253 | −8.85 | 0.000 | Yes | 0.374 | 0.088 | Yes |
| Confirmed | First + seasonal difference | 244 | −8.22 | 0.000 | Yes | 0.075 | 0.100 | Yes |
| Suspected | Level | 306 | −3.92 | 0.002 | Yes | 0.201 | 0.100 | Yes |
| Suspected | First difference | 306 | −20.47 | 0.000 | Yes | 0.017 | 0.100 | Yes |
| Suspected | Seasonal difference (52) | 252 | −6.52 | 0.000 | Yes | 0.581 | 0.024 | No |
| Suspected | First + seasonal difference | 244 | −7.80 | 0.000 | Yes | 0.027 | 0.100 | Yes |

The confirmed level rejects a unit root and does not reject KPSS stationarity, although strong weekly autocorrelation and seasonality remain. The ACF/PACF plot (`outputs/figures/fig_acf_pacf.png`) shows a slowly decaying autocorrelation pattern with a seasonal bump around lag 52, which motivates including seasonal terms and comparing models with and without differencing. Model order selection by AIC on 2021–2024 chose ARIMA(2,0,1) and SARIMA(2,0,1)(1,0,0,52).

![ACF and PACF of confirmed cases](outputs/figures/fig_acf_pacf.png)

## 6. Forecasting models and walk-forward evaluation

`src/analysis/forecasting.py` fits six models:

| Model | Specification |
|---|---|
| Naive | Last observed weekly confirmed count, held flat |
| Seasonal naive | Value from 52 weeks earlier |
| ARIMA | Order chosen by AIC over 2021–2024: ARIMA(2,0,1) with a constant |
| SARIMA | ARIMA order plus seasonal (1,0,0) at lag 52 |
| Prophet | Additive trend and yearly seasonality, 95% interval; `seasonality_prior_scale=10` |
| Ensemble | Mean of ARIMA, SARIMA and Prophet point forecasts; outer envelope of their 95% intervals |

### 6.1 Walk-forward design

- Origins every 4 weeks from 2025 W1 to 2026 W40 that have at least 8 later weeks in the data: **23 origins**.
- At each origin every model is refitted on data up to that week and evaluated separately at h = 4 and h = 8 weeks ahead (targets are the next week for h=1 and the eighth later week for h=8).
- Metrics: MAE, RMSE, WAPE (sum of absolute errors divided by sum of actuals) and MASE (scaled by the in-sample seasonal-naive MAE for each origin). `mean_error` is forecast minus actual, so positive values mean over-forecasting.

| Horizon | Model | Origins | MAE | RMSE | WAPE % | MASE | Mean error |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 weeks | Naive | 23 | 11.30 | 15.80 | 54.4 | 0.94 | 1.91 |
| 4 weeks | Seasonal naive | 23 | 11.43 | 20.91 | 55.0 | 0.96 | 2.39 |
| 4 weeks | ARIMA | 23 | 9.99 | 13.27 | 48.1 | 0.83 | −0.23 |
| 4 weeks | SARIMA | 23 | 9.25 | 11.86 | 44.5 | 0.77 | 2.30 |
| 4 weeks | Prophet | 23 | 8.29 | 12.91 | 39.9 | 0.69 | 2.97 |
| 4 weeks | **Ensemble** | 23 | **7.83** | **10.59** | **37.7** | **0.65** | 1.68 |
| 8 weeks | Naive | 23 | 14.70 | 21.57 | 79.0 | 1.22 | 4.09 |
| 8 weeks | Seasonal naive | 23 | 11.70 | 20.97 | 62.9 | 0.98 | 1.96 |
| 8 weeks | ARIMA | 23 | 10.54 | 14.20 | 56.6 | 0.88 | 0.51 |
| 8 weeks | SARIMA | 23 | 9.26 | 12.21 | 49.8 | 0.77 | 3.60 |
| 8 weeks | Prophet | 23 | 8.57 | 12.89 | 46.1 | 0.72 | 2.65 |
| 8 weeks | **Ensemble** | 23 | **7.53** | **10.21** | **40.5** | **0.63** | 2.26 |

The ensemble has the lowest MAE, RMSE, WAPE and MASE at both horizons. All fitted models beat the two benchmarks; Prophet is the strongest single fitted model, and the ARIMA/SARIMA/Prophet errors are positively correlated enough that averaging helps. The positive mean errors show that the models leaned toward over-forecasting during the evaluation period, which included the declining 2025 wave. `outputs/forecasts/walk_forward_predictions.csv` contains every origin, model, horizon, forecast, interval and actual value.

![Walk-forward 4-week-ahead forecasts versus reported cases](outputs/figures/fig_walk_forward.png)

![WAPE by model and horizon](outputs/figures/fig_model_metrics.png)

## 7. Final national 4- and 8-week forecasts

All models were refitted on the full series through 2026 W48. The next eight epidemiological weeks are 2026 W49–W53 and 2027 W1–W3 (2026 has 53 ISO weeks); 4 weeks ahead is 2026 W52 and 8 weeks ahead is 2027 W3.

| Model | 2026 W49 (h=1) | 2026 W52 (h=4) | 95% interval (h=4) | 2027 W3 (h=8) | 95% interval (h=8) |
|---|---:|---:|---|---:|---|
| Naive | 20.0 | 20.0 | 20.0–20.0 | 20.0 | 20.0–20.0 |
| Seasonal naive | 33.0 | 27.0 | 27.0–27.0 | 28.0 | 28.0–28.0 |
| ARIMA | 20.1 | 20.4 | 0.0–57.0 | 20.6 | 0.0–63.0 |
| SARIMA | 22.5 | 22.6 | 0.0–59.0 | 23.7 | 0.0–64.1 |
| Prophet | 22.8 | 32.2 | 9.2–56.4 | 68.1 | 42.8–92.3 |
| **Ensemble** | **21.8** | **25.0** | **0.0–59.0** | **37.5** | **0.0–92.3** |

The benchmark and fitted forecasts agree that weekly confirmed cases should stay near the recent 20-per-week range in the short term. They diverge at 8 weeks: the ensemble points to about 37 confirmed cases per week in 2027 W3 with a wide interval, while Prophet alone projects 68 because its learned yearly seasonal profile rises steeply into January–February. The ARIMA/SARIMA lower bounds are clipped at zero; their intervals are wide because weekly count variance is large relative to the mean. The ensemble interval is deliberately the outer envelope, not a probabilistic combination, so it should be read as a range covering the three fitted models.

![Final national 4- and 8-week forecasts](outputs/figures/fig_forecast_final.png)

## 8. Effective reproduction number Rt

`src/analysis/rt_estimation.py` implements the renewal-equation estimator of Cori et al. (2013):

- Serial interval: gamma distribution with mean 12 days (1.71 weeks) and standard deviation 5 days (0.71 weeks), discretised on weekly lags 1–10.
- Prior: Gamma(shape 1, rate 1), prior mean Rt = 1.
- Window: trailing 4-week window ending at each week, weekly incidence from `confirmed_clean`.
- Output: posterior mean, median, 95% credible interval and P(Rt > 1) in `outputs/tables/rt_national_weekly.csv`. `R/rt_epiestim.R` is an equivalent EpiEstim script for environments with R and EpiEstim installed; it was not run here because R/EpiEstim is not installed in this environment.

Results:

- Rt is estimable for 307 of 308 weeks (2021 W1 has no previous incidence and is blank).
- 53 weeks (17.3%) have a lower 95% credible bound above 1, i.e. statistically clear growth; 48.1% of weeks have a posterior mean above 1.
- The highest posterior mean is **4.97** (95% CrI 3.18–7.15) in 2021 W2, during the early phase of the 2021 wave.
- The latest estimate, for 2026 W48, is **1.24** (95% CrI 0.98–1.52), P(Rt > 1) = 0.965. Recent weekly values are 1.50 in W46, 1.39 in W47 and 1.24 in W48, so the estimated mean is easing toward 1 but remains above replacement; the lower bound still crosses 1 in W48.

Rt here is a model-based summary of transmission from confirmed weekly counts. It does not adjust for reporting delays, changes in testing, imported cases or the delays between symptom onset and report publication, so it should be read alongside the incidence curve and not as a real-time policy trigger.

![Rt estimates with 95% credible intervals](outputs/figures/fig_rt_national.png)

## 9. State burden and population-adjusted incidence

### 9.1 Confirmed burden and incidence

The state panel covers the 36 states and the FCT for all 308 weeks. 25 states recorded at least one confirmed case in 2026. The table lists the twelve largest 2026 burdens; full rows for every state are in `outputs/tables/state_burden_summary.csv`.

| State | Confirmed 2021–2025 | Confirmed 2026 W1–W48 | Share 2026 % | Deaths 2026 | Population 2022 | Rate 2026 /100k | Rate 2021–2025 /100k |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ondo | 1,798 | 466 | 37.8 | 79 | 5,316,600 | 8.77 | 33.8 |
| Bauchi | 873 | 301 | 24.4 | 43 | 8,308,800 | 3.62 | 10.5 |
| Taraba | 391 | 134 | 10.9 | 40 | 3,609,800 | 3.71 | 10.8 |
| Edo | 1,326 | 129 | 10.5 | 27 | 4,777,000 | 2.70 | 27.8 |
| Benue | 165 | 65 | 5.3 | 16 | 6,141,300 | 1.06 | 2.7 |
| Plateau | 68 | 33 | 2.7 | 8 | 4,717,300 | 0.70 | 1.4 |
| Ebonyi | 198 | 26 | 2.1 | 14 | 3,242,500 | 0.80 | 6.1 |
| Nasarawa | 44 | 18 | 1.5 | 2 | 2,886,000 | 0.62 | 1.5 |
| Kogi | 118 | 15 | 1.2 | 7 | 4,466,800 | 0.34 | 2.6 |
| Kaduna | 32 | 8 | 0.6 | 0 | 9,032,200 | 0.09 | 0.4 |
| Gombe | 50 | 7 | 0.6 | 3 | 3,960,100 | 0.18 | 1.3 |
| Kano | 7 | 6 | 0.5 | 0 | 15,462,200 | 0.04 | 0.0 |
| **Total (36 states + FCT)** | **5,262** | **1,232** | **100.0** | **245** | **216,798,900** | **0.57** | **2.4** |

### 9.2 What the state data show

- **Concentration.** Four states carry 83.6% of the 2026 confirmed cases and eight carry 95.2%. Ondo alone has 37.8% in 2026, up from 34.2% of the 2021–2025 total.
- **Changing burden.** Bauchi's share rose from 16.6% of the 2021–2025 total to 24.4% in 2026, while Edo's fell from 25.2% to 10.5% (Table 3: 204 confirmed in 2025, 129 in 2026 W1–W48).
- **Per-capita ranking.** In 2026 Ondo (8.77 per 100,000) is far ahead, followed by Taraba (3.71), Bauchi (3.62) and Edo (2.70). The national rate is 0.57 per 100,000. Over 2021–2025 the per-capita order was Ondo (33.8), Edo (27.8), Taraba (10.8) and Bauchi (10.5).
- **Interpretation.** Rates assume the whole state population is the denominator and use a single 2022 projection for all years. Confirmed counts also depend on where samples are tested, so a high rate can reflect both real burden and better access to the reference laboratories.

![State ranking, 2026](outputs/figures/fig_state_ranking.png)

![Weekly confirmed cases in the six highest-burden states, 2025–2026](outputs/figures/fig_top_states_curves.png)

![Confirmed incidence per 100,000 by state, 2026](outputs/figures/fig_map_confirmed_rate.png)

## 10. State-level forecasts

`src/analysis/state_forecasts.py` models the eight states with the largest confirmed burden over 2021–2026 individually. Each state's full 296-week weekly confirmed series is fitted with SARIMA(1,1,1)(0,0,1,52) and forecast eight weeks from 2026 W48 (2026 W49–W53 and 2027 W1–W3). A seasonal-naive fallback with a widening interval is recorded in the `model` column if a state fit fails; all eight fits succeeded. The state models are not backtested, so these forecasts are indicative and should be read with their intervals.

| Rank | State | Confirmed 2021–2026 | Confirmed 2026 W1–W48 | Forecast W49–W52 2026 | Forecast W53 2026 + W1–W3 2027 | Forecast next 8 weeks | Rate 2026 /100k |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Ondo | 2,265 | 466 | 31.9 | 27.5 | 59.3 | 8.77 |
| 2 | Edo | 1,456 | 129 | 5.0 | 4.4 | 9.5 | 2.70 |
| 3 | Bauchi | 1,175 | 301 | 34.9 | 38.1 | 73.0 | 3.62 |
| 4 | Taraba | 525 | 134 | 2.2 | 3.0 | 5.1 | 3.71 |
| 5 | Benue | 231 | 65 | 2.3 | 2.2 | 4.5 | 1.06 |
| 6 | Ebonyi | 224 | 26 | 0.0 | 0.2 | 0.3 | 0.80 |
| 7 | Kogi | 133 | 15 | 0.9 | 1.3 | 2.2 | 0.34 |
| 8 | Plateau | 101 | 33 | 0.3 | 2.0 | 2.3 | 0.70 |

The eight states total 156.2 projected confirmed cases over eight weeks, against 227.0 for the national ensemble. The state SARIMAs are nearly flat at recent weekly levels (Ondo about 7–8, Bauchi about 9–10 per week) because the recent weeks are low compared with the January peak and the model has no exogenous seasonal driver beyond the 52-week term. The national ensemble includes Prophet's seasonal rise, which explains most of the gap. At eight weeks the 95% intervals are wide and include zero for every state: Ondo 6.7 (0–34.0), Bauchi 9.5 (0–21.6) and Edo 1.0 (0–21.2). Weekly state values and intervals are in `outputs/forecasts/state_forecasts_8w.csv`.

![Eight-week SARIMA forecasts for the six highest-burden states](outputs/figures/fig_state_forecasts.png)

## 11. National transmission scenarios, 8 weeks from 2026 W48

`src/analysis/scenarios.py` projects weekly confirmed cases with the same renewal equation and serial-interval distribution used for Rt, conditional on a constant Rt over the eight-week horizon:

- **Baseline:** latest posterior mean Rt 1.238 held constant.
- **Increasing transmission:** Rt rises to 1.5 (each case infects 1.5 others on average).
- **Declining transmission:** Rt falls to 0.9 through control measures.

| Scenario | Rt assumed | 4-week total (2026 W49–W52) | 8-week total | Peak weekly cases | Peak week | Weekly range over 8 weeks |
|---|---:|---:|---:|---:|---|---|
| Baseline | 1.238 | 119.3 | 315.8 | 58.7 | 2027 W3 | 25.0 → 58.7 |
| Increasing transmission | 1.500 | 174.4 | 633.1 | 159.2 | 2027 W3 | 30.3 → 159.2 |
| Declining transmission | 0.900 | 67.1 | 119.9 | 18.2 | 2026 W49 | 18.2 → 12.0 |

Under the baseline assumption, projected weekly confirmed cases rise from 25.0 in 2026 W49 to 58.7 in 2027 W3 (315.8 over eight weeks). If Rt falls to 0.9, weekly cases decline steadily and total 119.9 over eight weeks. If Rt rises to 1.5, the eight-week total reaches 633.1 and weekly cases reach 159 by 2027 W3. The scenario range is wider than the ensemble time-series interval because it translates different transmission assumptions directly into incidence; the two are complementary, not competing estimates. `outputs/forecasts/scenarios_weekly.csv` lists every scenario-week value.

![Three 8-week transmission scenarios](outputs/figures/fig_scenarios.png)

## 12. Dashboard

**Live dashboard:** <https://largest-colour-lucas-bundle.trycloudflare.com>

The live link is a Cloudflare quick tunnel serving the Streamlit app from the local project server; it stays up while that server and tunnel are running. To host it permanently, create a Streamlit Community Cloud app from this repository with `src/dashboard/app.py` as the main file path.

`src/dashboard/app.py` is a Streamlit application styled with the project palette (`#713600`, `#C05800`, `#FDFBD4`, `#38240D`) and Montserrat; the widget theme and font are set in `.streamlit/config.toml`. Run it from the project root:

```bash
python -m pip install -r requirements.txt
streamlit run src/dashboard/app.py
```

It is then available at <http://localhost:8501>.

Sidebar filters: disease (Lassa fever), state focus (national or any of the 36 states/FCT), period (full window, 2024–2026, 2025–2026 or 2026 to date) and forecast model. Tabs cover the national overview, epidemic curves, state map and incidence ranking, seasonality, 4- and 8-week forecasts, Rt, walk-forward evaluation and scenarios. Motion includes an animated monthly map, a month-by-month national curve, staggered card entry and hover transitions. The dashboard reads the processed CSVs in `data/processed`, tables in `outputs/tables`, forecasts in `outputs/forecasts` and the boundary GeoJSON in `data/external`.

## 13. Limitations

- NCDC situation reports are revised retrospectively; the weekly sum and the final printed cumulative total differ, and the state panel reconstructs weeks with missing or failed tables from cumulative changes between clean reports rather than from individual state-week reports.
- Twelve national weeks and 2,997 state-weeks were imputed. Imputed values are flagged, but uncertainty in imputed weeks is not carried into the models.
- State Table 3 is an image. OCR reconciliation is validated against printed totals, but some reports fail reconciliation or have layout defects; those weeks are excluded as anchors and imputed. The `report_clean` flag preserves which state-weeks rest on clean tables.
- Population denominators are 2022 projections applied to all years, so rates for earlier years are approximate and assume no boundary or population changes.
- The evaluation period is short (23 origins, one dominant 2025–2026 wave), and the 8-week horizon includes the seasonal turn into 2027. Error metrics should not be assumed to hold for other epidemics.
- Rt uses a fixed serial-interval distribution and does not model reporting delays or imported cases.
- Case definitions and surveillance practice may have changed over 2021–2026; no formal adjustment is possible from the reports alone.
- State forecasts use a single fixed SARIMA order per state and were not backtested, so their accuracy is unknown; the national walk-forward results do not transfer to them.
- The `R/rt_epiestim.R` translation is provided for reproducibility but was not executed in this environment.

## 14. Reproducing the analysis

### Environment

Python 3.13. Dependencies are listed in `requirements.txt` (numpy, pandas, scipy, statsmodels, prophet, matplotlib, plotly, streamlit, geopandas, pypdfium2, rapidocr-onnxruntime, rapidocr dependencies, nbformat/nbconvert, ipykernel). R and EpiEstim are optional and only needed for `R/rt_epiestim.R`.

The local `.venv/` (about 1.1 GB) is this machine's Python environment. It is ignored by git and is not part of the repository; create your own environment and install `requirements.txt` to run the code elsewhere.

```bash
python -m pip install -r requirements.txt
# optional: download the raw PDFs from the NCDC listing
python src/data_collection/scrape_ncdc_sitreps.py
python src/data_collection/fetch_external.py
# full pipeline (or --skip-ocr to reuse data/interim/state_ocr_results.jsonl)
python run_pipeline.py
```

`run_pipeline.py --only eda,stationarity,forecasting,rt_estimation,state_forecasts,scenarios` reruns analysis steps on the existing cleaned data. Notebooks are standard Jupyter notebooks in `notebooks/` and can be run in order with `jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb`; `python scripts/make_notebooks.py` rebuilds them from their source cells.

### Repository map

```
├── README.md
├── requirements.txt
├── run_pipeline.py
├── .gitignore
├── .streamlit/config.toml  Streamlit theme and Montserrat font
├── R/rt_epiestim.R
├── data/
│   ├── raw/                 manifest, listing snapshot, downloaded PDFs (PDFs ignored by git)
│   ├── interim/             parsed report tables, OCR JSONL (generated, ignored by git)
│   ├── external/            state boundaries and 2022 population projections
│   └── processed/           lassa_national_weekly.csv, lassa_state_weekly.csv, data dictionaries
├── outputs/
│   ├── tables/              annual summaries, peaks, seasonality, stationarity, metrics, Rt, scenarios, QA and cleaning logs
│   ├── forecasts/           walk-forward predictions, final national forecasts, state forecasts, scenarios
│   └── figures/             PNG figures used in this report and notebooks
├── notebooks/               01_data_extraction_and_cleaning … 08_state_forecasts_and_scenarios
├── scripts/make_notebooks.py rebuilds the eight notebooks
└── src/
    ├── data_collection/     scrape_ncdc_sitreps.py, repair_sitreps.py, extract_national_table1.py,
    │                        extract_state_tables.py, fetch_external.py, survey scripts
    ├── preprocessing/       parse_national.py, build_national.py, build_state.py
    ├── analysis/            config.py, eda.py, stationarity.py, forecasting.py, rt_estimation.py,
    │                        state_forecasts.py, scenarios.py
    └── dashboard/           app.py
```

Outputs are regenerated by the pipeline; figures in this report refer to the committed files in `outputs/figures/`. Raw NCDC PDFs and the OCR JSONL are intentionally excluded from version control. The exact files used are listed in `data/raw/sitreps_manifest.csv` and `data/interim/national_weekly_as_reported.csv`.

## 15. Glossary

| Term | Meaning |
|---|---|
| ACF / PACF | Autocorrelation and partial autocorrelation functions; describe how a series correlates with its own past values |
| ADF test | Augmented Dickey–Fuller test; null hypothesis is a unit root (non-stationarity) |
| ARIMA(p,d,q) | Autoregressive integrated moving average model with p AR terms, d differences and q MA terms |
| SARIMA | Seasonal ARIMA with additional seasonal terms at lag 52 for weekly data |
| Prophet | Additive time-series model with trend and yearly seasonality (Taylor and Letham, 2018) |
| Naive / seasonal naive | Benchmarks using the last observed value or the value 52 weeks earlier |
| Ensemble | Simple average of ARIMA, SARIMA and Prophet point forecasts; outer envelope of their intervals |
| MAE / RMSE | Mean absolute error / root mean squared error (same units as weekly cases) |
| WAPE | Weighted absolute percentage error: sum(|error|) / sum(actual) |
| MASE | Mean absolute scaled error: MAE scaled by the in-sample seasonal-naive MAE |
| Walk-forward evaluation | Repeatedly refitting a model at earlier dates and scoring forecasts against later observed data |
| Rt | Effective reproduction number: average number of secondary infections per infected case at time t |
| Renewal equation | Model relating current incidence to past incidence through Rt and the serial-interval distribution |
| Serial interval | Time between symptom onset in a primary case and a secondary case |
| 95% interval / CrI | 95% forecast interval or Bayesian credible interval; a range of plausible values |
| Epi week | NCDC/ISO epidemiological week number; the 2026 window here stops at W48 |
| CFR | Case fatality ratio: deaths divided by confirmed cases |
| WAPE % | WAPE expressed as a percentage of total actual cases |
| FCT | Federal Capital Territory (Abuja) |
| Clean report | A state Table 3 extraction whose rows reconcile to the printed Total row and whose state names resolve |
| Imputed week | A week without a usable report whose value is reconstructed from cumulative totals and flagged |

## 16. References and sources

- Nigeria Centre for Disease Control and Prevention. *An update of Lassa fever outbreak in Nigeria* (weekly situation reports, 2007–2026). <https://ncdc.gov.ng/diseases/sitreps/?cat=5&name=An%20update%20of%20Lassa%20fever%20outbreak%20in%20Nigeria>
- Cori A, Ferguson NM, Fraser C, Cauchemez S (2013). A new framework and software to estimate time-varying reproduction numbers during epidemics. *American Journal of Epidemiology* 178(9):1505–1512.
- Taylor SJ, Letham B (2018). Forecasting at scale. *The American Statistician* 72(1):37–45.
- Hyndman RJ, Koehler AB (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting* 22(4):679–688.
- geoBoundaries. gbOpen NGA ADM1 boundaries (GRID3 source, CC BY 4.0). <https://www.geoboundaries.org/>
- National Population Commission / National Bureau of Statistics, Nigeria; state population projections compiled by CityPopulation. <https://www.citypopulation.de/en/nigeria/admin/>
- Runge J et al. / Statsmodels developers. `statsmodels` time-series models (ARIMA, SARIMAX, ADF, KPSS). <https://www.statsmodels.org/>
- Meta Open Source. Prophet. <https://facebook.github.io/prophet/>
- RapidOCR. <https://github.com/RapidAI/RapidOCR>
