# EpiEstim version of the Rt analysis (R/rt_epiestim.R)
#
# The project's Rt estimates are produced in Python by
# src/analysis/rt_estimation.py, which implements the renewal-equation
# estimator of Cori et al. (2013) with a Gamma(1,1) prior and a 4-week
# trailing window. This script reproduces the same calculation with the
# EpiEstim R package when R and EpiEstim are available.
#
# Usage: Rscript R/rt_epiestim.R
# Reads data/processed/lassa_national_weekly.csv and writes
# outputs/tables/rt_national_weekly_epiestim.csv.
#
# Note: the sliding windows below end at weeks 5-308, the first windows with a
# full 4-week incidence period (weeks 2-5 onward). The Python output also
# reports weeks 1-4 using the shorter available window and the prior, which
# R's estimate_R does not.

if (!requireNamespace("EpiEstim", quietly = TRUE)) {
  stop("Install EpiEstim first: install.packages('EpiEstim')")
}
library(EpiEstim)

d <- read.csv("data/processed/lassa_national_weekly.csv", stringsAsFactors = FALSE)
d <- d[order(d$epi_year, d$epi_week), ]
inc <- data.frame(dates = as.Date(d$week_start), I = d$confirmed_clean)

# Serial interval: gamma with mean 12 days (1.71 weeks) and SD 5 days
# (0.71 weeks), discretised on weekly lags 1..10.
si_mean <- 12 / 7
si_sd <- 5 / 7
k <- 1:10
si <- pgamma(k + 0.5, shape = (si_mean / si_sd)^2, scale = si_sd^2 / si_mean) -
      pgamma(pmax(k - 0.5, 0), shape = (si_mean / si_sd)^2, scale = si_sd^2 / si_mean)
si <- si / sum(si)
si_distr <- c(0, si)

n <- nrow(inc)
t_start <- 2:(n - 3)
t_end <- t_start + 3
cfg <- make_config(list(
  t_start = t_start,
  t_end = t_end,
  mean_si = si_mean,
  std_si = si_sd,
  mean_prior = 1,
  std_prior = 1
))
res <- estimate_R(inc, method = "parametric_si", config = cfg)

inc_win <- sapply(seq_along(t_end), function(j) sum(inc$I[t_start[j]:t_end[j]]))
out <- data.frame(
  epi_year = d$epi_year[t_end],
  epi_week = d$epi_week[t_end],
  week_start = d$week_start[t_end],
  incidence_window = inc_win,
  rt_mean = res$R$`Mean(R)`,
  rt_lower = res$R$`Quantile.0.025(R)`,
  rt_upper = res$R$`Quantile.0.975(R)`
)
write.csv(out, "outputs/tables/rt_national_weekly_epiestim.csv", row.names = FALSE)
cat("EpiEstim finished. Output written to outputs/tables/rt_national_weekly_epiestim.csv\n")
