"""Shared paths, palette and plotting helpers for the analysis modules."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
EXTERNAL = DATA / "external"
OUTPUTS = ROOT / "outputs"
TABLES = OUTPUTS / "tables"
FIGURES = OUTPUTS / "figures"
FORECASTS = OUTPUTS / "forecasts"
INTERIM = DATA / "interim"

for _p in (TABLES, FIGURES, FORECASTS, INTERIM):
    _p.mkdir(parents=True, exist_ok=True)

# Project palette (dark amber to pale cream).
PALETTE = {
    "amber": "#713600",
    "orange": "#C05800",
    "cream": "#FDFBD4",
    "brown": "#38240D",
}
PALETTE_LIST = [PALETTE["amber"], PALETTE["orange"], PALETTE["cream"], PALETTE["brown"]]
MODEL_COLOURS = {
    "Naive": "#A6A6A6",
    "Seasonal naive": "#8C6D3F",
    "ARIMA": PALETTE["amber"],
    "SARIMA": PALETTE["orange"],
    "Prophet": PALETTE["brown"],
    "Ensemble": "#4D7C0F",
}

STATES = [
    "Abia", "Adamawa", "Akwa Ibom", "Anambra", "Bauchi", "Bayelsa", "Benue",
    "Borno", "Cross River", "Delta", "Ebonyi", "Edo", "Ekiti", "Enugu", "FCT",
    "Gombe", "Imo", "Jigawa", "Kaduna", "Kano", "Katsina", "Kebbi", "Kogi",
    "Kwara", "Lagos", "Nasarawa", "Niger", "Ogun", "Ondo", "Osun", "Oyo",
    "Plateau", "Rivers", "Sokoto", "Taraba", "Yobe", "Zamfara",
]

# geoBoundaries shapeName -> state label used in the case data.
GEO_NAME_MAP = {
    "Abuja Federal Capital Territory": "FCT",
    "Nasarawa": "Nasarawa",
}


def setup_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 150,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.edgecolor": PALETTE["brown"],
        "axes.labelcolor": PALETTE["brown"],
        "axes.titlecolor": PALETTE["brown"],
        "xtick.color": PALETTE["brown"],
        "ytick.color": PALETTE["brown"],
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.color": "#C9B99A",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "legend.frameon": False,
    })


def save_fig(fig, name: str) -> Path:
    path = FIGURES / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("figure:", path.relative_to(ROOT))
    return path


def load_national() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED / "lassa_national_weekly.csv", parse_dates=["week_start", "week_end", "date"])
    df["epi_week"] = df["epi_week"].astype(int)
    df["period"] = df["epi_year"].astype(str) + " W" + df["epi_week"].astype(str).str.zfill(2)
    df = df.sort_values(["epi_year", "epi_week"]).reset_index(drop=True)
    df["t"] = range(1, len(df) + 1)
    return df


def load_state() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED / "lassa_state_weekly.csv", parse_dates=["week_start", "week_end"])
    return df


def load_population() -> pd.DataFrame:
    return pd.read_csv(EXTERNAL / "nigeria_state_population.csv")


def load_geojson() -> "geopandas.GeoDataFrame":
    import geopandas as gpd
    g = gpd.read_file(EXTERNAL / "nga_adm1_geoboundaries.geojson")
    g["state"] = g["shapeName"].replace(GEO_NAME_MAP)
    return g
