"""Download and prepare the external reference data used in the analysis.

Outputs
-------
data/external/nga_adm1_geoboundaries.geojson
    Nigeria ADM1 (36 states + FCT) boundaries, geoBoundaries gbOpen release
    (GRID3 source, CC BY 4.0). Used for the state maps.
data/external/nigeria_state_population.csv
    State population: 2006 census counts and the 2022-03-21 projection published
    by the National Population Commission / National Bureau of Statistics and
    compiled on CityPopulation. Used only to convert case counts to rates per
    100,000 people.

Usage: python src/data_collection/fetch_external.py
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "data" / "external"
RAW = ROOT / "data" / "raw"
GEO_URL = "https://www.geoboundaries.org/api/current/gbOpen/NGA/ADM1/"
POP_URL = "https://www.citypopulation.de/en/nigeria/admin/"
HEADERS = {"User-Agent": "Mozilla/5.0 (research data preparation)"}

NAME_MAP = {
    "Federal Capital Territory": "FCT",
    "Federal Capital Territory (Abuja)": "FCT",
    "Abuja Federal Capital Territory": "FCT",
}


def fetch_geojson() -> None:
    meta = requests.get(GEO_URL, headers=HEADERS, timeout=60).json()
    geojson = requests.get(meta["gjDownloadURL"], headers=HEADERS, timeout=180)
    geojson.raise_for_status()
    EXT.mkdir(parents=True, exist_ok=True)
    (EXT / "nga_adm1_geoboundaries.geojson").write_bytes(geojson.content)
    print("geojson:", len(geojson.content), "bytes; source", meta.get("boundarySource"),
          "license", meta.get("boundaryLicense"))


def fetch_population() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    html_cache = RAW / "citypop_nigeria_admin.html"
    if html_cache.exists():
        html = html_cache.read_text(encoding="utf-8")
    else:
        resp = requests.get(POP_URL, headers=HEADERS, timeout=90)
        resp.raise_for_status()
        html_cache.write_text(resp.text, encoding="utf-8")
        html = resp.text

    # State rows each sit in their own <tbody class="admin1"> block; LGA rows
    # sit in <tbody class="admin2"> blocks.
    blocks = re.findall(r'<tbody class="admin1">(.*?)</tbody>', html, re.S)
    rows = []
    for block in blocks:
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", block, re.S):
            name = re.search(r'<span itemprop="name">(.*?)</span>', tr)
            pops = re.findall(r'<td class="rpop"[^>]*>(.*?)</td>', tr, re.S)
            if not name or len(pops) < 3:
                continue
            state = re.sub(r"<[^>]+>", "", name.group(1)).strip()
            vals = [int(p.replace(",", "").strip()) if p.strip() not in ("", "...") else None for p in pops[:3]]
            rows.append({
                "state": NAME_MAP.get(state, state),
                "population_1991": vals[0],
                "population_2006": vals[1],
                "population_2022": vals[2],
                "source": "National Population Commission / NBS, compiled by CityPopulation (citypopulation.de/en/nigeria/admin)",
            })
    df = pd.DataFrame(rows)
    if len(df) != 37:
        raise RuntimeError(f"expected 37 state rows, found {len(df)}")
    EXT.mkdir(parents=True, exist_ok=True)
    df.to_csv(EXT / "nigeria_state_population.csv", index=False)
    print("population:", len(df), "rows; total 2022 =", f"{df['population_2022'].sum():,}",
          "; total 2006 =", f"{df['population_2006'].sum():,}")


if __name__ == "__main__":
    fetch_geojson()
    fetch_population()
