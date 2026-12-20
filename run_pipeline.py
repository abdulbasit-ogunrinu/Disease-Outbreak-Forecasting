"""Reproduce the analysis from the downloaded NCDC situation reports.

Usage:
    python run_pipeline.py                  # full pipeline, including Table 3 OCR
    python run_pipeline.py --skip-ocr       # reuse data/interim/state_ocr_results.jsonl
    python run_pipeline.py --only forecasting,rt_estimation

Raw PDFs are expected in data/raw/sitreps/. They are listed with URLs in
data/raw/sitreps_manifest.csv and can be re-downloaded with
src/data_collection/scrape_ncdc_sitreps.py.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STEPS = [
    ("parse_national", ["src/preprocessing/parse_national.py"]),
    ("build_national", ["src/preprocessing/build_national.py"]),
    ("extract_state", ["src/data_collection/extract_state_tables.py", "--workers", "5"]),
    ("build_state", ["src/preprocessing/build_state.py"]),
    ("eda", ["src/analysis/eda.py"]),
    ("stationarity", ["src/analysis/stationarity.py"]),
    ("forecasting", ["src/analysis/forecasting.py"]),
    ("rt_estimation", ["src/analysis/rt_estimation.py"]),
    ("state_forecasts", ["src/analysis/state_forecasts.py"]),
    ("scenarios", ["src/analysis/scenarios.py"]),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ocr", action="store_true", help="skip Table 3 OCR and reuse the interim JSONL")
    ap.add_argument("--only", default=None, help="comma-separated step names")
    args = ap.parse_args()
    selected = set(args.only.split(",")) if args.only else None
    t0 = time.time()
    for name, cmd in STEPS:
        if selected is not None and name not in selected:
            continue
        if name == "extract_state" and args.skip_ocr:
            print("[skip] extract_state (--skip-ocr)", flush=True)
            continue
        print(f"[run] {name}: {' '.join(cmd)}", flush=True)
        subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)
    print(f"pipeline finished in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
