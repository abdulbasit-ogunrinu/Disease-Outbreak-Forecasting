"""Extract the page-1 summary table (Table 1) from every Lassa fever sitrep.

Each NCDC Lassa fever situation report opens with a summary table covering the
current epidemiological week, the year-to-date cumulative total and the same
period one year earlier. This script dumps those table rows together with the
page-1 header text. Parsing into tidy columns happens in
src/preprocessing/build_national.py so that the raw extraction stays auditable.

Output: data/interim/national_table1_raw.csv (one row per report, JSON payload)
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pdfplumber

ROOT = Path(__file__).resolve().parents[2]
PDF_DIR = ROOT / "data" / "raw" / "sitreps"
MANIFEST = ROOT / "data" / "raw" / "sitreps_manifest.csv"
OUT = ROOT / "data" / "interim" / "national_table1_raw.csv"


def squash(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text.replace("\n", " ")).strip()


def extract(path: Path) -> dict:
    record = {"file": path.name, "p1_text": "", "table_rows": []}
    with pdfplumber.open(path) as pdf:
        page = pdf.pages[0]
        record["p1_text"] = page.extract_text() or ""
        for table in page.extract_tables():
            rows = [[squash(cell) for cell in row] for row in table]
            joined = " ".join(" ".join(r) for r in rows).lower()
            if "current week" in joined and ("confirmed" in joined or "cumulative" in joined):
                record["table_rows"] = rows
                break
    return record


def main() -> None:
    manifest = list(csv.DictReader(MANIFEST.open(encoding="utf-8")))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    records = []
    missing = 0
    for row in manifest:
        path = ROOT / row["local_file"] if row["local_file"] else None
        if path is None or not path.exists():
            missing += 1
            continue
        try:
            record = extract(path)
        except Exception as exc:
            record = {"file": path.name, "p1_text": "", "table_rows": [], "error": str(exc)[:200]}
        record["manifest_week"] = row["week_label"]
        record["manifest_date"] = row["date_label"]
        record["pdf_url"] = row["pdf_url"]
        records.append(record)

    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file", "manifest_week", "manifest_date", "pdf_url", "p1_text", "table_rows", "error"])
        writer.writeheader()
        for record in records:
            writer.writerow({
                "file": record["file"],
                "manifest_week": record["manifest_week"],
                "manifest_date": record["manifest_date"],
                "pdf_url": record["pdf_url"],
                "p1_text": record["p1_text"],
                "table_rows": json.dumps(record["table_rows"], ensure_ascii=False),
                "error": record.get("error", ""),
            })

    found = sum(1 for r in records if r["table_rows"])
    print(f"reports processed: {len(records)} (missing files: {missing}), Table 1 found in {found}")


if __name__ == "__main__":
    main()
