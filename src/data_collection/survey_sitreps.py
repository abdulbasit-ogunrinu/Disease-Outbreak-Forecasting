"""Survey the downloaded NCDC Lassa fever situation reports.

Runs pdfplumber over every PDF and writes one row per report describing what
can be parsed from it: page count, whether the page-1 summary table is text,
and whether the Table 3 state table is machine readable. The survey drives the
parsing strategy in extract_sitrep_tables.py.

Output: data/interim/sitrep_survey.csv
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import pdfplumber

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional

    def tqdm(items, desc=""):
        return items

ROOT = Path(__file__).resolve().parents[2]
PDF_DIR = ROOT / "data" / "raw" / "sitreps"
OUT = ROOT / "data" / "interim" / "sitrep_survey.csv"

STATES = {
    "Abia", "Adamawa", "Akwa Ibom", "Anambra", "Bauchi", "Bayelsa", "Benue",
    "Borno", "Cross River", "Delta", "Ebonyi", "Edo", "Ekiti", "Enugu", "FCT",
    "Gombe", "Imo", "Jigawa", "Kaduna", "Kano", "Katsina", "Kebbi", "Kogi",
    "Kwara", "Lagos", "Nasarawa", "Niger", "Ogun", "Ondo", "Osun", "Oyo",
    "Plateau", "Rivers", "Sokoto", "Taraba", "Yobe", "Zamfara",
}


def count_state_names(text: str) -> int:
    return sum(1 for state in STATES if re.search(rf"\b{re.escape(state)}\b", text))


def survey_file(path: Path) -> dict:
    row = {"file": path.name, "pages": 0, "table1_text": 0, "table3_page": "", "table3_state_hits": 0,
           "header_week": "", "header_year": "", "extractable_chars": 0}
    try:
        with pdfplumber.open(path) as pdf:
            row["pages"] = len(pdf.pages)
            full_text = []
            for number, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                full_text.append(text)
                row["extractable_chars"] += len(text)
                if "Table 1" in text or "Table1" in text:
                    row["table1_text"] = 1
                if "States" in text and count_state_names(text) >= 4 and number > 1:
                    row["table3_page"] = number
                    row["table3_state_hits"] = max(row["table3_state_hits"], count_state_names(text))
            head = full_text[0][:600] if full_text else ""
            week = re.search(r"Epi\s*Week\s*[:\-]?\s*(\d{1,2})", head, re.IGNORECASE)
            year = re.search(r"(20[12]\d)", head)
            row["header_week"] = week.group(1) if week else ""
            row["header_year"] = year.group(1) if year else ""
    except Exception as exc:  # corrupt or encrypted PDF
        row["error"] = str(exc)[:120]
    return row


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(PDF_DIR.glob("*.pdf"))
    rows = []
    for path in tqdm(files, desc="surveying reports"):
        rows.append(survey_file(path))
    keys = sorted({k for r in rows for k in r})
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"surveyed {len(rows)} reports -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
