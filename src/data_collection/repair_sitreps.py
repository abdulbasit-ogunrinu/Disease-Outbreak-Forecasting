"""Verify downloaded NCDC situation reports and re-download missing or truncated ones.

The NCDC server occasionally drops a connection mid-transfer, leaving a truncated
PDF. This script opens every file with PDFium, deletes anything that cannot be
opened, and retries the download until every manifest entry is a valid PDF.

Usage: python src/data_collection/repair_sitreps.py [--passes 4]
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import pypdfium2 as pdfium

from scrape_ncdc_sitreps import MANIFEST, ROOT, fetch

DATA_DIR = ROOT / "data" / "raw" / "sitreps"


def is_valid(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 20_000:
        return False
    try:
        doc = pdfium.PdfDocument(str(path))
        pages = len(doc)
        doc.close()
        return pages > 0
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--passes", type=int, default=4)
    args = parser.parse_args()

    rows = list(csv.DictReader(MANIFEST.open(encoding="utf-8")))
    for attempt in range(1, args.passes + 1):
        bad = []
        for row in rows:
            path = ROOT / row["local_file"]
            if not is_valid(path):
                bad.append((row, path))
        print(f"pass {attempt}: {len(rows) - len(bad)} valid, {len(bad)} missing or corrupt")
        if not bad:
            break
        for row, path in bad:
            if path.exists():
                path.unlink()
            try:
                payload = fetch(row["pdf_url"], timeout=180)
                if not payload.startswith(b"%PDF"):
                    raise ValueError("not a PDF")
                path.write_bytes(payload)
            except Exception as exc:
                print(f"  retry later: {path.name}: {exc}")
            time.sleep(0.5)
        time.sleep(3)

    final_bad = [row["local_file"] for row in rows if not is_valid(ROOT / row["local_file"])]
    print(f"invalid after repair: {len(final_bad)}")
    for item in final_bad:
        print("  ", item)


if __name__ == "__main__":
    main()
