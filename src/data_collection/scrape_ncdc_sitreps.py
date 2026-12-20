"""Download NCDC Lassa fever situation reports listed on the NCDC website.

The NCDC publishes one situation report (PDF) per epidemiological week. The
listing page for the Lassa fever category holds every report published since
2017 on a single page, so a single request is enough to build the manifest.

Usage
-----
    python src/data_collection/scrape_ncdc_sitreps.py [--force]

Outputs
-------
    data/raw/listing/lassa_listing.html
    data/raw/sitreps/*.pdf
    data/raw/sitreps_manifest.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "https://ncdc.gov.ng"
LISTING_URL = (
    "https://ncdc.gov.ng/diseases/sitreps/"
    "?cat=5&name=An%20update%20of%20Lassa%20fever%20outbreak%20in%20Nigeria"
)
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PDF_DIR = RAW_DIR / "sitreps"
LISTING_DIR = RAW_DIR / "listing"
MANIFEST = RAW_DIR / "sitreps_manifest.csv"

HEADERS = {"User-Agent": "Mozilla/5.0 (research data collection; contact: analyst)"}

# An anchor in the listing, e.g.
#   <a class='black-text' href="/themes/common/files/sitreps/<hash>.pdf"
#      download="An update of Lassa fever outbreak in Nigeria_231126_48.pdf">
ANCHOR_RE = re.compile(
    r"href=\"(/themes/common/files/sitreps/[0-9a-f]+\.pdf)\"\s+"
    r"download=\"([^\"]+)\"",
    re.IGNORECASE,
)


def fetch(url: str, timeout: int = 60) -> bytes:
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def download_listing(force: bool = False) -> str:
    LISTING_DIR.mkdir(parents=True, exist_ok=True)
    target = LISTING_DIR / "lassa_listing.html"
    if target.exists() and not force:
        return target.read_text(encoding="utf-8", errors="replace")
    html = fetch(LISTING_URL).decode("utf-8", errors="replace")
    target.write_text(html, encoding="utf-8")
    return html


def parse_manifest(html: str) -> list[dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    for href, download_name in ANCHOR_RE.findall(html):
        if href in rows:
            continue
        stem = Path(download_name).stem
        # Download names end in "<ddmmyy>_<week>", e.g. ..._231126_48
        match = re.search(r"_(\d{6})_(\d+)", stem)
        date_label = match.group(1) if match else ""
        week_label = match.group(2) if match else ""
        rows[href] = {
            "pdf_url": BASE_URL + href,
            "download_name": download_name,
            "date_label": date_label,
            "week_label": week_label,
            "local_file": "",
        }
    return sorted(rows.values(), key=lambda r: (r["date_label"], r["week_label"]))


def safe_name(row: dict[str, str]) -> str:
    week = row["week_label"] or "na"
    date = row["date_label"] or "na"
    digest = row["pdf_url"].rsplit("/", 1)[-1].replace(".pdf", "")[:10]
    return f"lassa_w{int(week):02d}_{date}_{digest}.pdf" if week.isdigit() else f"lassa_{digest}.pdf"


def _download_one(row: dict[str, str], force: bool) -> bool:
    name = safe_name(row)
    target = PDF_DIR / name
    if target.exists() and target.stat().st_size > 10_000 and not force:
        return True
    for attempt in range(3):
        try:
            payload = fetch(row["pdf_url"], timeout=120)
            if not payload.startswith(b"%PDF"):
                raise ValueError("response is not a PDF")
            target.write_bytes(payload)
            return True
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            print(f"attempt {attempt + 1} failed for {name}: {exc}")
            time.sleep(2 * (attempt + 1))
    print(f"giving up on {row['pdf_url']}")
    return False


def download_all(rows: list[dict[str, str]], force: bool = False, workers: int = 6) -> None:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    PDF_DIR.mkdir(parents=True, exist_ok=True)
    for row in rows:
        row["local_file"] = str((PDF_DIR / safe_name(row)).relative_to(ROOT)).replace("\\", "/")

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_download_one, row, force): row for row in rows}
        for future in as_completed(futures):
            done += 1
            if done % 25 == 0 or done == len(rows):
                print(f"{done}/{len(rows)} reports processed")


def write_manifest(rows: list[dict[str, str]]) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["pdf_url", "download_name", "date_label", "week_label", "local_file"],
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download files that already exist")
    parser.add_argument("--listing-only", action="store_true", help="refresh the manifest without downloading PDFs")
    args = parser.parse_args()

    html = download_listing(force=args.force)
    rows = parse_manifest(html)
    print(f"found {len(rows)} situation reports on the listing page")
    if not args.listing_only:
        download_all(rows, force=args.force)
    write_manifest(rows)
    print(f"manifest written to {MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
