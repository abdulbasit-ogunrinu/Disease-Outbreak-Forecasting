"""Extract the state-level Table 3 from every Lassa fever situation report.

Table 3 in the NCDC Lassa fever sitreps (2021-2026) is a picture, not text.
For each report this module:

1. finds the page that carries Table 3;
2. renders it, finds the vertical grid lines that delimit the 13 table columns;
3. reads the state-name column with RapidOCR and maps names to the 36 states
   plus the FCT (filling any missed rows from the regular row spacing);
4. crops every numeric cell and reads it twice, once as a plain RGB crop and
   once as a thresholded, 2x upscaled, padded crop (the second form is needed
   to pick up lone "1" digits that the recogniser otherwise returns blank);
5. sums the state rows and compares them with the printed Total row.

Reports where the first render does not reproduce the printed Total row are
re-read at other scales and the readings are merged per cell. A small
constraint solver then picks, for every metric column, the set of per-cell
readings whose sum equals the printed Total. Anything still unresolved is
kept in the QA fields and flagged.

Disagreements between the printed Total row and Table 1 on page 1 are kept
separately: those are inconsistencies in the published report, not OCR
failures (e.g. the 2022 week 10 report prints 3079 cumulative suspected cases
in Table 1 and 3075 in Table 3).

The per-report output is appended to data/interim/state_ocr_results.jsonl.
The cleaned state-week panel is assembled in src/preprocessing/build_state.py.

Usage:
  python src/data_collection/extract_state_tables.py --workers 5
  python src/data_collection/extract_state_tables.py --limit 6
  python src/data_collection/extract_state_tables.py --only lassa_w10_080325_d610896713.pdf
"""

from __future__ import annotations

import os

# Keep each OCR worker single-threaded so parallel workers do not fight for cores.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import difflib
import json
import re
import time
import unicodedata
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pypdfium2 as pdfium
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PDF_DIR = ROOT / "data" / "raw" / "sitreps"
PARSED = ROOT / "data" / "interim" / "national_weekly_as_reported.csv"
OUT_JSONL = ROOT / "data" / "interim" / "state_ocr_results.jsonl"

# Render scales tried in order. Stop at the first scale that reproduces the
# printed Total row exactly (and resolves every state name); otherwise merge.
SCALES = (3.0, 4.0, 2.5)

# Column indexes (0-based, from the 14 vertical grid lines). Rank is 0, state is
# 1, and 4 is the trend icon column, which carries no number.
NUMERIC_COLS = [2, 3, 5, 6, 7, 8, 9, 10, 11, 12]
METRIC_NAMES = [
    "cur_suspected", "cur_confirmed", "cur_probable", "cur_hcw", "cur_deaths",
    "cum_suspected", "cum_confirmed", "cum_probable", "cum_hcw", "cum_deaths",
]
KEY_METRICS = [
    "cur_suspected", "cur_confirmed", "cur_probable", "cur_deaths",
    "cum_suspected", "cum_confirmed", "cum_probable", "cum_deaths",
]
TABLE1_KEY = {
    "cur_suspected": "current_suspected", "cur_confirmed": "current_confirmed",
    "cur_probable": "current_probable", "cur_deaths": "current_deaths",
    "cum_suspected": "cum_suspected", "cum_confirmed": "cum_confirmed",
    "cum_probable": "cum_probable", "cum_deaths": "cum_deaths",
}

CANONICAL_STATES = [
    "Abia", "Adamawa", "Akwa Ibom", "Anambra", "Bauchi", "Bayelsa", "Benue",
    "Borno", "Cross River", "Delta", "Ebonyi", "Edo", "Ekiti", "Enugu", "FCT",
    "Gombe", "Imo", "Jigawa", "Kaduna", "Kano", "Katsina", "Kebbi", "Kogi",
    "Kwara", "Lagos", "Nasarawa", "Niger", "Ogun", "Ondo", "Osun", "Oyo",
    "Plateau", "Rivers", "Sokoto", "Taraba", "Yobe", "Zamfara",
]
# Recurring OCR slips seen when the state-name column is read. Only unambiguous
# forms that are not a canonical spelling belong here.
ALIASES = {
    "fct": "FCT", "abuja": "FCT", "fctabuja": "FCT",
    "akwaibom": "Akwa Ibom", "akwalbom": "Akwa Ibom", "akwaiborn": "Akwa Ibom",
    "crossriver": "Cross River", "crossnver": "Cross River",
    "nasarawa": "Nasarawa", "nassarawa": "Nasarawa",
    "opuo": "Ondo", "unbo": "Ogun", "ogum": "Ogun",
}

BLANK = {"states", "state"}

_OCR = None


def _ocr():
    global _OCR
    if _OCR is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR = RapidOCR()
    return _OCR


def norm_key(text: str) -> str:
    """Lower-case letters only, used to compare OCR state names."""
    return re.sub(r"[^a-z]", "", unicodedata.normalize("NFKC", text or "").lower())


CANON_BY_KEY = {norm_key(s): s for s in CANONICAL_STATES}


def match_state(text: str) -> tuple[str | None, float]:
    """Map an OCR state name to a canonical state, or (None, 0.0)."""
    key = norm_key(text)
    if not key:
        return None, 0.0
    if key in ALIASES:
        return ALIASES[key], 1.0
    if key in CANON_BY_KEY:
        return CANON_BY_KEY[key], 1.0
    matches = difflib.get_close_matches(key, list(CANON_BY_KEY), n=1, cutoff=0.72)
    if matches:
        ratio = difflib.SequenceMatcher(None, key, matches[0]).ratio()
        return CANON_BY_KEY[matches[0]], round(ratio, 3)
    return None, 0.0


DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "|": "1",
                           "S": "5", "B": "8", "g": "9", "Q": "0", "D": "0"})


def parse_cell_text(text: str, aspect: float | None = None) -> int | None:
    """Read an integer from a cell's OCR text, or None if it is not a number.

    Full-width digits are normalised, common lookalikes are mapped, and
    punctuation or currency marks (the recogniser often prefixes a digit with
    a yen sign) are dropped. Anything that still contains a letter is rejected,
    so stray marks such as "1c" or " 2C" do not become numbers.

    The recogniser sometimes repeats a single digit ("22" for "2"). The ink
    width-to-height ratio (``aspect``) separates one digit (below about 0.8)
    from two digits (above about 1.25), so a repeated multi-digit reading on a
    narrow crop is collapsed to one digit; any other multi-digit reading on a
    narrow crop is rejected.
    """
    t = unicodedata.normalize("NFKC", text or "").strip().translate(DIGIT_FIX)
    t = re.sub(r"[^0-9A-Za-z]", "", t)
    if not t or not re.fullmatch(r"[0-9]+", t):
        return None
    if aspect is not None and len(t) > 1:
        # A lone digit that the recogniser repeats ("22" for "2", "3３" for
        # "3") has a single-digit ink box; collapse it. A different multi-digit
        # reading on an unmistakably single-digit box is rejected.
        if aspect < 0.68 and len(set(t)) == 1:
            t = t[0]
        elif aspect < 0.50:
            return None
    return int(t)


# --------------------------------------------------------------------------
# Page geometry
# --------------------------------------------------------------------------

def find_table3_page(pdf: pdfium.PdfDocument) -> int:
    """Return the 0-based index of the page carrying Table 3.

    Pages that mention "Table 3" in the highlights are common, so a text hit
    alone is not enough. Candidate pages are rendered small and the one whose
    image really contains the 14-column state table is used.
    """
    heading, mentions = [], []
    for i in range(1, len(pdf)):
        try:
            txt = pdf[i].get_textpage().get_text_range()
        except Exception:
            continue
        if re.search(r"Table\s*3\s*[.:]", txt, re.IGNORECASE):
            heading.append(i)
        elif re.search(r"Table\s*3", txt, re.IGNORECASE):
            mentions.append(i)
    for group in (heading, mentions):
        for i in group:
            try:
                img = pdf[i].render(scale=2.0).to_pil()
                if len(find_column_bounds(img)) == 14:
                    return i
            except Exception:
                continue
    candidates = heading + mentions
    return max(candidates) if candidates else 3


def find_column_bounds(img) -> list[tuple[int, int, int]]:
    """Find the vertical grid lines of the state table on a rendered page.

    Grid lines are columns whose pixels are dark over most of the table body.
    Returns (x, y_top, y_bottom) for each line, merging twin lines (double
    borders) that are within 30 px of each other.
    """
    a = np.array(img.convert("L")).astype(float)
    H, W = a.shape
    frac = (a < 245)[int(0.2 * H):int(0.5 * H)].mean(axis=0)
    xs = np.where(frac > 0.9)[0]
    groups = []
    for x in xs:
        if groups and x - groups[-1][-1] <= 4:
            groups[-1].append(x)
        else:
            groups.append([x])
    raw = []
    for g in groups:
        x = int(np.mean(g))
        ys = np.where(a[:, x] < 245)[0]
        runs = []
        for y in ys:
            if runs and y - runs[-1][-1] <= 4:
                runs[-1].append(y)
            else:
                runs.append([y])
        if not runs:
            continue
        run = max(runs, key=len)
        if 0.3 * H < len(run) < 0.85 * H:
            raw.append((x, int(run[0]), int(run[-1])))
    merged = []
    for x, y0, y1 in raw:
        if merged and x - merged[-1][0] <= 30:
            px, py0, py1 = merged[-1]
            merged[-1] = ((px + x) // 2, min(py0, y0), max(py1, y1))
        else:
            merged.append((x, y0, y1))
    return merged


def _crop(img, xs, k, yt, scale, cy0, half0, pad0=4.0):
    """Crop a table cell. yt is the top of the text line in the state column.

    Offsets are given for a 2.5x render and scaled with the render.
    """
    s = scale / 2.5
    # Digits sit right next to the column rules in the earlier reports
    # (2021-2022), so crop the full cell; the rule lines are removed by the
    # ink mask rather than by padding the crop (which clipped the glyphs).
    cy = yt + cy0 * s
    half = half0 * s
    return img.crop((int(xs[k]), int(cy - half), int(xs[k + 1]), int(cy + half)))


def _ink_variants(crop, thr: int = 175) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Crop around the cell's ink and return two RGB views plus the ink aspect.

    Blank cells in Table 3 contain no ink at all, so an ink-free crop is
    reported as zero without calling the recogniser. Non-blank crops are
    cropped to the ink bounding box, contrast-stretched and centred on a white
    square, once at native size and once at 2x. The 2x view reads the lone
    "1" digits that dominate the cumulative-deaths column; the native view is
    slightly better on longer numbers. The third return value is the width /
    height ratio of the ink box, used to reject hallucinated extra digits.
    """
    g = np.array(crop.convert("L"))
    mask = g < thr
    # Drop table rules that fall inside the crop (vertical column rules and
    # the bottom border under the Total row). Everything else is kept, so a
    # digit that touches a rule is not itself clipped.
    mask[mask.mean(axis=1) > 0.85, :] = False
    mask[:, mask.mean(axis=0) > 0.85] = False
    ys, xs_ = np.where(mask)
    if len(ys) < 5:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs_.min()), int(xs_.max()) + 1
    aspect = (x1 - x0) / max(1, (y1 - y0))
    tight = g[max(0, y0 - 2):min(g.shape[0], y1 + 2),
              max(0, x0 - 2):min(g.shape[1], x1 + 2)]
    hi = max(160.0, float(np.percentile(tight, 80)))
    norm = np.clip((tight.astype(float) - 60.0) / (hi - 60.0), 0.0, 1.0)
    gray = (norm * 255).astype(np.uint8)
    h, w = gray.shape
    side = max(h, w) + 16
    canvas = np.full((side, side), 255, dtype=np.uint8)
    oy, ox = (side - h) // 2, (side - w) // 2
    canvas[oy:oy + h, ox:ox + w] = gray
    native = np.stack([canvas] * 3, axis=-1)
    up = np.array(Image.fromarray(canvas).resize((side * 2, side * 2), Image.LANCZOS))
    return native, np.stack([up] * 3, axis=-1), float(aspect)


def _cell_views(img, xs, k, yt, scale):
    """Ink-normalised views of one numeric cell as ((native, 2x), aspect)."""
    crop = _crop(img, xs, k, yt, scale, 9.0, 13.0)
    v = _ink_variants(crop)
    if v is None:
        return None
    return (v[0], v[1]), v[2]


# --------------------------------------------------------------------------
# Reading a single render
# --------------------------------------------------------------------------

def _detect_names(img, xs, y0, y1, ocr) -> list[dict]:
    """Detect text tokens in the state-name column."""
    sc = img.crop((xs[1] + 2, y0, xs[2] - 2, y1))
    res, _ = ocr(np.array(sc)[:, :, ::-1])
    tokens = []
    for box, txt, conf in (res or []):
        tokens.append({
            "y": y0 + float(min(p[1] for p in box)),
            "x0": float(min(p[0] for p in box)),
            "x1": float(max(p[0] for p in box)),
            "raw": txt.strip(),
            "conf": round(float(conf), 2),
        })
    tokens.sort(key=lambda t: (t["y"], t["x0"]))
    return tokens


def _merge_tokens(tokens: list[dict], scale: float) -> list[dict]:
    """Join words that sit on the same printed line, drop duplicate boxes.

    "Akwa Ibom" is often returned as two tokens ("Akwa", "Ibom") on the same
    line; overlapping boxes on one line are duplicate detections of the same
    text and only the more confident one is kept.
    """
    tol = 9.0 * scale / 2.5
    out: list[dict] = []
    for tok in sorted(tokens, key=lambda t: (t["y"], t["x0"])):
        if out and abs(tok["y"] - out[-1]["_line_y"]) < tol:
            prev = out[-1]
            # Words on one line are separated horizontally; a second box that
            # starts inside the first half of the previous box is a duplicate.
            if tok["x0"] > prev["x0"] + 0.45 * max(1.0, prev["x1"] - prev["x0"]):
                prev["raw"] = (prev["raw"] + " " + tok["raw"]).strip()
                prev["x1"] = max(prev["x1"], tok["x1"])
                prev["conf"] = max(prev["conf"], tok["conf"])
            elif tok["conf"] > prev["conf"]:
                tok["_line_y"] = prev["_line_y"]
                out[-1] = tok
            continue
        tok["_line_y"] = tok["y"]
        out.append(tok)
    return out


def _classify_token(tok: dict) -> str:
    key = norm_key(tok["raw"])
    if key in BLANK:
        return "header"
    if key.startswith("tot") or difflib.SequenceMatcher(None, key, "total").ratio() >= 0.75:
        return "total"
    state, score = match_state(tok["raw"])
    tok["state"] = state
    tok["score"] = score
    return "state"


def _read_name_cell(img, xs, yt, scale, ocr) -> tuple[str | None, float]:
    """Re-read one state-name cell as a whole line.

    Tries the plain line crop with full detection (words joined back together,
    so "Akwa" + "Ibom" becomes "Akwa Ibom"), the same crop with recognition
    only, and the two ink-normalised views.
    """
    s = scale / 2.5
    line = img.crop((xs[1] + 2, int(yt - 7 * s), xs[2] - 2, int(yt + 34 * s)))
    texts: list[str] = []
    res, _ = ocr(np.array(line)[:, :, ::-1].copy())
    if res:
        words = sorted(res, key=lambda r: min(p[0] for p in r[0]))
        texts.append(" ".join(t for _, t, _ in words))
    imgs = [np.array(line)[:, :, ::-1].copy()]
    views = _ink_variants(_crop(img, xs, 1, yt, scale, 9.0, 13.0, pad0=2.0))
    if views is not None:
        imgs += [views[0], views[1]]
    rec, _ = ocr.text_recognizer(imgs)
    texts += [rt for rt, _ in rec]
    best_state, best_score = None, 0.0
    for text in texts:
        state, score = match_state(text)
        if state is not None and score > best_score:
            best_state, best_score = state, score
    return best_state, best_score


def _resolve_names(img, xs, y0, y1, scale, ocr, tokens, total_y) -> tuple[list[dict], dict | None, list[dict]]:
    """Map the state-name column to canonical states in top-to-bottom order.

    Handles OCR slips (re-reading the name cell), phantom tokens on the table
    border, missed rows (regular row pitch) and duplicate names.
    """
    s = scale / 2.5
    tokens = _merge_tokens(tokens, scale)
    total_tok = None
    states = []
    for tok in tokens:
        kind = _classify_token(tok)
        if kind == "header":
            continue
        if kind == "total":
            if total_tok is None:
                total_tok = tok
            continue
        if tok["y"] < y0 + 12 * s:
            continue  # border artefact above the first row
        if total_y is not None and tok["y"] > total_y - 4:
            continue  # footer artefact below Total
        states.append(tok)
    if total_tok is not None:
        total_y = total_tok["y"]

    # Re-read any unresolved state name on its own. A name that resolves to a
    # state already used on an earlier row is a duplicate row in the printed
    # table (the 2021 week 52 report prints "Plateu" as a second Plateau row);
    # it is kept, with a __dup suffix, so column sums still reconcile.
    used: set[str] = set()
    dup_counts: dict[str, int] = {}
    for tok in states:
        st = tok.get("state")
        if st is None or st in used:
            alt_state, alt_score = _read_name_cell(img, xs, tok["y"], scale, ocr)
            if alt_state is not None and (alt_state not in used or alt_state == st):
                tok["state"] = alt_state
                tok["score"] = alt_score
                st = alt_state
        if st is not None and st not in used:
            used.add(st)
        elif st is not None:
            dup_counts[st] = dup_counts.get(st, 0) + 1
            tok["dup_of"] = st
            tok["state"] = f"{st}__dup{dup_counts[st]}"
            tok["score"] = 0.0
            used.add(tok["state"])
        else:
            tok["state"] = None

    # Fill gaps in the regular row pitch with a re-read of the missing name
    # cell. Real missed rows leave a gap of about two row pitches, so require
    # 1.75 pitches before treating a gap as a missing row; slightly taller
    # rows (wrapped names) must not create phantom rows.
    known = [t for t in states if t["state"] is not None]
    filled: list[dict] = []
    pitch = None
    if len(known) >= 3:
        ys = sorted(t["y"] for t in known)
        diffs = [b - a for a, b in zip(ys, ys[1:]) if b - a > 4]
        if diffs:
            base_pitch = min(diffs)
            small = [d for d in diffs if d <= 1.5 * base_pitch] or diffs
            p = float(np.median(small))
            if 0.5 * 30 * s <= p <= 2.0 * 30 * s:
                pitch = p
    if pitch is not None:
        ordered = sorted(states, key=lambda t: t["y"])
        for a, b in zip(ordered, ordered[1:]):
            gap = b["y"] - a["y"]
            if gap >= 1.75 * pitch:
                n_missing = int(round(gap / pitch)) - 1
                for k in range(1, n_missing + 1):
                    yt = a["y"] + pitch * k
                    alt_state, alt_score = _read_name_cell(img, xs, yt, scale, ocr)
                    if alt_state is not None and alt_state not in used:
                        used.add(alt_state)
                        filled.append({"y": yt, "raw": "(gap)", "conf": 0.0,
                                       "state": alt_state, "score": alt_score})
    states = sorted(states + filled, key=lambda t: t["y"])

    # Drop unresolved tokens that overlap a resolved row: these are duplicate
    # detections of the same line rather than a state without a name.
    if pitch is not None:
        known_ys = [t["y"] for t in states if t["state"] is not None]
        states = [t for t in states
                  if t["state"] is not None
                  or not any(abs(t["y"] - ky) < 0.6 * pitch for ky in known_ys)]

    # Label whatever is left as UNKNOWN_n (kept in QA, not as a real state).
    n_unknown = 0
    for tok in states:
        if tok["state"] is None:
            n_unknown += 1
            tok["state"] = f"UNKNOWN_{n_unknown}"
    return states, total_tok, filled


def _recognise_cells(img, xs, targets, scale, ocr) -> dict:
    """Recognise every numeric cell for the given (name, y) rows.

    Returns {name: {metric: {value: score, ...}}} with both cell variants as
    candidate readings; 0 (blank) is always a candidate with score 0.
    """
    cells = []
    for name, yt in targets:
        for k in NUMERIC_COLS:
            cells.append((name, k, _cell_views(img, xs, k, yt, scale)))
    # One recogniser call per non-blank cell: the 2x view is best for lone
    # digits, the native view for multi-digit numbers. Choosing the view from
    # the ink aspect halves the recognition work without losing the cases the
    # two views were introduced for.
    views, idxs = [], []
    aspects: dict[int, float] = {}
    for i, (_, _, v) in enumerate(cells):
        if v is None:
            continue
        (va, vb), aspect = v
        views.append(vb if aspect < 0.68 else va)
        idxs.append(i)
        aspects[i] = aspect
    rec, _ = ocr.text_recognizer(views) if views else ([], None)

    logs = {i: [["", 0.0], ["", 0.0]] for i in range(len(cells))}
    for i, (rt, rs) in zip(idxs, rec):
        logs[i][0] = [rt, round(float(rs), 2)]

    cands: dict[str, dict[str, dict[int, float]]] = {}
    raw_log: dict[str, dict[str, list]] = {}
    for i, (name, k, _) in enumerate(cells):
        mname = METRIC_NAMES[NUMERIC_COLS.index(k)]
        d: dict[int, float] = {0: 0.0}
        for (rt, rs) in logs[i]:
            v = parse_cell_text(rt, aspects.get(i))
            if v is not None:
                d[v] = max(d.get(v, 0.0), float(rs))
        cands.setdefault(name, {})[mname] = d
        raw_log.setdefault(name, {})[mname] = logs[i][0] + logs[i][1]
    return {"cands": cands, "raw": raw_log}


def _pick(d: dict[int, float]) -> tuple[int, float]:
    """Pick the most confident candidate; ties prefer the non-zero reading."""
    if not d:
        return 0, 0.0
    return max(d.items(), key=lambda kv: (kv[1], kv[0] != 0, kv[0]))


def read_render(pdf: pdfium.PdfDocument, page_index: int, task: dict, scale: float) -> dict:
    """Read Table 3 once at a given render scale."""
    img = pdf[page_index].render(scale=scale).to_pil()
    bounds = find_column_bounds(img)
    if len(bounds) != 14:
        raise ValueError(
            f"expected 14 column boundaries at scale {scale}, found {len(bounds)}: "
            f"{[b[0] for b in bounds]}")
    xs = [b[0] for b in bounds]
    y0 = int(np.median([b[1] for b in bounds]))
    y1 = int(np.median([b[2] for b in bounds]))
    ocr = _ocr()

    # Locate the Total row before resolving state names (needed to clip footer noise).
    prelim = _detect_names(img, xs, y0, y1, ocr)
    total_y = None
    for tok in prelim:
        kind = _classify_token(tok)
        if kind == "total":
            total_y = tok["y"]
            break
    states, total_tok, _ = _resolve_names(img, xs, y0, y1, scale, ocr, prelim, total_y)

    targets = [(t["state"], t["y"]) for t in states]
    if total_tok is not None:
        targets.append(("Total", total_tok["y"]))
    cells = _recognise_cells(img, xs, targets, scale, ocr)
    cands = cells["cands"]
    raw_log = cells["raw"]

    rows = []
    for t in states:
        row = {"state": t["state"], "y": round(float(t["y"]), 1),
               "name_ocr": t["raw"], "name_conf": round(float(t["conf"]), 2)}
        for mname in METRIC_NAMES:
            row[mname] = _pick(cands.get(t["state"], {}).get(mname, {0: 0.0}))[0]
        rows.append(row)

    total_cands = cands.get("Total", {m: {0: 0.0} for m in METRIC_NAMES})
    total = {m: _pick(total_cands.get(m, {0: 0.0}))[0] for m in METRIC_NAMES}
    sums = {m: int(sum(r[m] for r in rows)) for m in METRIC_NAMES}
    total_found = bool(total_tok is not None and total_tok["conf"] > 0)
    name_issues = [
        {"ocr": t["raw"], "assigned": t["state"], "y": round(float(t["y"]), 1)}
        for t in states if t["state"].startswith("UNKNOWN_")
    ]
    source_duplicates = [
        {"ocr": t["raw"], "state": t["dup_of"], "assigned": t["state"], "y": round(float(t["y"]), 1)}
        for t in states if t.get("dup_of")
    ]
    return {
        "scale": scale, "rows": rows, "total": total, "total_cands": total_cands,
        "cands": cands, "raw": raw_log, "sums": sums, "total_found": total_found,
        "name_issues": name_issues, "source_duplicates": source_duplicates,
    }


# --------------------------------------------------------------------------
# Merging renders: one column at a time, constrained to the printed Total
# --------------------------------------------------------------------------

def _majority_targets(passes: list[dict]) -> tuple[dict, dict]:
    """Column targets: the printed Total row value voted across passes."""
    targets, sources = {}, {}
    for m in METRIC_NAMES:
        votes: dict[int, float] = {}
        saw_total = False
        for p in passes:
            if not p["total_found"]:
                continue
            saw_total = True
            v, sc = _pick(p["total_cands"].get(m, {0: 0.0}))
            if sc <= 0 and v == 0:
                continue
            votes[v] = votes.get(v, 0.0) + 1.0 + sc
        if votes:
            targets[m] = max(votes.items(), key=lambda kv: kv[1])[0]
            sources[m] = "printed_total"
        elif saw_total:
            # A blank cell in the Total row is a printed zero.
            targets[m] = 0
            sources[m] = "printed_total_blank"
        else:
            targets[m] = None
            sources[m] = "missing"
    return targets, sources


def _solve_column(
    states: list[str],
    per_state: dict[str, dict[int, float]],
    target: int | None,
    state_pass_values: dict[str, list[int]],
) -> tuple[dict[str, int], bool, list[dict]]:
    """Choose one candidate per state so the column sums to the target.

    Candidates with score >= 0.15 are eligible; 0 is always eligible. A DP over
    sums finds the highest-scoring combination that hits the target exactly.
    Returns (values, solved, repairs) where repairs lists every state whose
    final value differs from its highest-confidence reading.
    """
    base = {s: _pick(per_state.get(s, {0: 0.0}))[0] for s in states}
    if target is None:
        return base, False, []
    if sum(base.values()) == target:
        return base, True, []

    # Only cells with some evidence of uncertainty may move off their base
    # reading: a disagreement between passes, a weak winning confidence, or a
    # second non-zero candidate. Everything else stays fixed, which keeps the
    # subset-sum step small.
    options: dict[str, list[int]] = {}
    for s in states:
        d = dict(per_state.get(s, {0: 0.0}))
        base_v, base_sc = _pick(d)
        votes = state_pass_values.get(s, [])
        nonzero = [v for v, sc in d.items() if v != 0 and sc >= 0.15]
        uncertain = (len(set(votes)) > 1) or (base_sc < 0.40) or (len(nonzero) >= 2)
        if not uncertain:
            continue
        opts = {base_v}
        opts |= set(votes)
        opts |= {v for v, sc in d.items() if sc >= 0.15}
        if base_sc < 0.55 or 0 in votes:
            opts.add(0)
        ranked = sorted(opts, key=lambda v: (v == base_v, d.get(v, 0.0), v != 0), reverse=True)[:4]
        if len(ranked) > 1:
            options[s] = ranked
    if not options:
        return base, False, []

    fixed_sum = sum(v for s, v in base.items() if s not in options)
    need = target - fixed_sum
    amb = list(options)
    # dp maps partial sum -> (score, [choices]); keep scores additive.
    dp: dict[int, tuple[float, list[int]]] = {0: (0.0, [])}
    for s in amb:
        opts = options[s]
        d = per_state.get(s, {0: 0.0})
        new_dp: dict[int, tuple[float, list[int]]] = {}
        for partial, (sc, chosen) in dp.items():
            for v in opts:
                # score of picking v: candidate confidence; small bonus if it
                # matches the pass votes (cells read the same way at each scale).
                votes = state_pass_values.get(s, [])
                bonus = 0.02 * votes.count(v) + (0.001 if v != 0 else 0.0)
                nsc = sc + d.get(v, 0.0) + bonus
                nsum = partial + v
                if nsum not in new_dp or nsc > new_dp[nsum][0]:
                    new_dp[nsum] = (nsc, chosen + [v])
        dp = new_dp
    if need not in dp:
        return base, False, []
    _, chosen = dp[need]
    solved = dict(base)
    for s, v in zip(amb, chosen):
        solved[s] = v
    repairs = [{"state": s, "base": base[s], "chosen": solved[s],
                "pass_readings": state_pass_values.get(s, [])}
               for s in states if solved[s] != base[s]]
    return solved, True, repairs


def merge_passes(passes: list[dict], task: dict) -> dict:
    """Combine several render passes into one state table."""
    # Prefer passes with resolved names and more rows as the base state list.
    good = [p for p in passes if not p["name_issues"]] or passes
    base = max(good, key=lambda p: (len(p["rows"]), -p["scale"]))
    states = [r["state"] for r in base["rows"]]
    for p in passes:
        for r in p["rows"]:
            if r["state"] not in states:
                states.append(r["state"])

    targets, target_sources = _majority_targets(passes)

    # Union of candidates per state/metric and the readings chosen by each pass.
    per_state: dict[str, dict[str, dict[int, float]]] = {
        s: {m: {0: 0.0} for m in METRIC_NAMES} for s in states}
    pass_values: dict[str, dict[str, list[int]]] = {s: {} for s in states}
    for s in states:
        for m in METRIC_NAMES:
            vals = []
            for p in passes:
                c = p["cands"].get(s, {}).get(m)
                if c is not None:
                    for v, sc in c.items():
                        per_state[s][m][v] = max(per_state[s][m].get(v, 0.0), sc)
                row = next((r for r in p["rows"] if r["state"] == s), None)
                if row is not None:
                    vals.append(row[m])
            pass_values[s][m] = vals

    solved_values: dict[str, dict[str, int]] = {s: {} for s in states}
    unresolved, repairs = [], []
    for m in METRIC_NAMES:
        col_cands = {s: per_state[s][m] for s in states}
        col_votes = {s: pass_values[s][m] for s in states}
        vals, solved, rep = _solve_column(states, col_cands, targets.get(m), col_votes)
        if (not solved and targets.get(m) is not None
                and task.get(TABLE1_KEY.get(m)) is not None
                and int(sum(vals.values())) == task[TABLE1_KEY[m]]):
            # The Total cell itself was misread or missed, but the state rows
            # reconcile exactly with the national total on page 1.
            solved = True
            targets[m] = int(sum(vals.values()))
            target_sources[m] = "table1_fallback"
            rep = []
        for s in states:
            solved_values[s][m] = vals[s]
        for r in rep:
            repairs.append({"metric": m, **r})
        if not solved:
            unresolved.append({
                "metric": m, "target": targets.get(m), "sum": int(sum(vals.values())),
                "source": target_sources.get(m),
            })

    rows = []
    for s in states:
        row = {"state": s}
        row.update({m: int(solved_values[s][m]) for m in METRIC_NAMES})
        rows.append(row)
    sums = {m: int(sum(r[m] for r in rows)) for m in METRIC_NAMES}
    total = {m: (targets.get(m) if targets.get(m) is not None else sums[m]) for m in METRIC_NAMES}
    sum_minus_target = {m: sums[m] - total[m] for m in METRIC_NAMES}

    # Publication inconsistencies: printed Total row vs national Table 1.
    table1_mismatches = {}
    for m in KEY_METRICS:
        t1 = task.get(TABLE1_KEY[m])
        if t1 is not None and total[m] != t1:
            table1_mismatches[m] = {"table3_total": total[m], "table1": t1,
                                    "diff": total[m] - t1}

    name_issues = []
    source_duplicates = []
    for p in passes:
        for issue in p["name_issues"]:
            if issue not in name_issues:
                name_issues.append(issue)
        for dup in p.get("source_duplicates", []):
            if dup not in source_duplicates:
                source_duplicates.append(dup)

    return {
        "rows": rows,
        "total": total,
        "sums": sums,
        "targets": targets,
        "target_sources": target_sources,
        "sum_minus_target": sum_minus_target,
        "unresolved_metrics": unresolved,
        "table1_mismatches": table1_mismatches,
        "repairs": repairs,
        "name_issues": name_issues,
        "source_duplicates": source_duplicates,
        "clean": (not unresolved) and (not name_issues),
        "base_state_count": len(base["rows"]),
    }


# --------------------------------------------------------------------------
# Per-report driver
# --------------------------------------------------------------------------

def process_report(task: dict) -> dict:
    base = {
        "file": task["file"], "epi_year": task["epi_year"], "epi_week": task["epi_week"],
        "pdf_url": task.get("pdf_url"), "page_index": None, "ok": False,
        "error": None, "rows": [], "total": {}, "qa": {}, "attempts": [],
    }
    try:
        t0 = time.time()
        pdf = pdfium.PdfDocument(str(PDF_DIR / task["file"]))
        page_index = find_table3_page(pdf)
        base["page_index"] = page_index

        passes: list[dict] = []
        last_err = None
        for scale in SCALES:
            try:
                res = read_render(pdf, page_index, task, scale)
            except Exception as exc:
                last_err = exc
                base["attempts"].append({"scale": scale, "error": f"{type(exc).__name__}: {exc}"})
                if "expected 14 column boundaries" in str(exc):
                    # A different report layout (charts printed over Table 3,
                    # or a blank Table 3 page). Other render scales cannot
                    # recover the table, so mark it unavailable and move on.
                    last_err = RuntimeError(f"table_unavailable: {exc}")
                    break
                continue
            passes.append(res)
            bad = [m for m in METRIC_NAMES
                   if res["total_found"] and res["sums"][m] != _pick(res["total_cands"].get(m, {0: 0.0}))[0]]
            base["attempts"].append({
                "scale": scale, "n_rows": len(res["rows"]),
                "total_found": res["total_found"],
                "mismatched_metrics": bad, "name_issues": len(res["name_issues"]),
            })
            if res["total_found"] and not bad and not res["name_issues"]:
                break
        if not passes:
            raise last_err or ValueError("no OCR pass succeeded")

        merged = merge_passes(passes, task)
        base.update({
            "ok": True,
            "rows": merged["rows"],
            "total": merged["total"],
            "ocr_scale": ",".join(str(p["scale"]) for p in passes),
            "qa": {
                "n_states": len(merged["rows"]),
                "sums": merged["sums"],
                "targets": merged["targets"],
                "target_sources": merged["target_sources"],
                "sum_minus_target": merged["sum_minus_target"],
                "table1_mismatches": merged["table1_mismatches"],
                "table1_match": {
                    m: (task.get(TABLE1_KEY[m]) == merged["sums"][m])
                    for m in KEY_METRICS
                },
                "unresolved_metrics": merged["unresolved_metrics"],
                "name_issues": merged["name_issues"],
                "source_duplicates": merged["source_duplicates"],
                "repairs": merged["repairs"],
                "n_passes": len(passes),
                "seconds": round(time.time() - t0, 1),
                "clean": merged["clean"],
            },
        })
    except Exception as exc:
        base["error"] = f"{type(exc).__name__}: {exc}"
    return base


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _num(v):
    try:
        if pd.isna(v):
            return None
        return int(float(v))
    except Exception:
        return None


def load_tasks(only: list[str] | None, limit: int | None, year_min: int, year_max: int) -> list[dict]:
    raw = pd.read_csv(PARSED, dtype={"manifest_week": str, "manifest_date": str})
    ok = raw[(raw["status"] == "ok") & (pd.to_numeric(raw["epi_year"]) >= year_min)
             & (pd.to_numeric(raw["epi_year"]) <= year_max)].copy()
    ok["epi_year"] = ok["epi_year"].astype(int)
    ok["epi_week"] = ok["epi_week"].astype(int)
    ok = ok.sort_values(["epi_year", "epi_week"])
    tasks = []
    for _, r in ok.iterrows():
        if only and r["file"] not in only:
            continue
        task = {
            "file": r["file"], "epi_year": int(r["epi_year"]), "epi_week": int(r["epi_week"]),
            "pdf_url": r["pdf_url"],
        }
        for m in ["suspected", "confirmed", "probable", "deaths"]:
            task[f"current_{m}"] = _num(r[f"current_{m}"])
            task[f"cum_{m}"] = _num(r[f"cum_{m}"])
        tasks.append(task)
    if limit:
        tasks = tasks[:limit]
    return tasks


def load_done() -> set[str]:
    done = set()
    if OUT_JSONL.exists():
        with OUT_JSONL.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if rec.get("ok") and rec.get("qa", {}).get("clean"):
                    done.add(rec["file"])
                elif "table_unavailable" in (rec.get("error") or ""):
                    # Layout defect in the published PDF; retrying cannot help.
                    done.add(rec["file"])
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--retry-failed", action="store_true",
                    help="re-process reports that are not clean")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--year-min", type=int, default=2021)
    ap.add_argument("--year-max", type=int, default=2026)
    args = ap.parse_args()

    tasks = load_tasks(args.only, args.limit, args.year_min, args.year_max)
    done = set() if (args.retry_failed or args.no_resume) else load_done()
    todo = [t for t in tasks if t["file"] not in done]
    print(f"tasks: {len(tasks)} | already clean: {len(tasks) - len(todo)} | to process: {len(todo)}", flush=True)
    if not todo:
        return
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    completed = failed = 0
    with OUT_JSONL.open("a", encoding="utf-8") as out:
        if args.workers <= 1:
            for task in todo:
                rec = process_report(task)
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                completed += 1
                failed += 0 if rec.get("ok") else 1
                q = rec.get("qa", {})
                print(f"[{completed}/{len(todo)}] {rec['file']} ok={rec.get('ok')} clean={q.get('clean')} "
                      f"states={q.get('n_states')} passes={q.get('n_passes')} "
                      f"unresolved={q.get('unresolved_metrics')} names={q.get('name_issues')} "
                      f"t1={q.get('table1_mismatches')} sec={q.get('seconds')} err={rec.get('error')}",
                      flush=True)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(process_report, t): t for t in todo}
                for fut in as_completed(futures):
                    rec = fut.result()
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out.flush()
                    completed += 1
                    failed += 0 if rec.get("ok") else 1
                    q = rec.get("qa", {})
                    if (not q.get("clean")) or completed % 10 == 0:
                        print(f"[{completed}/{len(todo)}] {rec['file']} ok={rec.get('ok')} "
                              f"clean={q.get('clean')} states={q.get('n_states')} "
                              f"passes={q.get('n_passes')} unresolved={q.get('unresolved_metrics')} "
                              f"names={q.get('name_issues')} err={rec.get('error')} "
                              f"({time.time() - t0:.0f}s)", flush=True)
    print(f"finished {completed} reports, failed {failed}, elapsed {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
