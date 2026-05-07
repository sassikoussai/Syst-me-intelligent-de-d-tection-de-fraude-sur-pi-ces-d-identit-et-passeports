"""
OCR date extraction and expiry comparison utilities.

Pipeline:
1) Run OCR only on relevant text regions (from YOLO class 1 boxes).
2) Normalize OCR text (spaces/separators/common OCR confusions).
3) Extract date-like strings with multiple patterns.
4) Parse dates with multiple formats.
5) Compare parsed dates with today's date.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR


_OCR_ENGINE: Optional[RapidOCR] = None


def _get_ocr_engine() -> RapidOCR:
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def _clip_box(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> Tuple[int, int, int, int]:
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(0, min(w - 1, x2))
    y2 = max(0, min(h - 1, y2))
    if x2 <= x1:
        x2 = min(w - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(h - 1, y1 + 1)
    return x1, y1, x2, y2


def _normalize_text(raw: str) -> str:
    text = raw.upper().strip()
    text = text.replace("O", "0").replace("I", "1").replace("L", "1")
    text = text.replace("_", "/").replace("\\", "/")
    text = re.sub(r"\s+", " ", text)
    return text


def _extract_date_candidates(text: str) -> List[str]:
    patterns = [
        r"\b\d{1,2}[\/\-. ]\d{1,2}[\/\-. ]\d{2,4}\b",          # dd/mm/yyyy or dd-mm-yy
        r"\b\d{4}[\/\-. ]\d{1,2}[\/\-. ]\d{1,2}\b",            # yyyy-mm-dd
        r"\b\d{1,2}\s+[A-Z]{3,9}\s+\d{2,4}\b",                 # 16 SEP 2030
        r"\b\d{8}\b",                                           # 16092030
    ]
    out: List[str] = []
    for pat in patterns:
        out.extend(re.findall(pat, text))
    # Preserve order and unique values.
    seen = set()
    uniq = []
    for c in out:
        c2 = c.strip()
        if c2 not in seen:
            seen.add(c2)
            uniq.append(c2)
    return uniq


def _parse_date(candidate: str) -> Optional[date]:
    c = candidate.strip().upper()
    c = re.sub(r"[.\- ]", "/", c)

    # For compact 8-digit strings, try ddmmyyyy then yyyymmdd.
    if re.fullmatch(r"\d{8}", c):
        for fmt in ("%d%m%Y", "%Y%m%d"):
            try:
                return datetime.strptime(c, fmt).date()
            except ValueError:
                pass
        return None

    fmts = [
        "%d/%m/%Y", "%d/%m/%y",
        "%m/%d/%Y", "%m/%d/%y",
        "%Y/%m/%d",
        "%d/%b/%Y", "%d/%b/%y",
        "%d/%B/%Y", "%d/%B/%y",
    ]
    for fmt in fmts:
        try:
            return datetime.strptime(c, fmt).date()
        except ValueError:
            continue
    return None


def _line_has_any_keyword(line: str, keywords: List[str]) -> bool:
    u = line.upper()
    return any(k in u for k in keywords)


def analyze_expiry_from_image(
    image_rgb: np.ndarray,
    detections: List[Dict],
) -> Dict:
    """
    Run OCR on text regions and compare found dates with today's date.

    Returns:
      {
        "status": "expired" | "valid" | "unclear",
        "found_dates": [raw candidates],
        "parsed_dates": [ISO strings],
        "message": str
      }
    """
    h, w = image_rgb.shape[:2]

    # Use text manipulation boxes first (class_id == 1), expanded slightly.
    text_boxes = [d["location"] for d in detections if d.get("class_id") == 1]
    rois: List[np.ndarray] = []
    if text_boxes:
        for x1, y1, x2, y2 in text_boxes:
            pad_x = int((x2 - x1) * 0.08)
            pad_y = int((y2 - y1) * 0.20)
            xx1, yy1, xx2, yy2 = _clip_box(x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y, w, h)
            rois.append(image_rgb[yy1:yy2, xx1:xx2])
    else:
        # Fallback to full image if no text boxes found.
        rois.append(image_rgb)

    ocr = _get_ocr_engine()
    all_text_lines: List[str] = []
    for roi in rois:
        if roi.size == 0:
            continue
        # RapidOCR expects BGR or RGB ndarray; both generally work.
        # Convert to BGR for consistency.
        roi_bgr = cv2.cvtColor(roi, cv2.COLOR_RGB2BGR)
        result, _ = ocr(roi_bgr)
        if not result:
            continue
        for item in result:
            # Output format: [box, text, score]
            if len(item) >= 2:
                all_text_lines.append(str(item[1]))

    normalized_lines = [_normalize_text(t) for t in all_text_lines if t.strip()]
    merged_text = "\n".join(normalized_lines)

    found_dates = _extract_date_candidates(merged_text)
    parsed = [_parse_date(c) for c in found_dates]
    valid_dates = [d for d in parsed if d is not None]

    if not found_dates:
        return {
            "status": "unclear",
            "found_dates": [],
            "parsed_dates": [],
            "message": "No date text found by OCR.",
        }

    if not valid_dates:
        return {
            "status": "unclear",
            "found_dates": found_dates,
            "parsed_dates": [],
            "message": "Date-like text found, but parsing failed.",
        }

    today = date.today()

    # Semantic keyword sets for common document fields.
    dob_keywords = [
        "DOB", "DATE OF BIRTH", "BIRTH", "DOGUM", "NAISSANCE", "NACIMIENTO",
        "DATA DE NASCIMENTO", "GEBURT", "FECHA DE NACIMIENTO",
    ]
    expiry_keywords = [
        "VALID UNTIL", "EXPIRY", "EXP", "EXPIRES", "DOE", "DATE OF EXPIRY",
        "SON GECERLILIK", "VALIDE JUSQU", "CADUCIDAD", "VALIDEZ",
    ]
    issue_keywords = [
        "ISSUE", "DOI", "DATE OF ISSUE", "DELIVRANCE", "EMISSION",
    ]

    dob_dates: List[date] = []
    expiry_dates: List[date] = []
    issue_dates: List[date] = []

    for line in normalized_lines:
        cands = _extract_date_candidates(line)
        parsed_line = [_parse_date(c) for c in cands]
        parsed_line = [d for d in parsed_line if d is not None]
        if not parsed_line:
            continue
        if _line_has_any_keyword(line, dob_keywords):
            dob_dates.extend(parsed_line)
        if _line_has_any_keyword(line, expiry_keywords):
            expiry_dates.extend(parsed_line)
        if _line_has_any_keyword(line, issue_keywords):
            issue_dates.extend(parsed_line)

    problems: List[str] = []
    # Rule 1: DOB must be in the past.
    if dob_dates and any(d > today for d in dob_dates):
        problems.append("Birth date appears in the future.")
    # Rule 2: Expiry should be in the future.
    if expiry_dates and any(d < today for d in expiry_dates):
        problems.append("Expiry date appears already expired.")
    # Rule 3: Issue date should not be in the future.
    if issue_dates and any(d > today for d in issue_dates):
        problems.append("Issue date appears in the future.")

    # Fallback heuristic when OCR misses DOB/expiry labels:
    # If we have multiple dates and the earliest one is still in the future,
    # this is likely inconsistent for identity documents (DOB should be past).
    if not problems and not dob_dates and len(valid_dates) >= 2:
        earliest = min(valid_dates)
        if earliest > today:
            problems.append("Earliest detected date is in the future (possible DOB inconsistency).")

    if problems:
        status = "suspicious"
        message = " ; ".join(problems)
    else:
        # Fallback generic behavior when field semantics are unknown:
        # if every parsed date is in the past, likely expired; otherwise valid.
        if valid_dates and all(d < today for d in valid_dates):
            status = "expired"
            message = "All parsed dates are in the past."
        else:
            status = "valid"
            message = "Parsed date(s) are temporally coherent."

    return {
        "status": status,
        "found_dates": found_dates,
        "parsed_dates": [d.isoformat() for d in valid_dates],
        "dob_dates": [d.isoformat() for d in dob_dates],
        "expiry_dates": [d.isoformat() for d in expiry_dates],
        "issue_dates": [d.isoformat() for d in issue_dates],
        "message": message,
    }
