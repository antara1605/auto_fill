from __future__ import annotations

import asyncio
import math
import re
import uuid
from pathlib import Path
from typing import Any

import cv2
import fitz
import numpy as np
from pydantic import BaseModel, Field

from app.llm import LLM, LLMUnavailableError
from app.models import FieldKind, FormField
from app.readers.common import OCRLine, PageContent
from app.readers.pdf_ocr import (
    IMAGE_EXTENSIONS,
    OCREngineProtocol,
    _extract_native_lines_and_tables,
    load_image_rgb,
    read_pdf,
)
from app.vocab import VOCAB, match_label_to_semantic_type, normalize_semantic_type

_SKIP_LABEL_KEYWORDS = (
    "signature",
    "sign here",
    "thumb impression",
    "official use",
    "for office use",
    "office use only",
    "stamp",
    "seal",
    "paste photo",
    "affix photo",
    "photograph",
    "passport size photo",
    "declaration",
    "हस्ताक्षर",
    "স্বাক্ষর",
)


class _SOMFieldSpec(BaseModel):
    box_index: int
    id: str = ""
    label: str
    semantic_type: str
    kind: FieldKind = "text"
    options: list[str] | None = None
    format: str | None = None
    max_len: int | None = None
    section: str | None = None
    skip: bool = False
    skip_reason: str | None = None


class _SOMResponse(BaseModel):
    fields: list[_SOMFieldSpec] = Field(default_factory=list)


class _CandidateBox(BaseModel):
    box_index: int
    bbox: list[float]  # [x0, y0, x1, y1] in image pixel coordinates
    candidate_kind: str  # "line" | "box" | "checkbox" | "comb"
    max_len: int | None = None


_SOM_SYSTEM_PROMPT = f"""You inspect a blank form image overlaid with numbered red candidate boxes ([1], [2], ...).
For EVERY numbered red box, identify the form field it represents using the nearby printed labels and OCR text.

Allowed semantic_type vocabulary:
{", ".join(VOCAB)}
If unknown, use "other:<snake_case_label>".

Rules:
- Choose kind from: text, date, checkbox, radio, dropdown, comb, signature, table_cell, textarea.
- Mark signature boxes, stamp/seal areas, photo boxes, "for office use only", and declaration blocks as skip=true with a short skip_reason (e.g. "signature", "office_use", "photo", "declaration", "stamp").
- For checkboxes or radio options, set options if clear from adjacent labels.
- Never invent values; only describe the blank field."""


def _bbox_iou(a: list[float], b: list[float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def _overlap_fraction(inner: list[float], text_box: list[float]) -> float:
    ix0 = max(inner[0], text_box[0])
    iy0 = max(inner[1], text_box[1])
    ix1 = min(inner[2], text_box[2])
    iy1 = min(inner[3], text_box[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area = max(1.0, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area


def find_nearest_label(
    box: list[float],
    lines: list[OCRLine],
    max_dist: float = 260.0,
) -> tuple[str, list[float]] | None:
    """Find the closest OCR/text line strictly to the left or above the target box."""
    if not lines:
        return None

    bx0, by0, bx1, by1 = box
    b_cy = (by0 + by1) * 0.5
    b_cx = (bx0 + bx1) * 0.5

    best_score = float("inf")
    best_line: OCRLine | None = None

    for line in lines:
        lx0, ly0, lx1, ly1 = line.bbox
        l_cy = (ly0 + ly1) * 0.5
        l_cx = (lx0 + lx1) * 0.5
        txt = line.text.strip()
        if not txt or set(txt) <= {"_", ".", "-", "|", " ", "□", "☐"}:
            continue

        # Candidate to the left in roughly the same horizontal band
        same_row = abs(l_cy - b_cy) <= max(18.0, (by1 - by0) * 0.9)
        if lx1 <= bx0 + 10.0 and same_row:
            dx = max(0.0, bx0 - lx1)
            dist = dx + abs(l_cy - b_cy) * 0.5
            if dist < best_score and dist <= max_dist:
                best_score = dist
                best_line = line
            continue

        # Candidate directly above with horizontal overlap or near alignment
        horiz_overlap = min(lx1, bx1) - max(lx0, bx0)
        near_horiz = horiz_overlap >= -25.0 or abs(l_cx - b_cx) <= 80.0
        if ly1 <= by0 + 8.0 and near_horiz:
            dy = max(0.0, by0 - ly1)
            if dy <= max(70.0, max_dist * 0.4):
                dist = dy * 1.4 + max(0.0, abs(lx0 - bx0) * 0.25)
                if dist < best_score:
                    best_score = dist
                    best_line = line

    if best_line is None:
        return None
    cleaned = best_line.text.strip().rstrip(":").strip()
    return (cleaned or best_line.text.strip()), best_line.bbox


def _check_skip_label(label: str) -> tuple[bool, str | None]:
    lower = label.lower()
    for kw in _SKIP_LABEL_KEYWORDS:
        if kw in lower:
            if "sign" in kw or "हस्ताक्षर" in kw or "স্বাক্ষর" in kw:
                return True, "signature"
            if "photo" in kw:
                return True, "photo"
            if "office" in kw:
                return True, "office_use"
            if "stamp" in kw or "seal" in kw:
                return True, "stamp"
            if "declaration" in kw:
                return True, "declaration"
            return True, kw
    return False, None


def _infer_kind_from_label(label: str, default_kind: FieldKind = "text") -> FieldKind:
    lower = label.lower()
    if any(k in lower for k in ("signature", "sign here", "हस्ताक्षर", "স্বাক্ষর")):
        return "signature"
    if any(k in lower for k in ("date of birth", "dob", "birth date", "date", "दिनांक", "তারিখ")):
        return "date"
    if any(k in lower for k in ("address", "remarks", "description", "comments", "notes")):
        return "textarea" if default_kind == "text" else default_kind
    return default_kind


def detect_candidate_blanks(
    rgb_image: np.ndarray,
    text_lines: list[OCRLine],
) -> list[_CandidateBox]:
    """Detect blank lines, empty rectangles, checkboxes, and comb boxes via OpenCV."""
    h_img, w_img = rgb_image.shape[:2]
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY) if rgb_image.ndim == 3 else rgb_image
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    text_boxes = [ln.bbox for ln in text_lines]
    raw_candidates: list[tuple[list[float], str, int | None]] = []

    # 1. Detect horizontal lines (morphological) -> input zone sits immediately above line
    horiz_len = max(25, w_img // 28)
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_len, 1))
    horiz_mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horiz_kernel)
    h_contours, _ = cv2.findContours(horiz_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in h_contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w >= 45 and h <= 12 and w < w_img * 0.92:
            box = [float(x), float(max(0, y - 24)), float(x + w), float(y + 2)]
            raw_candidates.append((box, "line", None))

    # 2. Detect boxes / table cells / checkboxes / comb cells via H+V line grid + contours
    vert_len = max(14, h_img // 60)
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vert_len))
    vert_mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vert_kernel)
    grid_mask = cv2.bitwise_or(horiz_mask, vert_mask)
    grid_mask = cv2.dilate(grid_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)

    contours, _ = cv2.findContours(grid_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    small_boxes: list[list[float]] = []
    rect_boxes: list[list[float]] = []

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 10 or h < 10:
            continue
        if w > w_img * 0.92 and h > h_img * 0.92:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if len(approx) < 4:
            continue
        box = [float(x), float(y), float(x + w), float(y + h)]
        aspect = w / float(h)
        if 10 <= w <= 42 and 10 <= h <= 44:
            small_boxes.append(box)
        elif w >= 35 and h >= 14 and (w * h) < (w_img * h_img * 0.45):
            rect_boxes.append(box)

    # 3. Cluster small equal adjacent boxes into comb fields (>=4 in a row)
    used_small: set[int] = set()
    small_sorted = sorted(enumerate(small_boxes), key=lambda item: ((item[1][1] + item[1][3]) * 0.5, item[1][0]))
    row_groups: list[list[tuple[int, list[float]]]] = []
    for idx, box in small_sorted:
        cy = (box[1] + box[3]) * 0.5
        if not row_groups:
            row_groups.append([(idx, box)])
            continue
        prev_cy = sum((b[1] + b[3]) * 0.5 for _, b in row_groups[-1]) / len(row_groups[-1])
        if abs(cy - prev_cy) <= 10.0:
            row_groups[-1].append((idx, box))
        else:
            row_groups.append([(idx, box)])

    for grp in row_groups:
        grp.sort(key=lambda item: item[1][0])
        run: list[tuple[int, list[float]]] = []
        for item in grp:
            if not run:
                run = [item]
                continue
            prev_box = run[-1][1]
            cur_box = item[1]
            gap = cur_box[0] - prev_box[2]
            pw = prev_box[2] - prev_box[0]
            cw = cur_box[2] - cur_box[0]
            ph = prev_box[3] - prev_box[1]
            ch = cur_box[3] - cur_box[1]
            if -4.0 <= gap <= 14.0 and abs(pw - cw) <= 10.0 and abs(ph - ch) <= 10.0:
                run.append(item)
            else:
                if len(run) >= 4:
                    _emit_comb_run(run, used_small, raw_candidates)
                run = [item]
        if len(run) >= 4:
            _emit_comb_run(run, used_small, raw_candidates)

    # Remaining standalone small near-square boxes -> checkboxes
    for idx, box in enumerate(small_boxes):
        if idx in used_small:
            continue
        bw = box[2] - box[0]
        bh = box[3] - box[1]
        if 0.7 <= (bw / max(1.0, bh)) <= 1.35 and bw <= 38 and bh <= 38:
            raw_candidates.append((box, "checkbox", None))

    # Larger rectangles (suppress if largely covered by comb or smaller boxes)
    for box in rect_boxes:
        raw_candidates.append((box, "box", None))

    # Filter out candidates overlapping text lines and deduplicate
    filtered: list[tuple[list[float], str, int | None]] = []
    for box, kind, max_len in raw_candidates:
        if any(_overlap_fraction(box, tbox) > 0.35 for tbox in text_boxes):
            continue
        if any(_bbox_iou(box, existing_box) > 0.55 for existing_box, _, _ in filtered):
            continue
        filtered.append((box, kind, max_len))

    # Sort top-to-bottom, left-to-right
    filtered.sort(key=lambda item: (round(item[0][1] / 12.0), item[0][0]))
    return [
        _CandidateBox(
            box_index=i,
            bbox=[round(c, 2) for c in box],
            candidate_kind=kind,
            max_len=max_len,
        )
        for i, (box, kind, max_len) in enumerate(filtered, start=1)
    ]


def _emit_comb_run(
    run: list[tuple[int, list[float]]],
    used_small: set[int],
    raw_candidates: list[tuple[list[float], str, int | None]],
) -> None:
    for idx, _ in run:
        used_small.add(idx)
    merged_box = [
        min(b[0] for _, b in run),
        min(b[1] for _, b in run),
        max(b[2] for _, b in run),
        max(b[3] for _, b in run),
    ]
    raw_candidates.append((merged_box, "comb", len(run)))


def draw_annotated_boxes(
    rgb_image: np.ndarray,
    boxes: list[tuple[str, list[float]]],
    color_rgb: tuple[int, int, int] = (220, 38, 38),
) -> bytes:
    """Draw labeled boxes onto an RGB image and return PNG bytes."""
    canvas = rgb_image.copy()
    for tag, bbox in boxes:
        x0, y0, x1, y1 = [int(round(c)) for c in bbox]
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color_rgb, 2)
        ty = max(14, y0 - 4)
        cv2.rectangle(canvas, (x0, max(0, ty - 14)), (x0 + max(24, len(tag) * 8 + 8), ty + 2), color_rgb, -1)
        cv2.putText(
            canvas,
            tag,
            (x0 + 3, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode annotated preview PNG")
    return encoded.tobytes()


def _extract_acroform_fields(
    page: fitz.Page,
    page_no: int,
    lines: list[OCRLine],
) -> list[FormField]:
    widgets = list(page.widgets() or [])
    if not widgets:
        return []

    radio_groups: dict[str, list[Any]] = {}
    fields: list[FormField] = []

    for w in widgets:
        wtype = int(getattr(w, "field_type", 0))
        if wtype == fitz.PDF_WIDGET_TYPE_RADIOBUTTON:
            key = str(w.field_name or f"radio_{len(radio_groups) + 1}")
            radio_groups.setdefault(key, []).append(w)
            continue

        rect = [round(float(c), 2) for c in (w.rect.x0, w.rect.y0, w.rect.x1, w.rect.y1)]
        nearest = find_nearest_label(rect, lines)
        acro_name = str(w.field_name or "")
        label = nearest[0] if nearest else _humanize_acro_name(acro_name)

        kind = _map_widget_kind(wtype, w, label)
        options = _normalize_widget_options(getattr(w, "choice_values", None))
        max_len = int(w.text_maxlen) if getattr(w, "text_maxlen", 0) and int(w.text_maxlen) > 0 else None
        sem_type, _ = match_label_to_semantic_type(label)
        skip, skip_reason = _check_skip_label(label)
        if kind == "signature":
            skip, skip_reason = True, "signature"
            sem_type = "doc.signature"

        fields.append(
            FormField(
                id=f"fld_p{page_no}_{len(fields) + 1}",
                label=label,
                semantic_type=sem_type,
                kind=kind,
                options=options,
                format="YYYY-MM-DD" if kind == "date" else None,
                max_len=max_len,
                section=None,
                skip=skip,
                skip_reason=skip_reason,
                location={"page": page_no, "bbox": rect, "acro_name": acro_name},
            )
        )

    for acro_name, group in radio_groups.items():
        opt_bboxes: dict[str, list[float]] = {}
        options: list[str] = []
        all_rects: list[list[float]] = []
        for idx, w in enumerate(group, start=1):
            rect = [round(float(c), 2) for c in (w.rect.x0, w.rect.y0, w.rect.x1, w.rect.y1)]
            all_rects.append(rect)
            opt_lbl = str(getattr(w, "button_caption", "") or "").strip()
            if not opt_lbl:
                nearest_opt = find_nearest_label(rect, lines, max_dist=100.0)
                opt_lbl = nearest_opt[0] if nearest_opt else f"Option {idx}"
            options.append(opt_lbl)
            opt_bboxes[opt_lbl] = rect

        union_box = [
            min(r[0] for r in all_rects),
            min(r[1] for r in all_rects),
            max(r[2] for r in all_rects),
            max(r[3] for r in all_rects),
        ]
        nearest_q = find_nearest_label(union_box, lines)
        q_label = nearest_q[0] if nearest_q else _humanize_acro_name(acro_name)
        sem_type, _ = match_label_to_semantic_type(q_label)
        fields.append(
            FormField(
                id=f"fld_p{page_no}_{len(fields) + 1}",
                label=q_label,
                semantic_type=sem_type,
                kind="radio",
                options=options,
                format=None,
                max_len=None,
                section=None,
                skip=False,
                skip_reason=None,
                location={
                    "page": page_no,
                    "bbox": union_box,
                    "acro_name": acro_name,
                    "option_bboxes": opt_bboxes,
                },
            )
        )

    return fields


def _map_widget_kind(wtype: int, widget: Any, label: str) -> FieldKind:
    if wtype == fitz.PDF_WIDGET_TYPE_CHECKBOX:
        return "checkbox"
    if wtype == fitz.PDF_WIDGET_TYPE_RADIOBUTTON:
        return "radio"
    if wtype in (fitz.PDF_WIDGET_TYPE_COMBOBOX, fitz.PDF_WIDGET_TYPE_LISTBOX):
        return "dropdown"
    if wtype == fitz.PDF_WIDGET_TYPE_SIGNATURE:
        return "signature"
    flags = int(getattr(widget, "field_flags", 0) or 0)
    if flags & (1 << 24):  # PDF_TX_FIELD_IS_COMB
        return "comb"
    if flags & (1 << 12):  # Multiline
        return "textarea"
    return _infer_kind_from_label(label, default_kind="text")


def _normalize_widget_options(raw_opts: Any) -> list[str] | None:
    if not raw_opts:
        return None
    out: list[str] = []
    for item in raw_opts:
        if isinstance(item, (list, tuple)) and item:
            out.append(str(item[-1]).strip())
        else:
            out.append(str(item).strip())
    return [o for o in out if o] or None


def _humanize_acro_name(name: str) -> str:
    cleaned = re.sub(r"[_\-.]+", " ", name).strip()
    return cleaned.title() if cleaned else "Unnamed Field"


def _label_distance_ok(label: str, box: list[float], lines: list[OCRLine], max_dist: float = 240.0) -> bool:
    """Sanity-check that a model-proposed label actually appears near the target box."""
    if not lines or not label:
        return True
    lbl_low = label.lower().strip()
    matched = [ln for ln in lines if lbl_low in ln.text.lower() or ln.text.lower().rstrip(":") in lbl_low]
    if not matched:
        return True
    bx = (box[0] + box[2]) * 0.5
    by = (box[1] + box[3]) * 0.5
    min_d = min(
        math.hypot(((ln.bbox[0] + ln.bbox[2]) * 0.5) - bx, ((ln.bbox[1] + ln.bbox[3]) * 0.5) - by)
        for ln in matched
    )
    return min_d <= max_dist


def _analyze_flat_page(
    rgb_img: np.ndarray,
    page_no: int,
    lines_px: list[OCRLine],
    scale_to_pdf_x: float,
    scale_to_pdf_y: float,
    llm: LLM | None,
    logs_dir: Path | None,
) -> tuple[list[FormField], bytes]:
    candidates = detect_candidate_blanks(rgb_img, lines_px)
    som_png = draw_annotated_boxes(
        rgb_img,
        [(f"[{c.box_index}]", c.bbox) for c in candidates],
        color_rgb=(220, 38, 38),
    )
    if logs_dir is not None:
        logs_dir.mkdir(parents=True, exist_ok=True)
        (logs_dir / f"form_som_page_{page_no}.png").write_bytes(som_png)

    specs_by_idx: dict[int, _SOMFieldSpec] = {}
    if llm is not None and candidates:
        try:
            ocr_summary = "\n".join(
                f"- {ln.text} (bbox={ln.bbox})" for ln in lines_px[:120]
            )
            box_summary = "\n".join(
                f"- Box [{c.box_index}]: bbox={c.bbox}, detector_kind={c.candidate_kind}, max_len={c.max_len}"
                for c in candidates
            )
            resp = llm.vision_json(
                system=_SOM_SYSTEM_PROMPT,
                user=(
                    f"Page {page_no} candidate boxes:\n{box_summary}\n\n"
                    f"OCR lines:\n{ocr_summary}"
                ),
                images=[som_png],
                schema=_SOMResponse,
            )
            for item in resp.fields:
                specs_by_idx[item.box_index] = item
        except LLMUnavailableError:
            pass

    raw_fields: list[FormField] = []
    for cand in candidates:
        spec = specs_by_idx.get(cand.box_index)
        nearest = find_nearest_label(cand.bbox, lines_px)
        fallback_label = nearest[0] if nearest else f"Field {cand.box_index}"

        if spec is not None and spec.label.strip():
            label = spec.label.strip()
            if not _label_distance_ok(label, cand.bbox, lines_px) and nearest is not None:
                label = nearest[0]
        else:
            label = fallback_label

        kind: FieldKind
        if spec is not None:
            kind = spec.kind
        elif cand.candidate_kind == "checkbox":
            kind = "checkbox"
        elif cand.candidate_kind == "comb":
            kind = "comb"
        else:
            kind = _infer_kind_from_label(label, default_kind="text")

        sem_type = (
            normalize_semantic_type(spec.semantic_type, label)
            if spec is not None
            else match_label_to_semantic_type(label)[0]
        )

        skip = spec.skip if spec is not None else False
        skip_reason = spec.skip_reason if spec is not None else None
        kw_skip, kw_reason = _check_skip_label(label)
        if kw_skip and not skip:
            skip, skip_reason = True, kw_reason
        if kind == "signature":
            skip, skip_reason = True, skip_reason or "signature"
            sem_type = "doc.signature"

        pdf_bbox = [
            round(cand.bbox[0] * scale_to_pdf_x, 2),
            round(cand.bbox[1] * scale_to_pdf_y, 2),
            round(cand.bbox[2] * scale_to_pdf_x, 2),
            round(cand.bbox[3] * scale_to_pdf_y, 2),
        ]
        raw_fields.append(
            FormField(
                id=spec.id if (spec and spec.id) else f"fld_p{page_no}_{cand.box_index}",
                label=label,
                semantic_type=sem_type,
                kind=kind,
                options=spec.options if spec else None,
                format=spec.format if spec else ("YYYY-MM-DD" if kind == "date" else None),
                max_len=(spec.max_len if (spec and spec.max_len) else cand.max_len),
                section=spec.section if spec else None,
                skip=skip,
                skip_reason=skip_reason,
                location={"page": page_no, "bbox": pdf_bbox},
            )
        )

    grouped = _group_choice_fields(raw_fields)
    preview_png = draw_annotated_boxes(
        rgb_img,
        [
            (
                f"{f.id}:{f.kind}",
                [
                    f.location["bbox"][0] / scale_to_pdf_x,
                    f.location["bbox"][1] / scale_to_pdf_y,
                    f.location["bbox"][2] / scale_to_pdf_x,
                    f.location["bbox"][3] / scale_to_pdf_y,
                ],
            )
            for f in grouped
        ],
        color_rgb=(37, 99, 235),
    )
    if logs_dir is not None:
        (logs_dir / f"form_preview_page_{page_no}.png").write_bytes(preview_png)

    return grouped, preview_png


def _group_choice_fields(fields: list[FormField]) -> list[FormField]:
    """Group adjacent checkbox/radio fields belonging to the same question into one field."""
    non_choice = [f for f in fields if f.kind not in {"checkbox", "radio"}]
    choices = [f for f in fields if f.kind in {"checkbox", "radio"}]
    if len(choices) <= 1:
        return fields

    # Group by (same section/prefix or close vertical row <= 18pt)
    grouped_choices: list[FormField] = []
    buckets: list[list[FormField]] = []
    for fld in choices:
        bbox = fld.location["bbox"]
        cy = (bbox[1] + bbox[3]) * 0.5
        placed = False
        for bucket in buckets:
            b_box = bucket[0].location["bbox"]
            b_cy = (b_box[1] + b_box[3]) * 0.5
            same_row = abs(cy - b_cy) <= 18.0
            same_sem = fld.semantic_type == bucket[0].semantic_type and fld.semantic_type in {
                "person.gender",
                "person.marital_status",
            }
            if same_row or same_sem:
                bucket.append(fld)
                placed = True
                break
        if not placed:
            buckets.append([fld])

    for bucket in buckets:
        if len(bucket) == 1:
            grouped_choices.append(bucket[0])
            continue
        opt_bboxes: dict[str, list[float]] = {}
        options: list[str] = []
        for idx, item in enumerate(bucket, start=1):
            opt_name = item.label.strip() or f"Option {idx}"
            options.append(opt_name)
            opt_bboxes[opt_name] = item.location["bbox"]
        all_boxes = [item.location["bbox"] for item in bucket]
        union_box = [
            min(b[0] for b in all_boxes),
            min(b[1] for b in all_boxes),
            max(b[2] for b in all_boxes),
            max(b[3] for b in all_boxes),
        ]
        first = bucket[0]
        grouped_choices.append(
            first.model_copy(
                update={
                    "options": options,
                    "location": {
                        "page": first.location["page"],
                        "bbox": union_box,
                        "option_bboxes": opt_bboxes,
                    },
                }
            )
        )

    combined = non_choice + grouped_choices
    combined.sort(key=lambda f: (f.location.get("page", 1), f.location["bbox"][1], f.location["bbox"][0]))
    return combined


def _process_single_pdf_page(
    pdf_path: Path,
    page_no: int,
    page_content: PageContent,
    llm: LLM | None,
    logs_dir: Path | None,
    dpi: int = 200,
) -> list[FormField]:
    with fitz.open(pdf_path) as doc:
        page = doc[page_no - 1]
        zoom = dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        scale_x = page.rect.width / float(pix.width)
        scale_y = page.rect.height / float(pix.height)

        acro_fields = _extract_acroform_fields(page, page_no, page_content.lines)
        if acro_fields:
            if logs_dir is not None:
                logs_dir.mkdir(parents=True, exist_ok=True)
                preview_png = draw_annotated_boxes(
                    rgb,
                    [
                        (
                            f"{f.id}:{f.kind}",
                            [
                                f.location["bbox"][0] / scale_x,
                                f.location["bbox"][1] / scale_y,
                                f.location["bbox"][2] / scale_x,
                                f.location["bbox"][3] / scale_y,
                            ],
                        )
                        for f in acro_fields
                    ],
                    color_rgb=(22, 163, 74),
                )
                (logs_dir / f"form_preview_page_{page_no}.png").write_bytes(preview_png)
            return acro_fields

    # Flat page -> convert PDF-point OCRLine bboxes to 200-DPI pixel coords for detector
    lines_px = [
        OCRLine(
            text=ln.text,
            bbox=[
                ln.bbox[0] / scale_x,
                ln.bbox[1] / scale_y,
                ln.bbox[2] / scale_x,
                ln.bbox[3] / scale_y,
            ],
            conf=ln.conf,
        )
        for ln in page_content.lines
    ]
    flat_fields, _ = _analyze_flat_page(
        rgb_img=rgb,
        page_no=page_no,
        lines_px=lines_px,
        scale_to_pdf_x=scale_x,
        scale_to_pdf_y=scale_y,
        llm=llm,
        logs_dir=logs_dir,
    )
    return flat_fields


async def analyze_pdf_form_async(
    path: Path,
    llm: LLM | None = None,
    ocr_engine: OCREngineProtocol | None = None,
    logs_dir: Path | None = None,
    dpi: int = 200,
    max_concurrency: int = 4,
) -> list[FormField]:
    """Analyze a fillable/flat PDF or image form; pages beyond 1 run in parallel."""
    ext = path.suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        pages = read_pdf(path, ocr_engine=ocr_engine)
        rgb = load_image_rgb(path)
        fields, _ = _analyze_flat_page(
            rgb_img=rgb,
            page_no=1,
            lines_px=pages[0].lines,
            scale_to_pdf_x=1.0,
            scale_to_pdf_y=1.0,
            llm=llm,
            logs_dir=logs_dir,
        )
        return fields

    with fitz.open(path) as doc:
        if doc.is_encrypted or doc.needs_pass:
            raise ValueError("PDF is password-protected; please unlock it before uploading.")
        page_count = len(doc)
        has_any_widgets = any(bool(list(pg.widgets() or [])) for pg in doc)

    if has_any_widgets:
        # Fast path for AcroForm PDFs: extract native PyMuPDF words/lines without running heavy OCR
        widget_pages: list[PageContent] = []
        with fitz.open(path) as doc:
            for p_no, pg in enumerate(doc, start=1):
                native_lines, native_tables = _extract_native_lines_and_tables(pg)
                widget_pages.append(
                    PageContent(page_no=p_no, image_path=None, lines=native_lines, tables=native_tables, layout_text="")
                )
        pages = widget_pages
    else:
        pages = read_pdf(path, ocr_engine=ocr_engine, dpi=dpi)

    if not pages:
        return []

    first_fields = _process_single_pdf_page(path, 1, pages[0], llm, logs_dir, dpi=dpi)
    if len(pages) == 1:
        return first_fields

    sem = asyncio.Semaphore(max_concurrency)

    async def _run_page(pg_content: PageContent) -> list[FormField]:
        async with sem:
            return await asyncio.to_thread(
                _process_single_pdf_page,
                path,
                pg_content.page_no,
                pg_content,
                llm,
                logs_dir,
                dpi,
            )

    rest_results = await asyncio.gather(*(_run_page(p) for p in pages[1:]))
    all_fields = list(first_fields)
    for page_fields in rest_results:
        all_fields.extend(page_fields)
    return all_fields


def analyze_pdf_form(
    path: Path,
    llm: LLM | None = None,
    ocr_engine: OCREngineProtocol | None = None,
    logs_dir: Path | None = None,
    dpi: int = 200,
    max_concurrency: int = 4,
) -> list[FormField]:
    """Synchronous entry point for PDF/image form field discovery."""
    coro = analyze_pdf_form_async(
        path=path,
        llm=llm,
        ocr_engine=ocr_engine,
        logs_dir=logs_dir,
        dpi=dpi,
        max_concurrency=max_concurrency,
    )
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    # Already inside an active event loop (e.g., FastAPI async handler or pytest-asyncio)
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()
