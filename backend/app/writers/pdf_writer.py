from __future__ import annotations

import io
from pathlib import Path

import fitz
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader, PdfWriter
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen import canvas

from app.models import FormField, Mapping
from app.readers.pdf_ocr import IMAGE_EXTENSIONS

_TRUTHY = {"true", "yes", "y", "1", "checked", "on", "हाँ", "হ্যাঁ"}


def _is_truthy(val: str | None) -> bool:
    return bool(val and val.strip().lower() in _TRUTHY)


def _fit_font_size(text: str, max_width: float, max_height: float, font_name: str = "Helvetica") -> float:
    start = min(11.0, max(6.0, max_height * 0.65))
    size = start
    while size > 6.0:
        if pdfmetrics.stringWidth(text, font_name, size) <= max_width:
            return size
        size -= 0.5
    return 6.0


def _wrap_text(text: str, max_width: float, font_name: str, font_size: float) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    cur = words[0]
    for word in words[1:]:
        cand = f"{cur} {word}"
        if pdfmetrics.stringWidth(cand, font_name, font_size) <= max_width:
            cur = cand
        else:
            lines.append(cur)
            cur = word
    lines.append(cur)
    return lines


def _write_acroform(
    form_path: Path,
    fields: list[FormField],
    map_by_id: dict[str, Mapping],
    out_path: Path,
) -> Path:
    by_acro: dict[str, tuple[FormField, Mapping]] = {}
    for fld in fields:
        if fld.skip:
            continue
        m = map_by_id.get(fld.id)
        if m is None or m.status == "skipped" or m.value is None or not str(m.value).strip():
            continue
        acro = fld.location.get("acro_name")
        if acro:
            by_acro[str(acro)] = (fld, m)

    doc = fitz.open(form_path)
    try:
        for page in doc:
            for widget in page.widgets() or []:
                wname = str(widget.field_name or "")
                if wname not in by_acro:
                    continue
                fld, mapping = by_acro[wname]
                val = str(mapping.value).strip()
                wtype = int(widget.field_type)

                if wtype == fitz.PDF_WIDGET_TYPE_CHECKBOX:
                    on_val = widget.on_state() or "Yes"
                    if _is_truthy(val) or (fld.options and val in fld.options):
                        widget.field_value = on_val
                    else:
                        widget.field_value = "Off"
                elif wtype == fitz.PDF_WIDGET_TYPE_RADIOBUTTON:
                    caption = str(getattr(widget, "button_caption", "") or "").strip()
                    on_val = widget.on_state() or caption or val
                    if caption and caption.lower() == val.lower():
                        widget.field_value = on_val
                    elif str(on_val).lower() == val.lower():
                        widget.field_value = on_val
                    else:
                        widget.field_value = "Off"
                else:
                    widget.field_value = val

                widget.update()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        doc.save(out_path)
    finally:
        doc.close()
    return out_path


def _write_image_form(
    img_path: Path,
    fields: list[FormField],
    map_by_id: dict[str, Mapping],
    out_path: Path,
) -> Path:
    img = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    for fld in fields:
        if fld.skip:
            continue
        m = map_by_id.get(fld.id)
        if m is None or m.status == "skipped" or m.value is None or not str(m.value).strip():
            continue
        val = str(m.value).strip()
        bbox = fld.location.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue

        if fld.kind in {"checkbox", "radio"}:
            opt_boxes = fld.location.get("option_bboxes") or {}
            target_box = opt_boxes.get(val) or (bbox if _is_truthy(val) or fld.options is None else None)
            if target_box:
                cx = (target_box[0] + target_box[2]) * 0.5
                cy = (target_box[1] + target_box[3]) * 0.5
                draw.text((cx - 3, cy - 5), "X", fill=(15, 23, 42), font=font)
        elif fld.kind == "comb":
            n_boxes = fld.max_len or len(val)
            if n_boxes > 0:
                step = (bbox[2] - bbox[0]) / float(n_boxes)
                cy = (bbox[1] + bbox[3]) * 0.5 - 5
                for idx, ch in enumerate(val[:n_boxes]):
                    cx = bbox[0] + step * (idx + 0.5) - 3
                    draw.text((cx, cy), ch, fill=(15, 23, 42), font=font)
        else:
            draw.text((bbox[0] + 3, bbox[1] + 2), val, fill=(15, 23, 42), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def _draw_flat_pdf_overlay(
    page_width: float,
    page_height: float,
    page_fields: list[FormField],
    map_by_id: dict[str, Mapping],
) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(page_width, page_height))
    c.setFillColorRGB(0.06, 0.09, 0.16)

    for fld in page_fields:
        if fld.skip:
            continue
        m = map_by_id.get(fld.id)
        if m is None or m.status == "skipped" or m.value is None or not str(m.value).strip():
            continue
        val = str(m.value).strip()
        bbox = fld.location.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue

        x0, y0, x1, y1 = [float(v) for v in bbox]
        box_w = max(8.0, x1 - x0)
        box_h = max(8.0, y1 - y0)

        if fld.kind in {"checkbox", "radio"}:
            opt_boxes = fld.location.get("option_bboxes") or {}
            chosen_box = None
            for opt_key, opt_rect in opt_boxes.items():
                if opt_key.strip().lower() == val.lower():
                    chosen_box = opt_rect
                    break
            if chosen_box is None and (not fld.options or _is_truthy(val)):
                chosen_box = bbox
            if chosen_box is not None:
                cx0, cy0, cx1, cy1 = [float(v) for v in chosen_box]
                ch = max(8.0, cy1 - cy0)
                fsize = min(11.0, max(7.0, ch * 0.7))
                c.setFont("Helvetica-Bold", fsize)
                cx = (cx0 + cx1) * 0.5
                rl_cy = page_height - ((cy0 + cy1) * 0.5) - fsize * 0.35
                c.drawCentredString(cx, rl_cy, "X")
            continue

        if fld.kind == "comb":
            n_boxes = fld.max_len or len(val)
            if n_boxes <= 0:
                continue
            step = box_w / float(n_boxes)
            fsize = min(11.0, max(6.0, min(step * 0.75, box_h * 0.65)))
            c.setFont("Helvetica", fsize)
            rl_y = page_height - y1 + max(2.0, (box_h - fsize) * 0.35)
            for idx, ch in enumerate(val[:n_boxes]):
                cx = x0 + step * (idx + 0.5)
                c.drawCentredString(cx, rl_y, ch)
            continue

        pad_x = 3.0
        avail_w = max(10.0, box_w - 2.0 * pad_x)
        fsize = _fit_font_size(val, avail_w, box_h, font_name="Helvetica")
        c.setFont("Helvetica", fsize)

        if fld.kind == "textarea" or (
            pdfmetrics.stringWidth(val, "Helvetica", fsize) > avail_w and box_h >= 22.0
        ):
            lines = _wrap_text(val, avail_w, "Helvetica", fsize)
            line_h = fsize * 1.2
            top_y = page_height - y0 - fsize - 2.0
            for idx, ln in enumerate(lines):
                ly = top_y - idx * line_h
                if ly < page_height - y1:
                    break
                c.drawString(x0 + pad_x, ly, ln)
        else:
            rl_y = page_height - y1 + max(2.0, (box_h - fsize) * 0.35)
            c.drawString(x0 + pad_x, rl_y, val)

    c.showPage()
    c.save()
    return buf.getvalue()


def write_pdf(
    form_path: Path,
    fields: list[FormField],
    mappings: list[Mapping],
    out_path: Path,
) -> Path:
    """Fill an AcroForm PDF, flat/scanned PDF, or image form and save to out_path."""
    if not form_path.is_file():
        raise FileNotFoundError(f"Form file not found: {form_path}")

    map_by_id = {m.field_id: m for m in mappings}

    if form_path.suffix.lower() in IMAGE_EXTENSIONS:
        return _write_image_form(form_path, fields, map_by_id, out_path)

    with fitz.open(form_path) as doc:
        has_acro = any(bool(list(pg.widgets() or [])) for pg in doc) and any(
            fld.location.get("acro_name") for fld in fields
        )
        page_sizes = [(float(pg.rect.width), float(pg.rect.height)) for pg in doc]

    if has_acro:
        return _write_acroform(form_path, fields, map_by_id, out_path)

    # Flat PDF: build ReportLab overlay per page and merge with pypdf
    writer = PdfWriter(clone_from=str(form_path))
    fields_by_page: dict[int, list[FormField]] = {}
    for fld in fields:
        pg_no = int(fld.location.get("page", 1))
        fields_by_page.setdefault(pg_no, []).append(fld)

    for idx, base_page in enumerate(writer.pages, start=1):
        w, h = page_sizes[idx - 1] if idx - 1 < len(page_sizes) else (
            float(base_page.mediabox.width),
            float(base_page.mediabox.height),
        )
        pg_fields = fields_by_page.get(idx, [])
        if pg_fields:
            overlay_bytes = _draw_flat_pdf_overlay(w, h, pg_fields, map_by_id)
            overlay_reader = PdfReader(io.BytesIO(overlay_bytes))
            base_page.merge_page(overlay_reader.pages[0])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        writer.write(fh)
    return out_path
