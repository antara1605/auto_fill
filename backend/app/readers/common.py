from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from app.config import get_settings


class OCRLine(BaseModel):
    """Single text line with bounding box [x0, y0, x1, y1] and confidence."""

    text: str
    bbox: list[float]
    conf: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("bbox")
    @classmethod
    def _check_bbox(cls, v: list[float]) -> list[float]:
        if len(v) != 4:
            raise ValueError("bbox must have 4 coordinates [x0, y0, x1, y1]")
        return [round(float(x), 2) for x in v]


class OCRTable(BaseModel):
    """Detected table with optional bounding box and 2D cell grid."""

    bbox: list[float] | None = None
    cells: list[list[str]] = Field(default_factory=list)


class PageContent(BaseModel):
    """Normalized page representation returned by PDF/image and DOCX readers."""

    page_no: int
    image_path: str | None = None
    lines: list[OCRLine] = Field(default_factory=list)
    tables: list[OCRTable] = Field(default_factory=list)
    layout_text: str = ""


class CellMeta(BaseModel):
    """Spreadsheet cell metadata preserving ref, type flags, and raw text."""

    ref: str
    value: str
    raw_type: str
    is_date_serial: bool = False
    is_number_as_text: bool = False


class SheetContent(BaseModel):
    """Normalized worksheet representation returned by XLSX reader."""

    sheet_name: str
    hidden: bool = False
    used_range: str | None = None
    rows: list[list[str]] = Field(default_factory=list)
    cells: list[CellMeta] = Field(default_factory=list)
    layout_text: str = ""


class LibreOfficeNotFoundError(RuntimeError):
    """Raised when soffice is needed for conversion but not installed."""


def format_markdown_table(cells: list[list[str]]) -> str:
    """Render a 2D cell matrix as a GitHub-flavored markdown table."""
    if not cells:
        return ""
    col_count = max(len(row) for row in cells)
    if col_count == 0:
        return ""

    normalized: list[list[str]] = []
    for row in cells:
        padded = [str(c).replace("\n", " ").replace("|", "\\|").strip() for c in row]
        padded.extend([""] * (col_count - len(padded)))
        normalized.append(padded)

    header = "| " + " | ".join(normalized[0]) + " |"
    separator = "| " + " | ".join("---" for _ in range(col_count)) + " |"
    body = ["| " + " | ".join(row) + " |" for row in normalized[1:]]
    return "\n".join([header, separator, *body])


def group_lines_reading_order(lines: list[OCRLine], y_tol: float | None = None) -> list[str]:
    """Group lines top-to-bottom, left-to-right, merging same-row lines with ' | '."""
    if not lines:
        return []

    heights = [max(1.0, line.bbox[3] - line.bbox[1]) for line in lines]
    median_h = sorted(heights)[len(heights) // 2]
    tol = y_tol if y_tol is not None else max(6.0, median_h * 0.55)

    sorted_lines = sorted(lines, key=lambda ln: ((ln.bbox[1] + ln.bbox[3]) * 0.5, ln.bbox[0]))
    rows: list[list[OCRLine]] = []
    row_centers: list[float] = []

    for line in sorted_lines:
        cy = (line.bbox[1] + line.bbox[3]) * 0.5
        if not rows or abs(cy - row_centers[-1]) > tol:
            rows.append([line])
            row_centers.append(cy)
        else:
            rows[-1].append(line)
            row_centers[-1] = sum((item.bbox[1] + item.bbox[3]) * 0.5 for item in rows[-1]) / len(rows[-1])

    merged_rows: list[str] = []
    for row in rows:
        row.sort(key=lambda ln: ln.bbox[0])
        merged_rows.append(" | ".join(ln.text.strip() for ln in row if ln.text.strip()))
    return [r for r in merged_rows if r]


def _bbox_inside(inner: list[float], outer: list[float], margin: float = 4.0) -> bool:
    cx = (inner[0] + inner[2]) * 0.5
    cy = (inner[1] + inner[3]) * 0.5
    return (outer[0] - margin) <= cx <= (outer[2] + margin) and (outer[1] - margin) <= cy <= (outer[3] + margin)


def build_layout_text(lines: list[OCRLine], tables: list[OCRTable]) -> str:
    """Build layout_text in reading order with same-row lines merged and tables as markdown."""
    table_boxes = [tbl.bbox for tbl in tables if tbl.bbox is not None]
    non_table_lines = [
        ln for ln in lines if not any(_bbox_inside(ln.bbox, tbox) for tbox in table_boxes)
    ]

    items: list[tuple[float, float, str]] = []

    # Group non-table lines into visual rows
    if non_table_lines:
        heights = [max(1.0, ln.bbox[3] - ln.bbox[1]) for ln in non_table_lines]
        median_h = sorted(heights)[len(heights) // 2]
        tol = max(6.0, median_h * 0.55)
        sorted_lines = sorted(non_table_lines, key=lambda ln: ((ln.bbox[1] + ln.bbox[3]) * 0.5, ln.bbox[0]))
        rows: list[list[OCRLine]] = []
        centers: list[float] = []
        for ln in sorted_lines:
            cy = (ln.bbox[1] + ln.bbox[3]) * 0.5
            if not rows or abs(cy - centers[-1]) > tol:
                rows.append([ln])
                centers.append(cy)
            else:
                rows[-1].append(ln)
                centers[-1] = sum((item.bbox[1] + item.bbox[3]) * 0.5 for item in rows[-1]) / len(rows[-1])
        for row in rows:
            row.sort(key=lambda ln: ln.bbox[0])
            text = " | ".join(ln.text.strip() for ln in row if ln.text.strip())
            if text:
                items.append((min(ln.bbox[1] for ln in row), min(ln.bbox[0] for ln in row), text))

    for idx, tbl in enumerate(tables):
        md = format_markdown_table(tbl.cells)
        if not md:
            continue
        if tbl.bbox is not None:
            items.append((tbl.bbox[1], tbl.bbox[0], md))
        else:
            items.append((10_000_000.0 + idx, 0.0, md))

    items.sort(key=lambda it: (it[0], it[1]))
    return "\n".join(it[2] for it in items)


def find_soffice() -> str | None:
    """Locate LibreOffice soffice executable if installed."""
    configured = get_settings().soffice_path
    if configured and Path(configured).is_file():
        return configured

    on_path = shutil.which("soffice") or shutil.which("libreoffice")
    if on_path:
        return on_path

    candidates = (
        Path(r"C:\Program Files\LibreOffice\program\soffice.exe"),
        Path(r"C:\Program Files (x86)\LibreOffice\program\soffice.exe"),
        Path("/usr/bin/soffice"),
        Path("/usr/local/bin/soffice"),
        Path("/Applications/LibreOffice.app/Contents/MacOS/soffice"),
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def convert_with_soffice(input_path: Path, target_ext: str, output_dir: Path) -> Path:
    """Convert .doc->.docx, .xls->.xlsx, or .docx/.xlsx->.pdf using LibreOffice headless."""
    soffice = find_soffice()
    if not soffice:
        raise LibreOfficeNotFoundError(
            "LibreOffice (soffice) was not found on PATH or standard install directories."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    ext = target_ext.lstrip(".").lower()
    cmd = [
        soffice,
        "--headless",
        "--norestore",
        "--convert-to",
        ext,
        "--outdir",
        str(output_dir),
        str(input_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"LibreOffice conversion failed ({proc.returncode}): {proc.stderr or proc.stdout}")

    expected = output_dir / f"{input_path.stem}.{ext}"
    if not expected.is_file():
        raise FileNotFoundError(f"Expected converted output not found: {expected}")
    return expected
