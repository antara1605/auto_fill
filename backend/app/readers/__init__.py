from __future__ import annotations

from pathlib import Path
from typing import Any

from app.readers.common import OCRLine, PageContent, SheetContent
from app.readers.docx_reader import read_docx
from app.readers.pdf_ocr import IMAGE_EXTENSIONS, read_pdf
from app.readers.xlsx_reader import read_xlsx

SUPPORTED_SOURCE_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".png", ".jpg", ".jpeg", ".docx", ".doc", ".xlsx", ".xlsm", ".xls", ".csv", ".txt"}
)


def read_source_document(
    path: Path,
    render_dir: Path | None = None,
    work_dir: Path | None = None,
    ocr_engine: Any = None,
) -> tuple[str, list[PageContent] | list[SheetContent]]:
    """Dispatch a source document to the matching reader based on extension."""
    ext = path.suffix.lower()
    if ext == ".pdf" or ext in IMAGE_EXTENSIONS:
        file_type = "image" if ext in IMAGE_EXTENSIONS else "pdf"
        return file_type, read_pdf(path, render_dir=render_dir, ocr_engine=ocr_engine)
    if ext in {".docx", ".doc"}:
        return ext.lstrip("."), read_docx(path, work_dir=work_dir)
    if ext in {".xlsx", ".xlsm", ".xls", ".csv"}:
        return ext.lstrip("."), read_xlsx(path, work_dir=work_dir)
    if ext == ".txt":
        raw_text = path.read_text(encoding="utf-8", errors="replace").strip()
        lines = [
            OCRLine(
                text=ln.strip(),
                bbox=[0.0, float(idx * 18), 500.0, float(idx * 18 + 14)],
                conf=1.0,
            )
            for idx, ln in enumerate(raw_text.splitlines())
            if ln.strip()
        ]
        return "txt", [PageContent(page_no=1, image_path=None, lines=lines, tables=[], layout_text=raw_text)]
    raise ValueError(f"Unsupported source format: {ext}")
