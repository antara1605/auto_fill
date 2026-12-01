from __future__ import annotations

from pathlib import Path
from typing import Any

from app.models import FormField, Mapping
from app.writers.docx_writer import write_docx
from app.writers.pdf_writer import write_pdf
from app.writers.xlsx_writer import write_xlsx


def write_filled_form(
    form_path: Path,
    fields: list[FormField],
    mappings: list[Mapping],
    out_path: Path,
    table_mappings: list[dict[str, Any]] | None = None,
    work_dir: Path | None = None,
) -> Path:
    """Route writing of a filled form to the appropriate format writer."""
    ext = form_path.suffix.lower()
    if ext in {".pdf", ".png", ".jpg", ".jpeg"}:
        return write_pdf(form_path, fields, mappings, out_path)
    if ext in {".docx", ".doc"}:
        return write_docx(form_path, fields, mappings, out_path, work_dir=work_dir)
    if ext in {".xlsx", ".xlsm", ".xls"}:
        return write_xlsx(
            form_path,
            fields,
            mappings,
            out_path,
            table_mappings=table_mappings,
            work_dir=work_dir,
        )
    raise ValueError(f"Unsupported form extension for writing: {ext}")
