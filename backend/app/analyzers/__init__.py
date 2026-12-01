from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.analyzers.docx_form import analyze_docx_form
from app.analyzers.pdf_form import analyze_pdf_form
from app.analyzers.xlsx_form import TableTarget, analyze_xlsx_detailed
from app.llm import LLM
from app.models import FormField
from app.readers.pdf_ocr import IMAGE_EXTENSIONS, OCREngineProtocol

SUPPORTED_FORM_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".docx", ".doc", ".xlsx", ".xlsm", ".xls", ".png", ".jpg", ".jpeg"}
)


class FormAnalysisResult(BaseModel):
    """Unified detailed output from form analysis across PDF, DOCX, and XLSX."""

    fields: list[FormField] = Field(default_factory=list)
    table_targets: list[TableTarget] = Field(default_factory=list)
    protected_sheets: list[str] = Field(default_factory=list)
    file_type: str = ""


def analyze_form_detailed(
    path: Path,
    llm: LLM | None = None,
    ocr_engine: OCREngineProtocol | None = None,
    work_dir: Path | None = None,
    logs_dir: Path | None = None,
) -> FormAnalysisResult:
    """Analyze a blank form (PDF, image, DOCX, DOC, XLSX, XLS) with full metadata."""
    ext = path.suffix.lower()
    if ext == ".pdf" or ext in IMAGE_EXTENSIONS:
        fields = analyze_pdf_form(
            path,
            llm=llm,
            ocr_engine=ocr_engine,
            logs_dir=logs_dir,
        )
        return FormAnalysisResult(
            fields=fields,
            file_type="image" if ext in IMAGE_EXTENSIONS else "pdf",
        )
    if ext in {".docx", ".doc"}:
        fields = analyze_docx_form(path, llm=llm, work_dir=work_dir)
        return FormAnalysisResult(fields=fields, file_type=ext.lstrip("."))
    if ext in {".xlsx", ".xlsm", ".xls"}:
        report = analyze_xlsx_detailed(path, llm=llm, work_dir=work_dir, logs_dir=logs_dir)
        return FormAnalysisResult(
            fields=report.fields,
            table_targets=report.table_targets,
            protected_sheets=report.protected_sheets,
            file_type=ext.lstrip("."),
        )
    raise ValueError(f"Unsupported form format: {ext}")


def analyze_form(
    path: Path,
    llm: LLM | None = None,
    ocr_engine: Any = None,
    work_dir: Path | None = None,
    logs_dir: Path | None = None,
) -> list[FormField]:
    """Discover fillable fields in any supported blank form at runtime."""
    return analyze_form_detailed(
        path=path,
        llm=llm,
        ocr_engine=ocr_engine,
        work_dir=work_dir,
        logs_dir=logs_dir,
    ).fields
