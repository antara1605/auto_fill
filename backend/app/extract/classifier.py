from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from app.llm import LLM, LLMUnavailableError

DocType = Literal[
    "aadhaar",
    "pan",
    "passport",
    "marksheet",
    "bank_statement",
    "invoice",
    "resume",
    "form_filled",
    "spreadsheet_records",
    "other",
]


class ClassificationResult(BaseModel):
    """Structured document classification output."""

    doc_type: DocType
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = ""


_SYSTEM_PROMPT = """You classify source documents into exactly one document type:
- aadhaar: Indian Aadhaar card / UIDAI letter
- pan: Indian PAN card / Income Tax PAN letter
- passport: Passport bio page or travel passport
- marksheet: Academic marksheet, transcript, grade card, or degree certificate
- bank_statement: Bank account statement or passbook
- invoice: Commercial invoice, tax bill, or receipt
- resume: CV or resume
- form_filled: A previously filled application or registration form
- spreadsheet_records: Tabular spreadsheet containing multiple people/entity records
- other: Anything else

Use ONLY the provided first-page text. Do not guess beyond clear evidence."""


def classify_document(
    first_page_layout_text: str,
    llm: LLM | None = None,
    file_type: str | None = None,
) -> ClassificationResult:
    """Classify a document using ONLY its first-page layout_text."""
    excerpt = (first_page_layout_text or "").strip()[:4000]
    if not excerpt:
        return ClassificationResult(doc_type="other", confidence=0.1, rationale="Empty first page text")

    if llm is not None:
        try:
            return llm.chat_json(
                system=_SYSTEM_PROMPT,
                user=f"File type: {file_type or 'unknown'}\n\nFirst-page layout text:\n{excerpt}",
                schema=ClassificationResult,
            )
        except LLMUnavailableError:
            pass

    return _heuristic_classify(excerpt, file_type=file_type)


def _heuristic_classify(text: str, file_type: str | None = None) -> ClassificationResult:
    lower = text.lower()
    if "aadhaar" in lower or "uidai" in lower or "unique identification" in lower or re.search(r"\b\d{4}\s\d{4}\s\d{4}\b", text):
        return ClassificationResult(doc_type="aadhaar", confidence=0.85, rationale="Matched Aadhaar/UIDAI cues")
    if "permanent account number" in lower or "income tax department" in lower or re.search(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", text):
        return ClassificationResult(doc_type="pan", confidence=0.85, rationale="Matched PAN cues")
    if "passport" in lower and ("nationality" in lower or "republic of india" in lower or "surname" in lower):
        return ClassificationResult(doc_type="passport", confidence=0.82, rationale="Matched passport cues")
    if any(k in lower for k in ("marksheet", "mark sheet", "cgpa", "sgpa", "marks obtained", "grade card")):
        return ClassificationResult(doc_type="marksheet", confidence=0.8, rationale="Matched marksheet cues")
    if any(k in lower for k in ("bank statement", "account statement", "ifsc", "opening balance", "closing balance")):
        return ClassificationResult(doc_type="bank_statement", confidence=0.8, rationale="Matched bank statement cues")
    if any(k in lower for k in ("tax invoice", "invoice no", "gstin", "bill to", "subtotal")):
        return ClassificationResult(doc_type="invoice", confidence=0.8, rationale="Matched invoice cues")
    if any(k in lower for k in ("curriculum vitae", "work experience", "education", "skills")) and "resume" in lower or (
        "work experience" in lower and "skills" in lower
    ):
        return ClassificationResult(doc_type="resume", confidence=0.78, rationale="Matched resume cues")
    if file_type in {"xlsx", "xls", "csv"} and text.count("\n") >= 2:
        return ClassificationResult(doc_type="spreadsheet_records", confidence=0.7, rationale="Tabular spreadsheet")
    return ClassificationResult(doc_type="other", confidence=0.5, rationale="Fallback classification")
