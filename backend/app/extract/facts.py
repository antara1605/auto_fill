from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from app.llm import LLM, LLMUnavailableError
from app.models import DataType, Fact, Profile, SourceRef
from app.readers.common import CellMeta, OCRLine, PageContent, SheetContent
from app.vocab import VOCAB, infer_data_type, match_label_to_semantic_type, normalize_semantic_type


class _LLMExtractedFact(BaseModel):
    label_in_doc: str
    value: str
    semantic_type: str
    data_type: DataType
    confidence: float = Field(ge=0.0, le=1.0)
    snippet: str


class _LLMExtractedFactsPayload(BaseModel):
    facts: list[_LLMExtractedFact] = Field(default_factory=list)


class _HeaderDetectionPayload(BaseModel):
    is_record_table: bool
    header_row_index: int | None = None
    name_column_index: int | None = None


_EXTRACTION_SYSTEM_PROMPT = f"""You extract structured personal, identity, contact, address, banking, and organization facts from document text.

Allowed controlled semantic_type vocabulary:
{", ".join(VOCAB)}
If a field does not fit any controlled semantic_type above, you MUST use "other:<snake_case_label>".

Strict rules:
1. Copy values EXACTLY as printed in the document.
2. NEVER infer, guess, or invent missing values.
3. Emit ONE fact per field (e.g. separate facts for name, dob, pan, address, etc.).
4. Include the exact source snippet from the text for each fact.
5. Assign confidence in [0.0, 1.0].
6. Ignore boilerplate, disclaimers, terms & conditions, and form instructions text.
"""

_VISION_SYSTEM_PROMPT = f"""You cross-check OCR text against the original document page image.
Fix any OCR misreadings (digits like 0/O, 1/I, 5/S, spelling errors in names, or handwritten text) ONLY by reading what is actually visible in the image.
Allowed semantic_type vocabulary:
{", ".join(VOCAB)}
Use "other:<snake_case_label>" for anything else. Copy values exactly as visible, never guess or invent."""

_HEADER_SYSTEM_PROMPT = """Analyze the first 20 rows of a spreadsheet and determine whether it is a multi-record table (one entity/person record per row with column headers) vs. a single-entity form or unstructured sheet.
Return is_record_table=true and the 0-based header_row_index if it has column headers and multiple data rows; otherwise is_record_table=false."""

_IGNORE_VALUES = {"", "n/a", "na", "null", "none", "-", "--", "nil"}
_KV_LINE_RE = re.compile(r"^([^:|]{2,60}?)\s*[:\-]\s*(.+)$")


def chunk_layout_text(text: str, max_chars: int = 3000, overlap: int = 300) -> list[str]:
    """Split layout_text into ~max_chars chunks on line boundaries with overlap."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    lines = cleaned.splitlines()
    chunks: list[str] = []
    idx = 0
    while idx < len(lines):
        buf: list[str] = []
        size = 0
        start_idx = idx
        while idx < len(lines):
            ln = lines[idx]
            added = len(ln) + (1 if buf else 0)
            if buf and size + added > max_chars:
                break
            buf.append(ln)
            size += added
            idx += 1
        chunks.append("\n".join(buf))
        if idx >= len(lines):
            break
        # Walk backwards from idx to retain ~overlap chars
        carry = 0
        back = idx - 1
        while back > start_idx and carry < overlap:
            carry += len(lines[back]) + 1
            back -= 1
        idx = max(start_idx + 1, back + 1)
    return chunks


def match_snippet_to_bbox(
    snippet: str,
    value: str,
    lines: list[OCRLine],
    min_score: float = 55.0,
) -> list[float] | None:
    """Fuzzy match a snippet/value back to the closest OCRLine bbox."""
    if not lines:
        return None

    queries = [q.strip().lower() for q in (snippet, value) if q and q.strip()]
    if not queries:
        return None

    best_score = 0.0
    best_bbox: list[float] | None = None

    for i, line in enumerate(lines):
        line_l = line.text.strip().lower()
        if not line_l:
            continue
        for q in queries:
            if q in line_l:
                score = 100.0
            else:
                score = max(
                    float(fuzz.partial_ratio(q, line_l)),
                    float(fuzz.token_set_ratio(q, line_l)),
                )
            if score > best_score:
                best_score = score
                best_bbox = list(line.bbox)

        # Check adjacent line pair in case snippet spans two lines
        if i + 1 < len(lines):
            pair_text = f"{line_l} {lines[i + 1].text.strip().lower()}"
            for q in queries:
                pair_score = float(fuzz.token_set_ratio(q, pair_text))
                if pair_score > best_score + 5.0:
                    best_score = pair_score
                    b1, b2 = line.bbox, lines[i + 1].bbox
                    best_bbox = [
                        min(b1[0], b2[0]),
                        min(b1[1], b2[1]),
                        max(b1[2], b2[2]),
                        max(b1[3], b2[3]),
                    ]

    return best_bbox if best_score >= min_score else None


def match_snippet_to_cell(snippet: str, value: str, cells: list[CellMeta]) -> str | None:
    """Match a snippet/value back to a spreadsheet cell reference."""
    if not cells:
        return None
    val_clean = (value or "").strip().lower()
    snip_clean = (snippet or "").strip().lower()

    best_score = 0.0
    best_ref: str | None = None
    for cell in cells:
        cval = cell.value.strip().lower()
        if not cval:
            continue
        if val_clean and cval == val_clean:
            return cell.ref
        if val_clean and val_clean in cval:
            score = 95.0
        else:
            score = max(
                float(fuzz.ratio(val_clean, cval)) if val_clean else 0.0,
                float(fuzz.partial_ratio(snip_clean, f"{cell.ref.lower()}: {cval}")) if snip_clean else 0.0,
            )
        if score > best_score:
            best_score = score
            best_ref = cell.ref
    return best_ref if best_score >= 65.0 else None


def _average_ocr_conf(page: PageContent) -> float:
    if not page.lines:
        return 1.0
    return sum(ln.conf for ln in page.lines) / float(len(page.lines))


def extract_facts(
    content: list[PageContent] | list[SheetContent],
    doc_type: str,
    file_name: str = "document",
    llm: LLM | None = None,
    handwriting: bool = False,
) -> list[Fact]:
    """Extract typed Facts with SourceRef bboxes or cell refs from parsed reader content."""
    if not content:
        return []

    facts: list[Fact] = []
    if isinstance(content[0], PageContent):
        pages = [item for item in content if isinstance(item, PageContent)]
        for page in pages:
            facts.extend(
                _extract_from_page(
                    page=page,
                    doc_type=doc_type,
                    file_name=file_name,
                    llm=llm,
                    handwriting=handwriting,
                )
            )
    else:
        sheets = [item for item in content if isinstance(item, SheetContent)]
        for sheet in sheets:
            facts.extend(
                _extract_from_sheet(
                    sheet=sheet,
                    doc_type=doc_type,
                    file_name=file_name,
                    llm=llm,
                )
            )
    return facts


def _extract_from_page(
    page: PageContent,
    doc_type: str,
    file_name: str,
    llm: LLM | None,
    handwriting: bool,
) -> list[Fact]:
    layout = (page.layout_text or "").strip()
    if not layout:
        return []

    raw_items: list[_LLMExtractedFact] = []
    used_llm = False

    if llm is not None:
        try:
            avg_conf = _average_ocr_conf(page)
            if (avg_conf < 0.8 or handwriting) and page.image_path and Path(page.image_path).is_file():
                img_bytes = Path(page.image_path).read_bytes()
                res = llm.vision_json(
                    system=_VISION_SYSTEM_PROMPT,
                    user=(
                        f"Document type: {doc_type}\nPage: {page.page_no}\n"
                        f"OCR text (may contain errors):\n{layout[:4000]}"
                    ),
                    images=[img_bytes],
                    schema=_LLMExtractedFactsPayload,
                )
                raw_items.extend(res.facts)
                used_llm = True
            else:
                for chunk in chunk_layout_text(layout, max_chars=3000, overlap=300):
                    res = llm.chat_json(
                        system=_EXTRACTION_SYSTEM_PROMPT,
                        user=f"Document type: {doc_type}\nPage: {page.page_no}\n\nText:\n{chunk}",
                        schema=_LLMExtractedFactsPayload,
                    )
                    raw_items.extend(res.facts)
                used_llm = True
        except LLMUnavailableError:
            used_llm = False

    if not used_llm:
        raw_items = _fallback_extract_from_text(layout)

    out: list[Fact] = []
    seen_keys: set[tuple[str, str]] = set()
    for item in raw_items:
        val = " ".join(item.value.split()).strip()
        if val.lower() in _IGNORE_VALUES:
            continue
        sem = normalize_semantic_type(item.semantic_type, item.label_in_doc)
        dedup_key = (sem, val.lower())
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        bbox = match_snippet_to_bbox(item.snippet, val, page.lines)
        out.append(
            Fact(
                id=f"fact_{uuid.uuid4().hex[:10]}",
                label_in_doc=item.label_in_doc.strip() or sem,
                value=val,
                semantic_type=sem,
                data_type=item.data_type,
                confidence=max(0.0, min(1.0, float(item.confidence))),
                source=SourceRef(
                    file=file_name,
                    page=page.page_no,
                    bbox=bbox,
                    sheet=None,
                    cell=None,
                    snippet=item.snippet.strip() or val,
                ),
            )
        )
    return out


def _extract_from_sheet(
    sheet: SheetContent,
    doc_type: str,
    file_name: str,
    llm: LLM | None,
) -> list[Fact]:
    layout = (sheet.layout_text or "").strip()
    if not layout:
        return []

    raw_items: list[_LLMExtractedFact] = []
    used_llm = False
    if llm is not None:
        try:
            for chunk in chunk_layout_text(layout, max_chars=3000, overlap=300):
                res = llm.chat_json(
                    system=_EXTRACTION_SYSTEM_PROMPT,
                    user=f"Document type: {doc_type}\nSheet: {sheet.sheet_name}\n\nGrid:\n{chunk}",
                    schema=_LLMExtractedFactsPayload,
                )
                raw_items.extend(res.facts)
            used_llm = True
        except LLMUnavailableError:
            used_llm = False

    if not used_llm:
        raw_items = _fallback_extract_from_sheet_rows(sheet)

    out: list[Fact] = []
    for item in raw_items:
        val = " ".join(item.value.split()).strip()
        if val.lower() in _IGNORE_VALUES:
            continue
        sem = normalize_semantic_type(item.semantic_type, item.label_in_doc)
        cell_ref = match_snippet_to_cell(item.snippet, val, sheet.cells)
        out.append(
            Fact(
                id=f"fact_{uuid.uuid4().hex[:10]}",
                label_in_doc=item.label_in_doc.strip() or sem,
                value=val,
                semantic_type=sem,
                data_type=item.data_type,
                confidence=max(0.0, min(1.0, float(item.confidence))),
                source=SourceRef(
                    file=file_name,
                    page=None,
                    bbox=None,
                    sheet=sheet.sheet_name,
                    cell=cell_ref,
                    snippet=item.snippet.strip() or val,
                ),
            )
        )
    return out


def extract_sheet_profiles(
    sheets: list[SheetContent],
    file_name: str,
    llm: LLM | None = None,
) -> list[Profile] | None:
    """Detect one-record-per-row tabular spreadsheets and return a Profile per row."""
    profiles: list[Profile] = []
    for sheet in sheets:
        if sheet.hidden or len(sheet.rows) < 2:
            continue

        sample_rows = sheet.rows[:20]
        header_idx, name_col_idx = _detect_header_row(sample_rows, sheet.sheet_name, llm=llm)
        if header_idx is None or header_idx >= len(sheet.rows) - 1:
            continue

        headers = [h.strip() for h in sheet.rows[header_idx]]
        non_empty_headers = [h for h in headers if h]
        if len(non_empty_headers) < 2:
            continue

        # Map (row_val_col) -> CellMeta via sheet.cells / row order
        cell_lookup = _build_row_cell_lookup(sheet)

        for r_idx in range(header_idx + 1, len(sheet.rows)):
            row = sheet.rows[r_idx]
            if not any(cell.strip() for cell in row):
                continue

            row_facts: list[Fact] = []
            for c_idx, header in enumerate(headers):
                if not header or c_idx >= len(row):
                    continue
                val = " ".join(row[c_idx].split()).strip()
                if val.lower() in _IGNORE_VALUES:
                    continue
                sem, conf = match_label_to_semantic_type(header)
                cell_ref = cell_lookup.get((r_idx, c_idx))
                row_facts.append(
                    Fact(
                        id=f"fact_{uuid.uuid4().hex[:10]}",
                        label_in_doc=header,
                        value=val,
                        semantic_type=sem,
                        data_type=infer_data_type(sem),
                        confidence=conf,
                        source=SourceRef(
                            file=file_name,
                            page=None,
                            bbox=None,
                            sheet=sheet.sheet_name,
                            cell=cell_ref,
                            snippet=f"{header}: {val}",
                        ),
                    )
                )

            if not row_facts:
                continue

            profile_name = f"Record {len(profiles) + 1}"
            if name_col_idx is not None and name_col_idx < len(row) and row[name_col_idx].strip():
                profile_name = row[name_col_idx].strip()
            else:
                for fct in row_facts:
                    if fct.semantic_type == "person.full_name":
                        profile_name = fct.value
                        break

            profiles.append(
                Profile(
                    id=f"profile_{len(profiles) + 1}",
                    name=profile_name,
                    facts=row_facts,
                    conflicts=[],
                )
            )

    return profiles or None


def _detect_header_row(
    sample_rows: list[list[str]],
    sheet_name: str,
    llm: LLM | None,
) -> tuple[int | None, int | None]:
    if llm is not None:
        try:
            formatted = "\n".join(f"Row {i}: {row}" for i, row in enumerate(sample_rows))
            res = llm.chat_json(
                system=_HEADER_SYSTEM_PROMPT,
                user=f"Sheet: {sheet_name}\nFirst {len(sample_rows)} rows:\n{formatted}",
                schema=_HeaderDetectionPayload,
            )
            if res.is_record_table and res.header_row_index is not None:
                return res.header_row_index, res.name_column_index
            return None, None
        except LLMUnavailableError:
            pass

    # Heuristic fallback: row with >=3 distinct text headers followed by >=2 data rows
    for idx, row in enumerate(sample_rows[:5]):
        non_empty = [c.strip() for c in row if c.strip()]
        if len(non_empty) >= 3 and all(not c.isdigit() for c in non_empty):
            # Ensure it's not a 2-column label/value form
            if len(sample_rows) - idx >= 3:
                name_idx = next(
                    (i for i, h in enumerate(row) if "name" in h.lower()),
                    None,
                )
                return idx, name_idx
    return None, None


def _build_row_cell_lookup(sheet: SheetContent) -> dict[tuple[int, int], str]:
    """Map (row_index_in_sheet_rows, col_index_in_sheet_rows) to Excel cell ref."""
    lookup: dict[tuple[int, int], str] = {}
    if not sheet.cells:
        return lookup
    # Match sequentially against non-empty cells in row-major order
    cell_iter = iter(sheet.cells)
    current = next(cell_iter, None)
    for r_idx, row in enumerate(sheet.rows):
        for c_idx, val in enumerate(row):
            if val and current is not None and current.value == val:
                lookup[(r_idx, c_idx)] = current.ref
                current = next(cell_iter, None)
    return lookup


def _fallback_extract_from_text(layout_text: str) -> list[_LLMExtractedFact]:
    items: list[_LLMExtractedFact] = []
    for raw_line in layout_text.splitlines():
        for segment in raw_line.split("|"):
            seg = segment.strip()
            if not seg:
                continue
            m = _KV_LINE_RE.match(seg)
            if not m:
                continue
            lbl, val = m.group(1).strip(), m.group(2).strip()
            if not lbl or val.lower() in _IGNORE_VALUES:
                continue
            sem, score = match_label_to_semantic_type(lbl)
            items.append(
                _LLMExtractedFact(
                    label_in_doc=lbl,
                    value=val,
                    semantic_type=sem,
                    data_type=infer_data_type(sem),
                    confidence=score,
                    snippet=seg,
                )
            )
    return items


def _fallback_extract_from_sheet_rows(sheet: SheetContent) -> list[_LLMExtractedFact]:
    items: list[_LLMExtractedFact] = []
    for row in sheet.rows:
        if len(row) >= 2 and row[0].strip() and row[1].strip():
            lbl, val = row[0].strip(), row[1].strip()
            sem, score = match_label_to_semantic_type(lbl)
            items.append(
                _LLMExtractedFact(
                    label_in_doc=lbl,
                    value=val,
                    semantic_type=sem,
                    data_type=infer_data_type(sem),
                    confidence=score,
                    snippet=f"{lbl}: {val}",
                )
            )
    return items
