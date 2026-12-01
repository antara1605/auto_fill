from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from docx import Document
from docx.document import Document as DocxDocument
from docx.oxml.ns import qn
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from pydantic import BaseModel, Field

from app.llm import LLM, LLMUnavailableError
from app.models import FieldKind, FormField
from app.readers.common import convert_with_soffice
from app.vocab import match_label_to_semantic_type, normalize_semantic_type

_PLACEHOLDER_RE = re.compile(
    r"(_{3,}|\.{4,}|\[\s*\]|[☐□]|\{\{([^}]+)\}\}|<<([^>]+)>>)"
)
_TRAILING_COLON_RE = re.compile(r"^(.{2,60}?)\s*[:：]\s*$")


class _DocxSpot(BaseModel):
    marker_id: str
    locator: str
    raw_label: str
    context: str
    default_kind: FieldKind = "text"
    options: list[str] | None = None


class _DocxLLMField(BaseModel):
    marker_id: str
    label: str
    semantic_type: str
    kind: FieldKind = "text"
    options: list[str] | None = None
    format: str | None = None
    section: str | None = None
    skip: bool = False
    skip_reason: str | None = None


class _DocxLLMPayload(BaseModel):
    fields: list[_DocxLLMField] = Field(default_factory=list)


_DOCX_SYSTEM_PROMPT = """You classify fillable field markers (such as [[F1]], [[F2]]) inside a DOCX form.
Use the surrounding label, table headers, and section headings to return label, semantic_type, kind, options (for ☐ choices -> checkbox), format, and section.
Mark signature or office-use-only placeholders as skip=true."""


def _iter_body(doc: DocxDocument) -> list[tuple[str, Any]]:
    items: list[tuple[str, Any]] = []
    p_idx = 0
    t_idx = 0
    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            items.append(("p", (p_idx, Paragraph(child, doc))))
            p_idx += 1
        elif isinstance(child, CT_Tbl):
            items.append(("t", (t_idx, Table(child, doc))))
            t_idx += 1
    return items


def analyze_docx_form(
    path: Path,
    llm: LLM | None = None,
    work_dir: Path | None = None,
) -> list[FormField]:
    """Discover fillable fields in a .docx (or .doc via soffice) form."""
    if not path.is_file():
        raise FileNotFoundError(f"Form file not found: {path}")

    ext = path.suffix.lower()
    target = path
    if ext == ".doc":
        conv_dir = work_dir or (path.parent / "_converted")
        target = convert_with_soffice(path, "docx", conv_dir)
    elif ext != ".docx":
        raise ValueError(f"Unsupported extension for docx_form: {ext}")

    doc = Document(str(target))
    spots: list[_DocxSpot] = []
    compact_lines: list[str] = []
    current_section: str | None = None

    def next_marker() -> str:
        return f"F{len(spots) + 1}"

    # 1. Detect content controls (w:sdt) and legacy form fields (w:ffData)
    sdt_idx = 0
    for sdt in doc.element.body.iter(qn("w:sdt")):
        alias_el = sdt.find(f".//{qn('w:alias')}")
        tag_el = sdt.find(f".//{qn('w:tag')}")
        lbl = ""
        if alias_el is not None:
            lbl = alias_el.get(qn("w:val"), "")
        elif tag_el is not None:
            lbl = tag_el.get(qn("w:val"), "")
        text_val = "".join(t.text or "" for t in sdt.iter(qn("w:t"))).strip()
        marker = next_marker()
        spots.append(
            _DocxSpot(
                marker_id=marker,
                locator=f"sdt:{sdt_idx}",
                raw_label=lbl or text_val or f"Content Control {sdt_idx + 1}",
                context=f"{lbl}: {text_val}".strip(": "),
                default_kind="text",
            )
        )
        compact_lines.append(f"SDT {lbl or text_val} [[{marker}]]")
        sdt_idx += 1

    ff_idx = 0
    for ff in doc.element.body.iter(qn("w:ffData")):
        name_el = ff.find(qn("w:name"))
        ff_name = name_el.get(qn("w:val"), "") if name_el is not None else f"Legacy Field {ff_idx + 1}"
        has_chk = ff.find(qn("w:checkBox")) is not None
        dd_el = ff.find(qn("w:ddList"))
        dd_opts: list[str] | None = None
        if dd_el is not None:
            dd_opts = [
                el.get(qn("w:val"), "")
                for el in dd_el.findall(qn("w:listEntry"))
                if el.get(qn("w:val"), "")
            ] or None
        kind: FieldKind = "checkbox" if has_chk else ("dropdown" if dd_el is not None else "text")
        marker = next_marker()
        spots.append(
            _DocxSpot(
                marker_id=marker,
                locator=f"legacy:{ff_idx}",
                raw_label=ff_name,
                context=ff_name,
                default_kind=kind,
                options=dd_opts,
            )
        )
        compact_lines.append(f"FormField {ff_name} [[{marker}]]")
        ff_idx += 1

    # 2. Walk paragraphs and tables in document order for inline blanks and empty adjacent cells
    for item_kind, payload in _iter_body(doc):
        if item_kind == "p":
            p_idx, para = payload
            txt = para.text.strip()
            if not txt:
                continue
            style_name = (para.style.name or "").lower() if para.style else ""
            if "heading" in style_name or (txt.isupper() and len(txt) < 60):
                current_section = txt

            matches = list(_PLACEHOLDER_RE.finditer(txt))
            if matches:
                annotated = txt
                offset = 0
                for m_idx, m in enumerate(matches):
                    token = m.group(0)
                    inner = (m.group(2) or m.group(3) or "").strip()
                    prefix = txt[: m.start()].split(":")[-2:]  # text before placeholder
                    raw_lbl = inner or txt[: m.start()].strip().rstrip(":").strip() or f"Field {p_idx}"
                    # Keep last clause if multiple fields on one line
                    if not inner and len(raw_lbl) > 40:
                        raw_lbl = raw_lbl.split("  ")[-1].strip()
                    is_chk = token.startswith("[") or token in {"☐", "□"}
                    marker = next_marker()
                    spots.append(
                        _DocxSpot(
                            marker_id=marker,
                            locator=f"para:{p_idx}:match:{m_idx}",
                            raw_label=raw_lbl,
                            context=txt,
                            default_kind="checkbox" if is_chk else "text",
                        )
                    )
                    ins_pos = m.end() + offset
                    tag = f" [[{marker}]]"
                    annotated = annotated[:ins_pos] + tag + annotated[ins_pos:]
                    offset += len(tag)
                compact_lines.append(annotated)
            else:
                col_match = _TRAILING_COLON_RE.match(txt)
                if col_match:
                    lbl = col_match.group(1).strip()
                    marker = next_marker()
                    spots.append(
                        _DocxSpot(
                            marker_id=marker,
                            locator=f"para:{p_idx}:trailing",
                            raw_label=lbl,
                            context=txt,
                            default_kind="text",
                        )
                    )
                    compact_lines.append(f"{txt} [[{marker}]]")
                else:
                    compact_lines.append(txt)

        elif item_kind == "t":
            t_idx, table = payload
            for r_idx, row in enumerate(table.rows):
                cell_texts = [c.text.strip() for c in row.cells]
                row_rendered: list[str] = []
                for c_idx, c_txt in enumerate(cell_texts):
                    matches = list(_PLACEHOLDER_RE.finditer(c_txt))
                    if matches:
                        for m_idx, m in enumerate(matches):
                            token = m.group(0)
                            inner = (m.group(2) or m.group(3) or "").strip()
                            left_lbl = cell_texts[c_idx - 1].rstrip(":").strip() if c_idx > 0 else ""
                            top_lbl = (
                                table.rows[r_idx - 1].cells[c_idx].text.strip().rstrip(":")
                                if r_idx > 0 and c_idx < len(table.rows[r_idx - 1].cells)
                                else ""
                            )
                            raw_lbl = inner or left_lbl or top_lbl or c_txt[: m.start()].strip() or f"Cell R{r_idx+1}C{c_idx+1}"
                            is_chk = token.startswith("[") or token in {"☐", "□"}
                            marker = next_marker()
                            spots.append(
                                _DocxSpot(
                                    marker_id=marker,
                                    locator=f"table:{t_idx}:r:{r_idx}:c:{c_idx}:match:{m_idx}",
                                    raw_label=raw_lbl,
                                    context=f"{raw_lbl}: {c_txt}",
                                    default_kind="checkbox" if is_chk else "text",
                                )
                            )
                            row_rendered.append(f"{c_txt} [[{marker}]]")
                    elif c_txt == "":
                        left_lbl = cell_texts[c_idx - 1].rstrip(":").strip() if c_idx > 0 else ""
                        top_lbl = (
                            table.rows[r_idx - 1].cells[c_idx].text.strip().rstrip(":")
                            if r_idx > 0 and c_idx < len(table.rows[r_idx - 1].cells)
                            else ""
                        )
                        lbl = left_lbl or top_lbl
                        if lbl and not _PLACEHOLDER_RE.fullmatch(lbl):
                            marker = next_marker()
                            spots.append(
                                _DocxSpot(
                                    marker_id=marker,
                                    locator=f"table:{t_idx}:r:{r_idx}:c:{c_idx}",
                                    raw_label=lbl,
                                    context=f"{lbl} | [empty]",
                                    default_kind="table_cell" if (top_lbl and not left_lbl) else "text",
                                )
                            )
                            row_rendered.append(f"[[{marker}]]")
                        else:
                            row_rendered.append("")
                    else:
                        row_rendered.append(c_txt)
                compact_lines.append("| " + " | ".join(row_rendered) + " |")

    llm_map: dict[str, _DocxLLMField] = {}
    if llm is not None and spots:
        try:
            doc_rendering = "\n".join(compact_lines)[:6000]
            res = llm.chat_json(
                system=_DOCX_SYSTEM_PROMPT,
                user=f"DOCX form with inline markers:\n{doc_rendering}",
                schema=_DocxLLMPayload,
            )
            llm_map = {item.marker_id: item for item in res.fields}
        except LLMUnavailableError:
            pass

    fields: list[FormField] = []
    for idx, spot in enumerate(spots, start=1):
        meta = llm_map.get(spot.marker_id)
        label = meta.label.strip() if (meta and meta.label.strip()) else spot.raw_label
        kind: FieldKind = meta.kind if meta else spot.default_kind
        if "signature" in label.lower() or "हस्ताक्षर" in label.lower() or "স্বাক্ষর" in label.lower():
            kind = "signature"
        elif kind == "text" and any(k in label.lower() for k in ("date", "dob", "birth")):
            kind = "date"

        sem_type = (
            normalize_semantic_type(meta.semantic_type, label)
            if meta
            else match_label_to_semantic_type(label)[0]
        )
        skip = meta.skip if meta else (kind == "signature")
        skip_reason = meta.skip_reason if meta else ("signature" if kind == "signature" else None)

        fields.append(
            FormField(
                id=f"fld_docx_{idx}",
                label=label,
                semantic_type=sem_type,
                kind=kind,
                options=(meta.options if (meta and meta.options) else spot.options),
                format=(meta.format if meta else ("YYYY-MM-DD" if kind == "date" else None)),
                max_len=None,
                section=(meta.section if meta else current_section),
                skip=skip,
                skip_reason=skip_reason,
                location={"locator": spot.locator, "marker": spot.marker_id},
            )
        )

    return fields
