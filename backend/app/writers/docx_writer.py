from __future__ import annotations

import copy
import re
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph

from app.models import FormField, Mapping
from app.readers.common import convert_with_soffice

_PLACEHOLDER_RE = re.compile(
    r"(_{3,}|\.{4,}|\[\s*\]|[☐□]|\{\{[^}]+\}\}|<<[^>]+>>)"
)
_TRUTHY = {"true", "yes", "y", "1", "checked", "on", "हाँ", "হ্যাঁ"}


def _is_truthy(val: str | None) -> bool:
    return bool(val and val.strip().lower() in _TRUTHY)


def _copy_first_run_rpr(para: Paragraph) -> object | None:
    for run in para.runs:
        rpr = run._r.find(qn("w:rPr"))
        if rpr is not None:
            return copy.deepcopy(rpr)
    return None


def _replace_paragraph_text_preserving_format(para: Paragraph, new_text: str) -> None:
    rpr = _copy_first_run_rpr(para)
    for run in list(para.runs):
        run._r.getparent().remove(run._r)
    new_run = para.add_run(new_text)
    if rpr is not None:
        new_run._r.insert(0, rpr)


def _apply_value_to_paragraph(
    para: Paragraph,
    value: str,
    match_idx: int | None,
    is_checkbox: bool,
    trailing: bool = False,
) -> None:
    txt = para.text
    if trailing:
        _replace_paragraph_text_preserving_format(para, f"{txt.rstrip()} {value}")
        return

    matches = list(_PLACEHOLDER_RE.finditer(txt))
    if not matches:
        if txt.strip():
            _replace_paragraph_text_preserving_format(para, f"{txt.rstrip()} {value}")
        else:
            _replace_paragraph_text_preserving_format(para, value)
        return

    target_idx = match_idx if (match_idx is not None and match_idx < len(matches)) else 0
    m = matches[target_idx]
    token = m.group(0)
    if is_checkbox or token in {"☐", "□"} or token.startswith("["):
        rep = "☒" if (_is_truthy(value) or value.strip()) else "☐"
        if not is_checkbox and value.strip().lower() in {"false", "no", "0", "off"}:
            rep = "☐"
        replacement = f"{rep} {value}" if (not _is_truthy(value) and value.strip().lower() not in {"false", "no", "0", "off"} and token in {"☐", "□"}) else rep
    else:
        replacement = value

    updated = txt[: m.start()] + replacement + txt[m.end() :]
    _replace_paragraph_text_preserving_format(para, updated)


def _fill_sdt(sdt_el: object, value: str) -> None:
    t_elems = list(sdt_el.iter(qn("w:t")))  # type: ignore[attr-defined]
    if t_elems:
        t_elems[0].text = value
        for extra in t_elems[1:]:
            extra.text = ""


def write_docx(
    form_path: Path,
    fields: list[FormField],
    mappings: list[Mapping],
    out_path: Path,
    work_dir: Path | None = None,
) -> Path:
    """Fill a DOCX (or DOC converted via soffice) form in place preserving run formatting."""
    if not form_path.is_file():
        raise FileNotFoundError(f"Form file not found: {form_path}")

    ext = form_path.suffix.lower()
    source_docx = form_path
    if ext == ".doc":
        conv_dir = work_dir or (out_path.parent / "_converted")
        source_docx = convert_with_soffice(form_path, "docx", conv_dir)
    elif ext != ".docx":
        raise ValueError(f"Unsupported extension for docx_writer: {ext}")

    doc = Document(str(source_docx))
    map_by_id = {m.field_id: m for m in mappings}

    sdts = list(doc.element.body.iter(qn("w:sdt")))
    ff_elems = list(doc.element.body.iter(qn("w:ffData")))

    for fld in fields:
        if fld.skip:
            continue
        m = map_by_id.get(fld.id)
        if m is None or m.status == "skipped" or m.value is None or not str(m.value).strip():
            continue
        val = str(m.value).strip()
        locator = str(fld.location.get("locator", ""))
        if not locator:
            continue

        parts = locator.split(":")
        kind_tag = parts[0]

        if kind_tag == "sdt" and len(parts) >= 2:
            idx = int(parts[1])
            if 0 <= idx < len(sdts):
                _fill_sdt(sdts[idx], val)

        elif kind_tag == "legacy" and len(parts) >= 2:
            idx = int(parts[1])
            if 0 <= idx < len(ff_elems):
                ff = ff_elems[idx]
                chk = ff.find(qn("w:checkBox"))
                if chk is not None:
                    default_el = chk.find(qn("w:default"))
                    if default_el is not None:
                        default_el.set(qn("w:val"), "1" if _is_truthy(val) else "0")
                else:
                    # Set text in sibling run of fldChar separate..end if present
                    parent_r = ff.getparent()
                    if parent_r is not None and parent_r.getparent() is not None:
                        p_el = parent_r.getparent()
                        t_nodes = [t for t in p_el.iter(qn("w:t"))]
                        if t_nodes:
                            t_nodes[-1].text = val

        elif kind_tag == "para" and len(parts) >= 3:
            p_idx = int(parts[1])
            if 0 <= p_idx < len(doc.paragraphs):
                para = doc.paragraphs[p_idx]
                if parts[2] == "trailing":
                    _apply_value_to_paragraph(
                        para, val, match_idx=None, is_checkbox=(fld.kind == "checkbox"), trailing=True
                    )
                elif parts[2] == "match" and len(parts) >= 4:
                    m_idx = int(parts[3])
                    _apply_value_to_paragraph(
                        para, val, match_idx=m_idx, is_checkbox=(fld.kind == "checkbox"), trailing=False
                    )

        elif kind_tag == "table" and len(parts) >= 6:
            t_idx = int(parts[1])
            r_idx = int(parts[3])
            c_idx = int(parts[5])
            if 0 <= t_idx < len(doc.tables):
                table = doc.tables[t_idx]
                if 0 <= r_idx < len(table.rows) and 0 <= c_idx < len(table.rows[r_idx].cells):
                    cell = table.rows[r_idx].cells[c_idx]
                    para = cell.paragraphs[0] if cell.paragraphs else cell.add_paragraph()
                    m_idx = int(parts[7]) if (len(parts) >= 8 and parts[6] == "match") else None
                    _apply_value_to_paragraph(
                        para,
                        val,
                        match_idx=m_idx,
                        is_checkbox=(fld.kind == "checkbox"),
                        trailing=False,
                    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return out_path
