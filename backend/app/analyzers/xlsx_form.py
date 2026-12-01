from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import openpyxl
from openpyxl.cell.cell import Cell
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet
from pydantic import BaseModel, Field

from app.analyzers.pdf_form import analyze_pdf_form
from app.llm import LLM, LLMUnavailableError
from app.models import FieldKind, FormField
from app.readers.common import LibreOfficeNotFoundError, convert_with_soffice
from app.vocab import VOCAB_SET, match_label_to_semantic_type, normalize_semantic_type

_FORMULA_RANGE_RE = re.compile(r"^=?(?:([^!]+)!)?\$?([A-Z]+)\$?(\d+):\$?([A-Z]+)\$?(\d+)$")

# Sub-label disambiguation when paired with a merged parent group label
_SUBLABEL_OVERRIDES: dict[tuple[str, str], str] = {
    ("name", "first"): "person.first_name",
    ("name", "first name"): "person.first_name",
    ("name", "middle"): "person.middle_name",
    ("name", "middle name"): "person.middle_name",
    ("name", "last"): "person.last_name",
    ("name", "last name"): "person.last_name",
    ("name", "surname"): "person.last_name",
    ("name", "title"): "other:title",
    ("address", "line 1"): "address.line1",
    ("address", "line 2"): "address.line2",
    ("address", "city"): "address.city",
    ("address", "district"): "address.district",
    ("address", "state"): "address.state",
    ("address", "pin"): "address.pincode",
    ("address", "pincode"): "address.pincode",
    ("address", "country"): "address.country",
    ("date", "day"): "other:date_day",
    ("date", "month"): "other:date_month",
    ("date", "year"): "other:date_year",
    ("dob", "day"): "other:dob_day",
    ("dob", "month"): "other:dob_month",
    ("dob", "year"): "other:dob_year",
}


class TableTarget(BaseModel):
    """Target specification for a tabular worksheet with header row and empty data rows."""

    sheet: str
    header_row: int
    columns: list[FormField] = Field(default_factory=list)
    first_empty_row: int


class XlsxAnalysisReport(BaseModel):
    """Detailed XLSX form analysis including fields, table targets, and protected sheets."""

    fields: list[FormField] = Field(default_factory=list)
    table_targets: list[TableTarget] = Field(default_factory=list)
    protected_sheets: list[str] = Field(default_factory=list)
    layout_by_sheet: dict[str, str] = Field(default_factory=dict)


class _CandidateCell(BaseModel):
    value_cell: str
    label_cell: str | None = None
    parent_label_cell: str | None = None
    value_merged_range: str | None = None
    parent_label: str | None = None
    sub_label: str
    composite_label: str
    kind: FieldKind
    options: list[str] | None = None
    skip: bool = False
    skip_reason: str | None = None


class _XlsxLLMField(BaseModel):
    cell: str
    label: str
    semantic_type: str
    kind: FieldKind = "text"
    format: str | None = None
    section: str | None = None
    skip: bool = False
    skip_reason: str | None = None


class _XlsxLLMPayload(BaseModel):
    fields: list[_XlsxLLMField] = Field(default_factory=list)


_XLSX_SYSTEM_PROMPT = """You inspect a spreadsheet form's compact grid (used range + 5 rows) and candidate target fields.
Each candidate includes parent_label (if inside a merged group), sub_label, label_cell, and value_cell.
Assign semantic_type primarily from the sub_label (disambiguated by parent_label when short, e.g. Name > First -> person.first_name).
Keep formula cells as skip=true with skip_reason="formula"."""


def _has_input_styling(cell: Cell) -> bool:
    """Return True if cell has visible border edges or a non-default background fill."""
    b = cell.border
    has_border = bool(
        b
        and any(
            getattr(side, "style", None) is not None
            for side in (b.left, b.right, b.top, b.bottom)
        )
    )
    fill = cell.fill
    has_fill = bool(fill and fill.fill_type not in (None, "none"))
    return has_border or has_fill


def _extract_validations(wb: openpyxl.Workbook, ws: Worksheet) -> dict[str, list[str]]:
    """Map cell coordinate -> dropdown options from worksheet data validations."""
    val_map: dict[str, list[str]] = {}
    for dv in ws.data_validations.dataValidation:
        if dv.type != "list" or not dv.formula1:
            continue
        options = _resolve_validation_options(wb, ws, str(dv.formula1))
        if not options:
            continue
        for cell_range in dv.sqref.ranges:
            for r in range(cell_range.min_row, cell_range.max_row + 1):
                for c in range(cell_range.min_col, cell_range.max_col + 1):
                    coord = f"{get_column_letter(c)}{r}"
                    val_map[coord] = options
    return val_map


def _resolve_validation_options(wb: openpyxl.Workbook, ws: Worksheet, formula: str) -> list[str]:
    cleaned = formula.strip()
    if cleaned.startswith('"') and cleaned.endswith('"'):
        return [item.strip() for item in cleaned.strip('"').split(",") if item.strip()]

    match = _FORMULA_RANGE_RE.match(cleaned)
    if match:
        sheet_ref, c1, r1, c2, r2 = match.groups()
        target_ws = wb[sheet_ref.strip("'")] if sheet_ref and sheet_ref.strip("'") in wb.sheetnames else ws
        vals: list[str] = []
        for row in target_ws[f"{c1}{r1}:{c2}{r2}"]:
            for cell in row:
                if cell.value is not None and str(cell.value).strip():
                    vals.append(str(cell.value).strip())
        return vals
    return []


def _build_merge_maps(
    ws: Worksheet,
) -> tuple[dict[str, tuple[int, int, int, int, str]], dict[tuple[int, int], tuple[int, int, int, int, str]]]:
    """Return top-left lookup and full-cell-coord lookup for merged ranges."""
    tl_map: dict[str, tuple[int, int, int, int, str]] = {}
    cell_map: dict[tuple[int, int], tuple[int, int, int, int, str]] = {}
    for m_range in ws.merged_cells.ranges:
        rng_str = str(m_range)
        info = (m_range.min_row, m_range.min_col, m_range.max_row, m_range.max_col, rng_str)
        tl = f"{get_column_letter(m_range.min_col)}{m_range.min_row}"
        tl_map[tl] = info
        for r in range(m_range.min_row, m_range.max_row + 1):
            for c in range(m_range.min_col, m_range.max_col + 1):
                cell_map[(r, c)] = info
    return tl_map, cell_map


def _effective_cell_value(
    ws: Worksheet,
    row: int,
    col: int,
    cell_merge_map: dict[tuple[int, int], tuple[int, int, int, int, str]],
) -> Any:
    info = cell_merge_map.get((row, col))
    if info is not None:
        return ws.cell(row=info[0], column=info[1]).value
    return ws.cell(row=row, column=col).value


def _resolve_sublabel_semantic_type(sub_label: str, parent_label: str | None) -> str:
    """Resolve semantic_type from sub-label first, disambiguated by parent_label."""
    sub_low = re.sub(r"[:\s]+", " ", sub_label.strip().lower()).strip()
    if parent_label:
        par_low = re.sub(r"[:\s]+", " ", parent_label.strip().lower()).strip()
        for (p_key, s_key), sem in _SUBLABEL_OVERRIDES.items():
            if (p_key == par_low or p_key in par_low) and (s_key == sub_low or sub_low == f"{p_key} {s_key}"):
                return sem
        # Explicit short sub-labels when parent is Name / Date / Address
        if "name" in par_low:
            if sub_low in {"first", "first name", "given"}:
                return "person.first_name"
            if sub_low in {"middle", "middle name"}:
                return "person.middle_name"
            if sub_low in {"last", "last name", "surname"}:
                return "person.last_name"
            if sub_low in {"title", "salutation", "mr/ms"}:
                return "other:title"
        if "date" in par_low or "dob" in par_low or "birth" in par_low:
            if sub_low in {"day", "dd"}:
                return "other:dob_day" if ("dob" in par_low or "birth" in par_low) else "other:date_day"
            if sub_low in {"month", "mm"}:
                return "other:dob_month" if ("dob" in par_low or "birth" in par_low) else "other:date_month"
            if sub_low in {"year", "yyyy"}:
                return "other:dob_year" if ("dob" in par_low or "birth" in par_low) else "other:date_year"

    sem, score = match_label_to_semantic_type(sub_label)
    if sem in VOCAB_SET and score >= 0.85:
        return sem

    if parent_label:
        combined = f"{parent_label} {sub_label}".strip()
        comb_sem, comb_score = match_label_to_semantic_type(combined)
        if comb_sem in VOCAB_SET and comb_score >= 0.85:
            return comb_sem
        return normalize_semantic_type(f"other:{parent_label}_{sub_label}", sub_label)

    return sem


def _detect_table_layout(ws: Worksheet, max_row: int, max_col: int) -> tuple[int, int] | None:
    """Detect (header_row, first_empty_row) if sheet is a table with empty rows below."""
    for r in range(1, min(max_row + 1, 15)):
        non_empty = [
            (c, str(ws.cell(row=r, column=c).value).strip())
            for c in range(1, max_col + 1)
            if ws.cell(row=r, column=c).value is not None and str(ws.cell(row=r, column=c).value).strip()
        ]
        if len(non_empty) < 3:
            continue
        if any(txt.startswith("=") or txt.isdigit() for _, txt in non_empty):
            continue
        next_r = r + 1
        next_non_empty = sum(
            1
            for c, _ in non_empty
            if ws.cell(row=next_r, column=c).value not in (None, "")
        )
        if next_non_empty == 0:
            return r, next_r
    return None


def _compact_sheet_grid(ws: Worksheet, max_row: int, max_col: int) -> str:
    limit_row = min(ws.max_row or max_row, max_row + 5)
    lines: list[str] = []
    for r in range(1, limit_row + 1):
        parts: list[str] = []
        for c in range(1, max_col + 1):
            cell = ws.cell(row=r, column=c)
            val = cell.value
            if val is not None and str(val).strip():
                parts.append(f'{cell.coordinate}: "{str(val).strip()}"')
            elif _has_input_styling(cell):
                parts.append(f"{cell.coordinate}: [INPUT]")
        if parts:
            lines.append(" | ".join(parts))
    return "\n".join(lines)


def _find_parent_group_label(
    ws: Worksheet,
    row: int,
    label_col: int,
    cell_merge_map: dict[tuple[int, int], tuple[int, int, int, int, str]],
) -> tuple[str | None, str | None]:
    """If label_col sits immediately right of a multi-row merged parent cell, return (parent_coord, parent_text)."""
    if label_col <= 1:
        return None, None
    left_info = cell_merge_map.get((row, label_col - 1))
    if left_info is None:
        return None, None
    min_r, min_c, max_r, max_c, _ = left_info
    if max_r <= min_r or max_c != label_col - 1:
        return None, None
    anchor_val = ws.cell(row=min_r, column=min_c).value
    if anchor_val is None or not str(anchor_val).strip():
        return None, None
    parent_coord = f"{get_column_letter(min_c)}{min_r}"
    parent_txt = str(anchor_val).strip().rstrip(":").strip()
    return parent_coord, parent_txt


def _infer_xlsx_kind(label: str, options: list[str] | None) -> FieldKind:
    if options:
        return "dropdown"
    low = label.lower()
    if any(k in low for k in ("signature", "sign here")):
        return "signature"
    if any(k in low for k in ("date", "dob", "birth")) and not any(
        k in low for k in ("day", "month", "year")
    ):
        return "date"
    return "text"


def analyze_xlsx_detailed(
    path: Path,
    llm: LLM | None = None,
    work_dir: Path | None = None,
    logs_dir: Path | None = None,
) -> XlsxAnalysisReport:
    """Analyze an XLSX/XLSM/XLS form into FormFields, TableTargets, and protection info."""
    if not path.is_file():
        raise FileNotFoundError(f"Form file not found: {path}")

    ext = path.suffix.lower()
    target = path
    if ext == ".xls":
        conv_dir = work_dir or (path.parent / "_converted")
        target = convert_with_soffice(path, "xlsx", conv_dir)
    elif ext not in {".xlsx", ".xlsm"}:
        raise ValueError(f"Unsupported extension for xlsx_form: {ext}")

    wb = openpyxl.load_workbook(target, data_only=False)
    all_fields: list[FormField] = []
    table_targets: list[TableTarget] = []
    protected_sheets: list[str] = []
    layout_by_sheet: dict[str, str] = {}

    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            if ws.sheet_state != "visible":
                continue

            if ws.protection.sheet:
                protected_sheets.append(sheet_name)

            validations = _extract_validations(wb, ws)
            merged_tl, cell_merge_map = _build_merge_maps(ws)

            used_max_r = ws.max_row or 0
            used_max_c = ws.max_column or 0
            if used_max_r == 0 or used_max_c == 0:
                continue

            table_info = _detect_table_layout(ws, used_max_r, used_max_c)
            if table_info is not None:
                layout_by_sheet[sheet_name] = "table"
                header_row, first_empty_row = table_info
                col_fields: list[FormField] = []
                for c in range(1, used_max_c + 1):
                    hdr_val = ws.cell(row=header_row, column=c).value
                    if hdr_val is None or not str(hdr_val).strip():
                        continue
                    hdr_lbl = str(hdr_val).strip().rstrip(":")
                    hdr_coord = f"{get_column_letter(c)}{header_row}"
                    coord = f"{get_column_letter(c)}{first_empty_row}"
                    target_cell = ws.cell(row=first_empty_row, column=c)
                    raw_val = target_cell.value
                    is_formula = isinstance(raw_val, str) and raw_val.startswith("=")
                    opts = validations.get(coord)
                    kind: FieldKind = "dropdown" if opts else (
                        "date" if ("date" in hdr_lbl.lower() or "dob" in hdr_lbl.lower()) else "table_cell"
                    )
                    sem_type, _ = match_label_to_semantic_type(hdr_lbl)
                    val_merge = cell_merge_map.get((first_empty_row, c))
                    fld = FormField(
                        id=f"fld_xlsx_{len(all_fields) + len(col_fields) + 1}",
                        label=hdr_lbl,
                        semantic_type=sem_type,
                        kind=kind,
                        options=opts,
                        format="YYYY-MM-DD" if kind == "date" else None,
                        max_len=None,
                        section=sheet_name,
                        skip=is_formula,
                        skip_reason="formula" if is_formula else None,
                        location={
                            "sheet": sheet_name,
                            "cell": coord,
                            "label_cell": hdr_coord,
                            "value_cell": coord,
                            "parent_label_cell": None,
                            "value_merged_range": val_merge[4] if val_merge else None,
                            "table_target": {
                                "sheet": sheet_name,
                                "header_row": header_row,
                                "first_empty_row": first_empty_row,
                            },
                        },
                    )
                    col_fields.append(fld)

                table_targets.append(
                    TableTarget(
                        sheet=sheet_name,
                        header_row=header_row,
                        columns=col_fields,
                        first_empty_row=first_empty_row,
                    )
                )
                all_fields.extend(col_fields)
                continue

            # Form layout: inspect label -> empty/styled/validated/formula target cells
            layout_by_sheet[sheet_name] = "form"
            candidates: list[_CandidateCell] = []
            seen_value_cells: set[str] = set()

            for r in range(1, used_max_r + 6):
                for c in range(1, used_max_c + 1):
                    cell = ws.cell(row=r, column=c)
                    coord = cell.coordinate
                    raw_val = cell.value

                    # Skip non-anchor cells inside a merged range (avoid treating A3..A5 of merged "Name" as empty inputs)
                    m_info = cell_merge_map.get((r, c))
                    if m_info is not None and (r, c) != (m_info[0], m_info[1]):
                        continue

                    # Formula cell -> record as skip="formula"
                    if isinstance(raw_val, str) and raw_val.startswith("="):
                        lbl_coord, lbl_txt = _nearest_left_or_top_label_with_coord(ws, r, c, cell_merge_map)
                        seen_value_cells.add(coord)
                        candidates.append(
                            _CandidateCell(
                                value_cell=coord,
                                label_cell=lbl_coord,
                                parent_label_cell=None,
                                value_merged_range=m_info[4] if m_info else None,
                                parent_label=None,
                                sub_label=lbl_txt or f"Formula {coord}",
                                composite_label=lbl_txt or f"Formula {coord}",
                                kind="text",
                                skip=True,
                                skip_reason="formula",
                            )
                        )
                        continue

                    # Non-empty label cell -> inspect cell immediately to its right
                    if raw_val is not None and str(raw_val).strip():
                        sub_lbl = str(raw_val).strip().rstrip(":").strip()
                        span_col = merged_tl[coord][3] if coord in merged_tl else c
                        right_col = span_col + 1
                        if right_col <= used_max_c + 2:
                            right_merge = cell_merge_map.get((r, right_col))
                            if right_merge is not None:
                                r_anchor_r, r_anchor_c = right_merge[0], right_merge[1]
                                rcoord = f"{get_column_letter(r_anchor_c)}{r_anchor_r}"
                                r_merge_str = right_merge[4]
                            else:
                                rcoord = f"{get_column_letter(right_col)}{r}"
                                r_merge_str = None
                            rval = _effective_cell_value(ws, r, right_col, cell_merge_map)

                            if rcoord not in seen_value_cells and (rval is None or str(rval).strip() == ""):
                                parent_coord, parent_lbl = _find_parent_group_label(ws, r, c, cell_merge_map)
                                composite = f"{parent_lbl} - {sub_lbl}" if parent_lbl else sub_lbl
                                opts = validations.get(rcoord)
                                kind = _infer_xlsx_kind(composite, opts)
                                seen_value_cells.add(rcoord)
                                candidates.append(
                                    _CandidateCell(
                                        value_cell=rcoord,
                                        label_cell=coord,
                                        parent_label_cell=parent_coord,
                                        value_merged_range=r_merge_str,
                                        parent_label=parent_lbl,
                                        sub_label=sub_lbl,
                                        composite_label=composite,
                                        kind=kind,
                                        options=opts,
                                    )
                                )
                        continue

                    # Empty cell with explicit validation or input styling
                    if coord not in seen_value_cells and (coord in validations or _has_input_styling(cell)):
                        lbl_coord, lbl_txt = _nearest_left_or_top_label_with_coord(ws, r, c, cell_merge_map)
                        if lbl_txt and lbl_coord:
                            lbl_r, lbl_c = openpyxl.utils.coordinate_to_tuple(lbl_coord)
                            parent_coord, parent_lbl = _find_parent_group_label(ws, lbl_r, lbl_c, cell_merge_map)
                            composite = f"{parent_lbl} - {lbl_txt}" if parent_lbl else lbl_txt
                            opts = validations.get(coord)
                            kind = _infer_xlsx_kind(composite, opts)
                            seen_value_cells.add(coord)
                            candidates.append(
                                _CandidateCell(
                                    value_cell=coord,
                                    label_cell=lbl_coord,
                                    parent_label_cell=parent_coord,
                                    value_merged_range=m_info[4] if m_info else None,
                                    parent_label=parent_lbl,
                                    sub_label=lbl_txt,
                                    composite_label=composite,
                                    kind=kind,
                                    options=opts,
                                )
                            )

            llm_overrides: dict[str, _XlsxLLMField] = {}
            if llm is not None and candidates:
                try:
                    grid_txt = _compact_sheet_grid(ws, used_max_r, used_max_c)
                    cand_txt = "\n".join(
                        f"- value_cell={c.value_cell}, label_cell={c.label_cell}, "
                        f"parent_label={c.parent_label!r}, sub_label={c.sub_label!r}, "
                        f"kind={c.kind}, skip={c.skip}"
                        for c in candidates
                    )
                    res = llm.chat_json(
                        system=_XLSX_SYSTEM_PROMPT,
                        user=f"Sheet: {sheet_name}\nGrid:\n{grid_txt[:4500]}\n\nTarget fields:\n{cand_txt}",
                        schema=_XlsxLLMPayload,
                    )
                    llm_overrides = {item.cell: item for item in res.fields}
                except LLMUnavailableError:
                    pass

            for cand in candidates:
                ov = llm_overrides.get(cand.value_cell)
                final_lbl = ov.label.strip() if (ov and ov.label.strip()) else cand.composite_label
                final_kind: FieldKind = ov.kind if (ov and not cand.options) else cand.kind
                skp = cand.skip or (ov.skip if ov else False)
                skp_reason = cand.skip_reason or (ov.skip_reason if ov else None)

                if "signature" in final_lbl.lower():
                    final_kind = "signature"
                    skp, skp_reason = True, "signature"

                # Semantic type comes from SUB-label (disambiguated by parent_label), unless LLM provided a valid VOCAB type
                det_sem = _resolve_sublabel_semantic_type(cand.sub_label, cand.parent_label)
                if ov and ov.semantic_type in VOCAB_SET:
                    sem_type = ov.semantic_type
                else:
                    sem_type = det_sem

                section_name = (ov.section if ov and ov.section else None) or cand.parent_label or sheet_name

                all_fields.append(
                    FormField(
                        id=f"fld_xlsx_{len(all_fields) + 1}",
                        label=final_lbl,
                        semantic_type=sem_type,
                        kind=final_kind,
                        options=cand.options,
                        format=ov.format if ov else ("YYYY-MM-DD" if final_kind == "date" else None),
                        max_len=None,
                        section=section_name,
                        skip=skp,
                        skip_reason=skp_reason,
                        location={
                            "sheet": sheet_name,
                            "cell": cand.value_cell,
                            "label_cell": cand.label_cell,
                            "value_cell": cand.value_cell,
                            "parent_label_cell": cand.parent_label_cell,
                            "value_merged_range": cand.value_merged_range,
                        },
                    )
                )
    finally:
        wb.close()

    if not all_fields:
        try:
            conv_dir = work_dir or (path.parent / "_converted")
            pdf_path = convert_with_soffice(target, "pdf", conv_dir)
            pdf_fields = analyze_pdf_form(pdf_path, llm=llm, logs_dir=logs_dir)
            all_fields.extend(pdf_fields)
        except LibreOfficeNotFoundError:
            pass

    return XlsxAnalysisReport(
        fields=all_fields,
        table_targets=table_targets,
        protected_sheets=protected_sheets,
        layout_by_sheet=layout_by_sheet,
    )


def _nearest_left_or_top_label_with_coord(
    ws: Worksheet,
    row: int,
    col: int,
    cell_merge_map: dict[tuple[int, int], tuple[int, int, int, int, str]],
) -> tuple[str | None, str | None]:
    if col > 1:
        left_info = cell_merge_map.get((row, col - 1))
        lr, lc = (left_info[0], left_info[1]) if left_info else (row, col - 1)
        left_val = ws.cell(row=lr, column=lc).value
        if left_val is not None and str(left_val).strip() and not str(left_val).strip().startswith("="):
            return f"{get_column_letter(lc)}{lr}", str(left_val).strip().rstrip(":").strip()
    if row > 1:
        top_info = cell_merge_map.get((row - 1, col))
        tr, tc = (top_info[0], top_info[1]) if top_info else (row - 1, col)
        top_val = ws.cell(row=tr, column=tc).value
        if top_val is not None and str(top_val).strip() and not str(top_val).strip().startswith("="):
            return f"{get_column_letter(tc)}{tr}", str(top_val).strip().rstrip(":").strip()
    return None, None


def analyze_xlsx_form(
    path: Path,
    llm: LLM | None = None,
    work_dir: Path | None = None,
    logs_dir: Path | None = None,
) -> list[FormField]:
    """Return discovered FormField list for an XLSX/XLS form."""
    return analyze_xlsx_detailed(path, llm=llm, work_dir=work_dir, logs_dir=logs_dir).fields
