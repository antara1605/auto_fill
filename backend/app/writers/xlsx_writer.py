from __future__ import annotations

import copy
import re
import shutil
from pathlib import Path
from typing import Any

import openpyxl
from openpyxl.utils import column_index_from_string, coordinate_to_tuple, get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from app.extract.merge import parse_date_iso
from app.models import FormField, Mapping
from app.readers.common import LibreOfficeNotFoundError, convert_with_soffice

_PLACEHOLDER_RE = re.compile(r"^(?:_{2,}|\.{3,}|\[\s*\]|[☐□]|\{\{[^}]+\}\}|<<[^>]+>>)$")

_TEXT_ID_SEMS: frozenset[str] = frozenset(
    {
        "address.pincode",
        "bank.account_no",
        "contact.mobile",
        "id.aadhaar",
        "id.pan",
        "id.passport",
        "id.voter",
        "id.driving_license",
        "org.gst",
        "bank.ifsc",
    }
)
_TEXT_ID_LABEL_RE = re.compile(
    r"\b(pincode|pin code|pin|account\s*(?:no|number)|a/c|mobile|phone|aadhaar|aadhar|pan\b|ifsc|gst)\b",
    re.IGNORECASE,
)
_AMOUNT_LABEL_RE = re.compile(
    r"\b(amount|emi|interest|loan|salary|income|balance|total|fee|price|principal|rate|tenure)\b",
    re.IGNORECASE,
)


class ProtectedSheetError(RuntimeError):
    """Raised when attempting to write into a protected worksheet."""


class UnexpectedWriteError(RuntimeError):
    """Raised when post-write diff detects a changed cell that is not a mapped value_cell."""


def _resolve_merged_top_left(ws: Worksheet, row: int, col: int) -> tuple[int, int]:
    for m_range in ws.merged_cells.ranges:
        if m_range.min_row <= row <= m_range.max_row and m_range.min_col <= col <= m_range.max_col:
            return m_range.min_row, m_range.min_col
    return row, col


def _expand_merged_coords(ws: Worksheet, coord: str) -> set[str]:
    """Return all coordinates covered by the merged range containing coord (or {coord})."""
    r, c = coordinate_to_tuple(coord)
    for m_range in ws.merged_cells.ranges:
        if m_range.min_row <= r <= m_range.max_row and m_range.min_col <= c <= m_range.max_col:
            return {
                f"{get_column_letter(cc)}{rr}"
                for rr in range(m_range.min_row, m_range.max_row + 1)
                for cc in range(m_range.min_col, m_range.max_col + 1)
            }
    return {coord}


def _is_placeholder_or_empty(val: Any) -> bool:
    if val is None:
        return True
    txt = str(val).strip()
    if not txt:
        return True
    return bool(_PLACEHOLDER_RE.match(txt))


def _is_text_id_field(field: FormField) -> bool:
    if field.semantic_type in _TEXT_ID_SEMS:
        return True
    return bool(_TEXT_ID_LABEL_RE.search(field.label))


def _is_amount_field(field: FormField) -> bool:
    if field.semantic_type == "person.age":
        return True
    if _is_text_id_field(field):
        return False
    return bool(_AMOUNT_LABEL_RE.search(field.label) or _AMOUNT_LABEL_RE.search(field.semantic_type))


def _coerce_excel_value(raw_val: str, field: FormField) -> tuple[Any, str | None]:
    """Convert mapped string value into native Excel date/number/text and number_format."""
    if field.kind == "date" or field.semantic_type in {"person.dob", "doc.date_today"}:
        dt = parse_date_iso(raw_val)
        if dt is not None:
            fmt = field.format or "dd/mm/yyyy"
            excel_fmt = fmt.replace("DD", "dd").replace("MM", "mm").replace("YYYY", "yyyy")
            return dt, excel_fmt

    if _is_text_id_field(field):
        return str(raw_val), "@"

    if _is_amount_field(field):
        cleaned = re.sub(r"[₹$€£,\s]", "", str(raw_val))
        cleaned = re.sub(r"(?:INR|Rs\.?|USD|%)", "", cleaned, flags=re.IGNORECASE).strip()
        try:
            num = float(cleaned)
            if num.is_integer():
                return int(num), None
            return num, None
        except ValueError:
            pass

    return str(raw_val), None


def _copy_row_style(ws: Worksheet, src_row: int, dst_row: int, max_col: int) -> None:
    if src_row == dst_row:
        return
    for c in range(1, max_col + 1):
        src = ws.cell(row=src_row, column=c)
        dst = ws.cell(row=dst_row, column=c)
        if src.has_style:
            dst.font = copy.copy(src.font)
            dst.border = copy.copy(src.border)
            dst.fill = copy.copy(src.fill)
            dst.number_format = src.number_format
            dst.alignment = copy.copy(src.alignment)


def _snapshot_workbook(wb: openpyxl.Workbook) -> dict[tuple[str, str], Any]:
    snap: dict[tuple[str, str], Any] = {}
    for sname in wb.sheetnames:
        ws = wb[sname]
        for row in ws.iter_rows():
            for cell in row:
                snap[(sname, cell.coordinate)] = cell.value
    return snap


def _collect_label_cells(wb: openpyxl.Workbook, fields: list[FormField]) -> set[tuple[str, str]]:
    labels: set[tuple[str, str]] = set()
    for fld in fields:
        sname = fld.location.get("sheet")
        if not sname or sname not in wb.sheetnames:
            continue
        ws = wb[str(sname)]
        for key in ("label_cell", "parent_label_cell"):
            coord = fld.location.get(key)
            if coord:
                for expanded in _expand_merged_coords(ws, str(coord)):
                    labels.add((str(sname), expanded))
    return labels


def write_xlsx(
    form_path: Path,
    fields: list[FormField],
    mappings: list[Mapping],
    out_path: Path,
    table_mappings: list[dict[str, Any]] | None = None,
    work_dir: Path | None = None,
) -> Path:
    """Fill an XLSX/XLSM/XLS form with snapshot diffing and label-cell protection."""
    if not form_path.is_file():
        raise FileNotFoundError(f"Form file not found: {form_path}")

    ext = form_path.suffix.lower()
    source_xlsx = form_path
    if ext == ".xls":
        conv_dir = work_dir or (out_path.parent / "_converted")
        source_xlsx = convert_with_soffice(path=form_path, target_ext="xlsx", output_dir=conv_dir)
    elif ext not in {".xlsx", ".xlsm"}:
        raise ValueError(f"Unsupported extension for xlsx_writer: {ext}")

    wb = openpyxl.load_workbook(
        source_xlsx,
        data_only=False,
        keep_vba=(source_xlsx.suffix.lower() == ".xlsm"),
    )
    map_idx_by_id = {m.field_id: i for i, m in enumerate(mappings)}
    has_formulas = False

    try:
        snapshot = _snapshot_workbook(wb)
        label_cells = _collect_label_cells(wb, fields)
        allowed_write_cells: set[tuple[str, str]] = set()

        def try_write_target(ws: Worksheet, sheet_name: str, coord: str, raw_val: str, fld: FormField) -> str | None:
            """Validate safety and write to value_cell anchor; returns refusal reason if refused."""
            row, col = coordinate_to_tuple(coord)
            tr, tc = _resolve_merged_top_left(ws, row, col)
            anchor_coord = f"{get_column_letter(tc)}{tr}"

            if (sheet_name, anchor_coord) in label_cells:
                return f"Refused write: target cell {anchor_coord} is a label cell"

            cell = ws.cell(row=tr, column=tc)
            if isinstance(cell.value, str) and cell.value.startswith("="):
                return f"Refused write: target cell {anchor_coord} contains a formula"

            if not _is_placeholder_or_empty(cell.value):
                return f"Refused write: cell {anchor_coord} already contains non-placeholder text"

            coerced, num_fmt = _coerce_excel_value(raw_val, fld)
            allowed_write_cells.add((sheet_name, anchor_coord))
            cell.value = coerced
            if num_fmt:
                cell.number_format = num_fmt
            return None

        # Track table fields separately when multi-row table_mappings are supplied
        table_field_ids: set[str] = set()
        if table_mappings:
            for tm in table_mappings:
                sheet_name = str(tm["sheet"])
                first_row = int(tm["first_empty_row"])
                rows_list: list[list[dict[str, Any]]] = tm.get("rows", [])
                if sheet_name not in wb.sheetnames:
                    continue
                ws = wb[sheet_name]
                if ws.protection.sheet:
                    raise ProtectedSheetError(f"Worksheet '{sheet_name}' is protected and cannot be written.")

                col_fields = [
                    f for f in fields
                    if f.location.get("sheet") == sheet_name and f.location.get("table_target") is not None
                ]
                for f in col_fields:
                    table_field_ids.add(f.id)

                for r_offset, row_maps in enumerate(rows_list):
                    target_row = first_row + r_offset
                    _copy_row_style(ws, first_row, target_row, ws.max_column or len(col_fields))
                    row_by_fid = {str(item["field_id"]): Mapping.model_validate(item) for item in row_maps}
                    for cf in col_fields:
                        if cf.skip:
                            continue
                        cm = row_by_fid.get(cf.id)
                        if cm is None or cm.status == "skipped" or cm.value is None or not str(cm.value).strip():
                            continue
                        base_coord = str(cf.location.get("value_cell") or cf.location["cell"])
                        col_letters = "".join(ch for ch in base_coord if ch.isalpha())
                        col_idx = column_index_from_string(col_letters)
                        target_coord = f"{get_column_letter(col_idx)}{target_row}"
                        try_write_target(ws, sheet_name, target_coord, str(cm.value), cf)

        for fld in fields:
            if fld.id in table_field_ids and table_mappings:
                continue
            if fld.skip:
                continue
            m_idx = map_idx_by_id.get(fld.id)
            if m_idx is None:
                continue
            m = mappings[m_idx]
            if m.status == "skipped" or m.value is None or not str(m.value).strip():
                continue
            sheet_name = fld.location.get("sheet")
            coord = fld.location.get("value_cell") or fld.location.get("cell")
            if not sheet_name or not coord or sheet_name not in wb.sheetnames:
                continue
            ws = wb[str(sheet_name)]
            if ws.protection.sheet:
                raise ProtectedSheetError(f"Worksheet '{sheet_name}' is protected and cannot be written.")

            refusal = try_write_target(ws, str(sheet_name), str(coord), str(m.value), fld)
            if refusal is not None:
                mappings[m_idx] = m.model_copy(update={"status": "review", "reason": refusal})

        # Post-write diff against snapshot: abort if any non-value cell changed
        for sname in wb.sheetnames:
            ws = wb[sname]
            for row in ws.iter_rows():
                for cell in row:
                    key = (sname, cell.coordinate)
                    old_val = snapshot.get(key)
                    if cell.value != old_val and key not in allowed_write_cells:
                        raise UnexpectedWriteError(
                            f"Aborted write: cell {sname}!{cell.coordinate} was modified outside mapped value_cell targets."
                        )

        for sname in wb.sheetnames:
            ws = wb[sname]
            for row in ws.iter_rows(values_only=True):
                if any(isinstance(v, str) and v.startswith("=") for v in row):
                    has_formulas = True
                    break
            if has_formulas:
                break

        out_path.parent.mkdir(parents=True, exist_ok=True)
        wb.save(out_path)
    finally:
        wb.close()

    if has_formulas:
        try:
            recalc_dir = out_path.parent / "_recalc"
            recalc_path = convert_with_soffice(out_path, "xlsx", recalc_dir)
            shutil.move(str(recalc_path), str(out_path))
            shutil.rmtree(recalc_dir, ignore_errors=True)
        except (LibreOfficeNotFoundError, RuntimeError, FileNotFoundError):
            pass

    return out_path
