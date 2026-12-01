from __future__ import annotations

import csv
import re
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

import openpyxl
from openpyxl.cell.cell import Cell
from openpyxl.utils import get_column_letter
from openpyxl.utils.datetime import from_excel

from app.readers.common import CellMeta, SheetContent, convert_with_soffice

_NUM_TEXT_RE = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")
_DATE_FMT_TOKEN_RE = re.compile(r"(?:yy|mm|dd|m/|/m|-m|m-|d/|/d|yyyy)", re.IGNORECASE)


def _is_date_number_format(number_format: str | None) -> bool:
    if not number_format:
        return False
    fmt = str(number_format).lower()
    if fmt in {"general", "@", "0", "0.00", "#,##0", "#,##0.00"}:
        return False
    # Strip quoted literals and color codes like [Red]
    stripped = re.sub(r'"[^"]*"|\[[^\]]*\]', "", fmt)
    return bool(_DATE_FMT_TOKEN_RE.search(stripped))


_DATE_LABEL_RE = re.compile(r"\b(dob|date|birth|issued|expiry|valid|dt|joining|তारीख|তারিখ|दिनांक)\b", re.IGNORECASE)


def _format_cell_value(
    cell: Cell,
    left_text: str = "",
) -> tuple[str, str, bool, bool]:
    """Return (text, raw_type, is_date_serial, is_number_as_text) for an Excel cell."""
    val = cell.value
    fmt = cell.number_format

    if val is None:
        return "", "empty", False, False

    if isinstance(val, datetime):
        is_serial = bool(cell.is_date)
        raw_t = "date_serial" if is_serial else ("date" if val.hour == 0 and val.minute == 0 and val.second == 0 else "datetime")
        if val.hour == 0 and val.minute == 0 and val.second == 0:
            return val.date().isoformat(), raw_t, is_serial, False
        return val.isoformat(sep=" "), raw_t, is_serial, False

    if isinstance(val, date):
        is_serial = bool(cell.is_date)
        return val.isoformat(), ("date_serial" if is_serial else "date"), is_serial, False

    if isinstance(val, time):
        return val.isoformat(), "time", False, False

    if isinstance(val, bool):
        return ("TRUE" if val else "FALSE"), "bool", False, False

    if isinstance(val, (int, float)):
        num = float(val)
        # Detect date stored as Excel numeric serial (formatted or adjacent to a date label)
        has_date_fmt = bool(cell.is_date or _is_date_number_format(fmt))
        looks_like_unformatted_serial = (
            18000 <= num <= 75000
            and num.is_integer()
            and bool(_DATE_LABEL_RE.search(left_text))
        )
        if (has_date_fmt and 1 <= num <= 2958465) or looks_like_unformatted_serial:
            try:
                dt = from_excel(num)
                if isinstance(dt, datetime):
                    iso = dt.date().isoformat() if (dt.hour == 0 and dt.minute == 0 and dt.second == 0) else dt.isoformat()
                    return iso, "date_serial", True, False
            except Exception:
                pass
        if isinstance(val, float) and val.is_integer():
            return str(int(val)), "number", False, False
        return str(val), "number", False, False

    text = str(val).strip()
    if not text:
        return "", "empty", False, False

    is_num_text = bool(_NUM_TEXT_RE.match(text)) and cell.data_type == "s"
    return text, "string", False, is_num_text


def read_xlsx(path: Path, work_dir: Path | None = None) -> list[SheetContent]:
    """Read all sheets (including hidden) from .xlsx/.xlsm/.xls, unmerging merged cells."""
    if not path.is_file():
        raise FileNotFoundError(f"Source file not found: {path}")

    ext = path.suffix.lower()
    if ext == ".csv":
        return _read_csv(path)
    target = path
    if ext == ".xls":
        conv_dir = work_dir or (path.parent / "_converted")
        target = convert_with_soffice(path, "xlsx", conv_dir)
    elif ext not in {".xlsx", ".xlsm"}:
        raise ValueError(f"Unsupported extension for xlsx_reader: {ext}")

    wb = openpyxl.load_workbook(target, data_only=True)
    sheets: list[SheetContent] = []

    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            hidden = ws.sheet_state != "visible"

            # Unmerge merged cells and propagate top-left value + number format
            merged_ranges = list(ws.merged_cells.ranges)
            for m_range in merged_ranges:
                top_left = ws.cell(row=m_range.min_row, column=m_range.min_col)
                tl_val = top_left.value
                tl_fmt = top_left.number_format
                ws.unmerge_cells(str(m_range))
                for r in range(m_range.min_row, m_range.max_row + 1):
                    for c in range(m_range.min_col, m_range.max_col + 1):
                        cell = ws.cell(row=r, column=c)
                        cell.value = tl_val
                        cell.number_format = tl_fmt

            # Determine tight non-empty used range
            non_empty_coords: list[tuple[int, int]] = []
            max_r = ws.max_row or 0
            max_c = ws.max_column or 0
            for r in range(1, max_r + 1):
                for c in range(1, max_c + 1):
                    val = ws.cell(row=r, column=c).value
                    if val is not None and str(val).strip() != "":
                        non_empty_coords.append((r, c))

            if not non_empty_coords:
                sheets.append(
                    SheetContent(
                        sheet_name=sheet_name,
                        hidden=hidden,
                        used_range=None,
                        rows=[],
                        cells=[],
                        layout_text="",
                    )
                )
                continue

            min_row = min(r for r, _ in non_empty_coords)
            max_row = max(r for r, _ in non_empty_coords)
            min_col = min(c for _, c in non_empty_coords)
            max_col = max(c for _, c in non_empty_coords)
            used_range = f"{get_column_letter(min_col)}{min_row}:{get_column_letter(max_col)}{max_row}"

            rows_matrix: list[list[str]] = []
            cells_meta: list[CellMeta] = []
            grid_lines: list[str] = []

            for r in range(min_row, max_row + 1):
                row_vals: list[str] = []
                row_parts: list[str] = []
                prev_text = ""
                for c in range(min_col, max_col + 1):
                    cell = ws.cell(row=r, column=c)
                    text, raw_type, is_date_serial, is_num_text = _format_cell_value(cell, left_text=prev_text)
                    row_vals.append(text)
                    if text:
                        prev_text = text
                        ref = cell.coordinate
                        cells_meta.append(
                            CellMeta(
                                ref=ref,
                                value=text,
                                raw_type=raw_type,
                                is_date_serial=is_date_serial,
                                is_number_as_text=is_num_text,
                            )
                        )
                        escaped = text.replace('"', '\\"')
                        row_parts.append(f'{ref}: "{escaped}"')
                rows_matrix.append(row_vals)
                if row_parts:
                    grid_lines.append(" | ".join(row_parts))

            sheets.append(
                SheetContent(
                    sheet_name=sheet_name,
                    hidden=hidden,
                    used_range=used_range,
                    rows=rows_matrix,
                    cells=cells_meta,
                    layout_text="\n".join(grid_lines),
                )
            )
    finally:
        wb.close()

    return sheets


def _read_csv(path: Path) -> list[SheetContent]:
    """Read a CSV file into a single SheetContent with cell references."""
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        raw_rows = list(csv.reader(fh))

    if not raw_rows:
        return [
            SheetContent(
                sheet_name=path.stem,
                hidden=False,
                used_range=None,
                rows=[],
                cells=[],
                layout_text="",
            )
        ]

    max_cols = max(len(r) for r in raw_rows)
    rows_matrix: list[list[str]] = []
    cells_meta: list[CellMeta] = []
    grid_lines: list[str] = []

    for r_idx, raw_row in enumerate(raw_rows, start=1):
        row_vals: list[str] = []
        row_parts: list[str] = []
        for c_idx in range(1, max_cols + 1):
            val = raw_row[c_idx - 1].strip() if c_idx - 1 < len(raw_row) else ""
            row_vals.append(val)
            if val:
                ref = f"{get_column_letter(c_idx)}{r_idx}"
                is_num_text = bool(_NUM_TEXT_RE.match(val))
                cells_meta.append(
                    CellMeta(
                        ref=ref,
                        value=val,
                        raw_type="string",
                        is_date_serial=False,
                        is_number_as_text=is_num_text,
                    )
                )
                escaped = val.replace('"', '\\"')
                row_parts.append(f'{ref}: "{escaped}"')
        rows_matrix.append(row_vals)
        if row_parts:
            grid_lines.append(" | ".join(row_parts))

    used_range = f"A1:{get_column_letter(max_cols)}{len(raw_rows)}" if max_cols > 0 else None
    return [
        SheetContent(
            sheet_name=path.stem,
            hidden=False,
            used_range=used_range,
            rows=rows_matrix,
            cells=cells_meta,
            layout_text="\n".join(grid_lines),
        )
    ]
