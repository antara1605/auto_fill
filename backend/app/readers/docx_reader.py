from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from docx import Document
from docx.document import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.readers.common import (
    OCRLine,
    OCRTable,
    PageContent,
    convert_with_soffice,
    format_markdown_table,
)


def _iter_block_items(doc: DocxDocument) -> Iterator[Paragraph | Table]:
    """Yield paragraphs and tables in exact document body order."""
    parent_elm = doc.element.body
    for child in parent_elm.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield Table(child, doc)


def read_docx(path: Path, work_dir: Path | None = None) -> list[PageContent]:
    """Read a .docx (or .doc via soffice) into PageContent preserving document order."""
    if not path.is_file():
        raise FileNotFoundError(f"Source file not found: {path}")

    ext = path.suffix.lower()
    target = path
    if ext == ".doc":
        conv_dir = work_dir or (path.parent / "_converted")
        target = convert_with_soffice(path, "docx", conv_dir)
    elif ext != ".docx":
        raise ValueError(f"Unsupported extension for docx_reader: {ext}")

    doc = Document(str(target))
    lines: list[OCRLine] = []
    tables: list[OCRTable] = []
    layout_parts: list[str] = []
    y_cursor = 0.0

    for item in _iter_block_items(doc):
        if isinstance(item, Paragraph):
            txt = item.text.strip()
            if not txt:
                continue
            lines.append(
                OCRLine(
                    text=txt,
                    bbox=[0.0, y_cursor, 500.0, y_cursor + 14.0],
                    conf=1.0,
                )
            )
            layout_parts.append(txt)
            y_cursor += 18.0
        elif isinstance(item, Table):
            rows_cells: list[list[str]] = []
            for row in item.rows:
                row_vals = [" ".join(cell.text.split()) for cell in row.cells]
                if any(row_vals):
                    rows_cells.append(row_vals)
            if rows_cells:
                tbl = OCRTable(
                    bbox=[0.0, y_cursor, 500.0, y_cursor + 18.0 * len(rows_cells)],
                    cells=rows_cells,
                )
                tables.append(tbl)
                layout_parts.append(format_markdown_table(rows_cells))
                y_cursor += 18.0 * len(rows_cells) + 8.0

    return [
        PageContent(
            page_no=1,
            image_path=None,
            lines=lines,
            tables=tables,
            layout_text="\n".join(layout_parts),
        )
    ]
