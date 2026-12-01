from __future__ import annotations

from datetime import date
from pathlib import Path

import fitz
import openpyxl
from docx import Document
from PIL import Image, ImageDraw

from app.readers import docx_reader, pdf_ocr, xlsx_reader


class _FakeOCREngine:
    def __init__(self, texts_and_boxes: list[tuple[str, list[int]]]) -> None:
        self._items = texts_and_boxes

    def predict(self, img: object) -> list[dict]:
        return [
            {
                "rec_texts": [t for t, _ in self._items],
                "rec_scores": [0.97 for _ in self._items],
                "rec_boxes": [b for _, b in self._items],
            }
        ]


def test_pdf_native_text_and_layout(tmp_path: Path) -> None:
    pdf_path = tmp_path / "native.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((50, 80), "Applicant Name:", fontsize=12)
    page.insert_text((200, 80), "Rahul Sen", fontsize=12)
    page.insert_text((50, 120), "PAN Number: ABCDE1234F | Mobile: 9876543210", fontsize=12)
    doc.save(pdf_path)
    doc.close()

    render_dir = tmp_path / "renders"
    pages = pdf_ocr.read_pdf(pdf_path, render_dir=render_dir)
    assert len(pages) == 1
    p = pages[0]
    assert p.page_no == 1
    assert p.image_path is not None and Path(p.image_path).is_file()
    assert len(p.lines) >= 2
    assert all(len(ln.bbox) == 4 for ln in p.lines)
    assert "Applicant Name: | Rahul Sen" in p.layout_text
    assert "ABCDE1234F" in p.layout_text


def test_pdf_scanned_ocr_and_image_upload(tmp_path: Path) -> None:
    img_path = tmp_path / "scan.png"
    img = Image.new("RGB", (600, 300), "white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 30), "Name: Priya Roy", fill="black")
    img.save(img_path)

    # Create a scanned (image-only) PDF without a text layer
    scanned_pdf = tmp_path / "scanned.pdf"
    doc = fitz.open()
    page = doc.new_page(width=600, height=300)
    page.insert_image(fitz.Rect(0, 0, 600, 300), filename=str(img_path))
    doc.save(scanned_pdf)
    doc.close()

    fake_ocr = _FakeOCREngine(
        [
            ("Name:", [20, 40, 120, 80]),
            ("Priya Roy", [150, 40, 320, 80]),
            ("DOB: 1995-04-12", [20, 120, 260, 160]),
        ]
    )

    pdf_pages = pdf_ocr.read_pdf(scanned_pdf, render_dir=tmp_path / "renders", ocr_engine=fake_ocr)
    assert len(pdf_pages) == 1
    assert "Name: | Priya Roy" in pdf_pages[0].layout_text
    assert len(pdf_pages[0].lines) == 3

    img_pages = pdf_ocr.read_pdf(img_path, ocr_engine=fake_ocr)
    assert len(img_pages) == 1
    assert img_pages[0].page_no == 1
    assert "Priya Roy" in img_pages[0].layout_text


def test_docx_reader_order_and_doc_conversion(tmp_path: Path, monkeypatch: object) -> None:
    docx_path = tmp_path / "source.docx"
    doc = Document()
    doc.add_paragraph("Personal Information")
    tbl = doc.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Field"
    tbl.cell(0, 1).text = "Value"
    tbl.cell(1, 0).text = "Full Name"
    tbl.cell(1, 1).text = "Rahul Sen"
    doc.add_paragraph("End of Document")
    doc.save(docx_path)

    pages = docx_reader.read_docx(docx_path)
    assert len(pages) == 1
    layout = pages[0].layout_text
    assert layout.index("Personal Information") < layout.index("| Full Name | Rahul Sen |") < layout.index("End of Document")
    assert len(pages[0].tables) == 1

    # Verify .doc conversion hook calls soffice helper cleanly
    doc_path = tmp_path / "legacy.doc"
    doc_path.write_bytes(b"fake doc")
    monkeypatch.setattr(docx_reader, "convert_with_soffice", lambda inp, ext, out_dir: docx_path)  # type: ignore[attr-defined]
    converted_pages = docx_reader.read_docx(doc_path, work_dir=tmp_path / "conv")
    assert "Rahul Sen" in converted_pages[0].layout_text


def test_xlsx_reader_merged_hidden_serial_date_and_num_text(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "source.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Main"
    ws.merge_cells("A1:B1")
    ws["A1"] = "Applicant Details"
    ws["A2"] = "Name"
    ws["B2"] = "Rahul"
    ws["A3"] = "DOB"
    ws["B3"] = 34700  # Excel serial date (1995-01-01)
    ws["B3"].number_format = "yyyy-mm-dd"
    ws["A4"] = "Account"
    ws["B4"] = "00123456"
    ws["B4"].number_format = "@"
    ws["A5"] = "Issue Date"
    ws["B5"] = 45321  # Unformatted Excel serial date (2024-01-30)

    hidden_ws = wb.create_sheet("SecretMeta")
    hidden_ws.sheet_state = "hidden"
    hidden_ws["A1"] = "InternalCode"
    hidden_ws["B1"] = date(2026, 12, 1)
    wb.save(xlsx_path)
    wb.close()

    sheets = xlsx_reader.read_xlsx(xlsx_path)
    assert len(sheets) == 2

    main_sheet = sheets[0]
    assert main_sheet.hidden is False
    assert main_sheet.used_range == "A1:B5"
    # Merged A1:B1 propagated to B1
    assert 'A1: "Applicant Details" | B1: "Applicant Details"' in main_sheet.layout_text
    assert 'A2: "Name" | B2: "Rahul"' in main_sheet.layout_text

    by_ref = {c.ref: c for c in main_sheet.cells}
    assert by_ref["B3"].is_date_serial is True
    assert by_ref["B3"].value == "1995-01-01"
    assert by_ref["B4"].is_number_as_text is True
    assert by_ref["B4"].value == "00123456"
    assert by_ref["B5"].is_date_serial is True
    assert by_ref["B5"].value == "2024-01-30"

    sec_sheet = sheets[1]
    assert sec_sheet.hidden is True
    assert 'A1: "InternalCode" | B1: "2026-12-01"' in sec_sheet.layout_text
