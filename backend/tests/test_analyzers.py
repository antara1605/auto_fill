from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import fitz
import httpx
import openpyxl
from docx import Document
from openpyxl.styles import Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
from PIL import Image, ImageDraw

from app.analyzers import analyze_form
from app.analyzers.xlsx_form import analyze_xlsx_detailed
from app.config import Settings
from app.llm import LLM


class _FlatFormFakeOCR:
    def predict(self, img: object) -> list[dict]:
        return [
            {
                "rec_texts": [
                    "Full Name:",
                    "PAN Number:",
                    "Agree Terms",
                    "Signature:",
                ],
                "rec_scores": [0.97, 0.96, 0.95, 0.98],
                "rec_boxes": [
                    [40, 82, 160, 108],
                    [40, 175, 170, 200],
                    [95, 252, 220, 276],
                    [40, 335, 150, 360],
                ],
            }
        ]


def _mock_llm(responder: Any) -> LLM:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        content = responder(payload)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(content)}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 25, "total_tokens": 75},
            },
        )

    return LLM(
        settings=Settings(_env_file=None, openai_api_key="sk-mock", llm_model="gpt-4o-mini", vision_model="gpt-4o"),
        backoff_base_s=0.0,
        transport=httpx.MockTransport(handler),
    )


def test_analyze_fillable_acroform_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "acro_form.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)

    page.insert_text((50, 80), "Applicant Name:", fontsize=11)
    w_name = fitz.Widget()
    w_name.field_name = "applicant_name"
    w_name.field_type = fitz.PDF_WIDGET_TYPE_TEXT
    w_name.rect = fitz.Rect(180, 65, 420, 88)
    w_name.text_maxlen = 50
    page.add_widget(w_name)

    page.insert_text((50, 130), "State:", fontsize=11)
    w_state = fitz.Widget()
    w_state.field_name = "state_select"
    w_state.field_type = fitz.PDF_WIDGET_TYPE_COMBOBOX
    w_state.choice_values = ["West Bengal", "Maharashtra", "Delhi"]
    w_state.rect = fitz.Rect(180, 115, 360, 138)
    page.add_widget(w_state)

    page.insert_text((50, 180), "I Agree:", fontsize=11)
    w_chk = fitz.Widget()
    w_chk.field_name = "agree_terms"
    w_chk.field_type = fitz.PDF_WIDGET_TYPE_CHECKBOX
    w_chk.rect = fitz.Rect(180, 168, 198, 186)
    page.add_widget(w_chk)

    page.insert_text((50, 230), "Gender:", fontsize=11)
    page.insert_text((170, 230), "Male", fontsize=10)
    r1 = fitz.Widget()
    r1.field_name = "gender_choice"
    r1.field_type = fitz.PDF_WIDGET_TYPE_RADIOBUTTON
    r1.button_caption = "Male"
    r1.rect = fitz.Rect(210, 218, 226, 234)
    page.add_widget(r1)

    page.insert_text((250, 230), "Female", fontsize=10)
    r2 = fitz.Widget()
    r2.field_name = "gender_choice"
    r2.field_type = fitz.PDF_WIDGET_TYPE_RADIOBUTTON
    r2.button_caption = "Female"
    r2.rect = fitz.Rect(295, 218, 311, 234)
    page.add_widget(r2)

    doc.save(pdf_path)
    doc.close()

    logs_dir = tmp_path / "logs"
    fields = analyze_form(pdf_path, logs_dir=logs_dir)
    by_acro = {f.location.get("acro_name"): f for f in fields}

    assert by_acro["applicant_name"].semantic_type == "person.full_name"
    assert by_acro["applicant_name"].max_len == 50
    assert by_acro["state_select"].kind == "dropdown"
    assert by_acro["state_select"].options == ["West Bengal", "Maharashtra", "Delhi"]
    assert by_acro["agree_terms"].kind == "checkbox"
    assert by_acro["gender_choice"].kind == "radio"
    assert by_acro["gender_choice"].options == ["Male", "Female"]
    assert "option_bboxes" in by_acro["gender_choice"].location
    assert (logs_dir / "form_preview_page_1.png").is_file()


def test_analyze_flat_scanned_pdf_som_and_parallel_pages(tmp_path: Path) -> None:
    img_path = tmp_path / "flat_page.png"
    img = Image.new("RGB", (700, 450), "white")
    draw = ImageDraw.Draw(img)
    # 1. Long horizontal line for Full Name
    draw.line([(180, 108), (520, 108)], fill="black", width=3)
    # 2. Comb of 5 boxes for PAN/code
    for i in range(5):
        x0 = 190 + i * 34
        draw.rectangle([x0, 170, x0 + 28, 204], outline="black", width=2)
    # 3. Checkbox square
    draw.rectangle([50, 250, 74, 274], outline="black", width=2)
    # 4. Signature box
    draw.rectangle([180, 320, 420, 380], outline="black", width=2)
    img.save(img_path)

    flat_pdf = tmp_path / "flat_2page.pdf"
    doc = fitz.open()
    for _ in range(2):
        pg = doc.new_page(width=700, height=450)
        pg.insert_image(fitz.Rect(0, 0, 700, 450), filename=str(img_path))
    doc.save(flat_pdf)
    doc.close()

    def responder(payload: dict) -> dict:
        return {
            "fields": [
                {
                    "box_index": 1,
                    "label": "Full Name",
                    "semantic_type": "person.full_name",
                    "kind": "text",
                },
                {
                    "box_index": 2,
                    "label": "Code",
                    "semantic_type": "other:code",
                    "kind": "comb",
                    "max_len": 5,
                },
                {
                    "box_index": 3,
                    "label": "Agree Terms",
                    "semantic_type": "other:agree_terms",
                    "kind": "checkbox",
                },
                {
                    "box_index": 4,
                    "label": "Applicant Signature",
                    "semantic_type": "doc.signature",
                    "kind": "signature",
                    "skip": True,
                    "skip_reason": "signature",
                },
            ]
        }

    logs_dir = tmp_path / "logs"
    fields = analyze_form(
        flat_pdf,
        llm=_mock_llm(responder),
        ocr_engine=_FlatFormFakeOCR(),
        logs_dir=logs_dir,
    )
    assert len(fields) >= 6  # across 2 pages
    assert (logs_dir / "form_som_page_1.png").is_file()
    assert (logs_dir / "form_som_page_2.png").is_file()
    assert (logs_dir / "form_preview_page_1.png").is_file()
    assert (logs_dir / "form_preview_page_2.png").is_file()
    assert any(f.kind == "comb" and f.max_len == 5 for f in fields)
    assert any(f.kind == "signature" and f.skip is True for f in fields)


def test_analyze_docx_form_tables_underscores_and_placeholders(tmp_path: Path) -> None:
    docx_path = tmp_path / "blank_form.docx"
    doc = Document()
    doc.add_heading("KYC Application", level=1)
    doc.add_paragraph("Full Name: ______________________")
    doc.add_paragraph("Email: {{email_address}}")
    doc.add_paragraph("Consent: ☐ I agree to terms")
    tbl = doc.add_table(rows=3, cols=2)
    tbl.cell(0, 0).text = "PAN Number"
    tbl.cell(0, 1).text = ""
    tbl.cell(1, 0).text = "Date of Birth"
    tbl.cell(1, 1).text = ""
    tbl.cell(2, 0).text = "Applicant Signature"
    tbl.cell(2, 1).text = ""
    doc.save(docx_path)

    fields = analyze_form(docx_path)
    assert len(fields) >= 6
    by_sem = {f.semantic_type: f for f in fields}
    assert "person.full_name" in by_sem
    assert "contact.email" in by_sem
    assert "id.pan" in by_sem
    assert "person.dob" in by_sem
    assert by_sem["person.dob"].kind == "date"
    assert by_sem["doc.signature"].skip is True
    assert any(f.kind == "checkbox" for f in fields)
    assert all("locator" in f.location for f in fields)


def test_analyze_xlsx_form_and_table_target(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "form_and_table.xlsx"
    wb = openpyxl.Workbook()

    # Sheet 1: Form layout with validation, border styling, formula, protection
    ws1 = wb.active
    ws1.title = "ApplicationForm"
    ws1["A1"] = "Full Name"
    ws1["B1"].border = Border(bottom=Side(style="thin"))
    ws1["A2"] = "Gender"
    dv = DataValidation(type="list", formula1='"Male,Female,Other"', allow_blank=True)
    ws1.add_data_validation(dv)
    dv.add("B2")
    ws1["A3"] = "Age"
    ws1["B3"] = 30
    ws1["A4"] = "Score Total"
    ws1["B4"] = "=SUM(B3:B3)"
    ws1.protection.sheet = True

    # Sheet 2: Table layout (header row + empty rows)
    ws2 = wb.create_sheet("Dependents")
    ws2["A1"] = "Full Name"
    ws2["B1"] = "Date of Birth"
    ws2["C1"] = "Mobile"

    wb.save(xlsx_path)
    wb.close()

    report = analyze_xlsx_detailed(xlsx_path)
    assert "ApplicationForm" in report.protected_sheets
    assert len(report.table_targets) == 1
    tt = report.table_targets[0]
    assert tt.sheet == "Dependents"
    assert tt.header_row == 1
    assert tt.first_empty_row == 2
    assert len(tt.columns) == 3

    by_cell = {(f.location["sheet"], f.location["cell"]): f for f in report.fields}
    assert by_cell[("ApplicationForm", "B1")].semantic_type == "person.full_name"
    assert by_cell[("ApplicationForm", "B2")].kind == "dropdown"
    assert by_cell[("ApplicationForm", "B2")].options == ["Male", "Female", "Other"]
    assert by_cell[("ApplicationForm", "B4")].skip is True
    assert by_cell[("ApplicationForm", "B4")].skip_reason == "formula"
