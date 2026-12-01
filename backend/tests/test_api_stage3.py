from __future__ import annotations

from pathlib import Path

import fitz
import openpyxl
from docx import Document
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_stage3_form_endpoints_and_previews(tmp_path: Path) -> None:
    cfg = Settings(_env_file=None, autofill_data_dir=str(tmp_path / "data"), openai_api_key="")
    app = create_app(cfg)
    client = TestClient(app)

    # 1. Fillable PDF form
    sid1 = client.post("/api/sessions").json()["session_id"]
    pdf_path = tmp_path / "acro.pdf"
    doc = fitz.open()
    page = doc.new_page(width=500, height=300)
    page.insert_text((40, 60), "Full Name:", fontsize=11)
    w = fitz.Widget()
    w.field_name = "full_name"
    w.field_type = fitz.PDF_WIDGET_TYPE_TEXT
    w.rect = fitz.Rect(150, 45, 350, 68)
    page.add_widget(w)
    doc.save(pdf_path)
    doc.close()

    res_pdf = client.post(
        f"/api/sessions/{sid1}/form",
        files={"file": ("acro.pdf", pdf_path.read_bytes(), "application/pdf")},
    )
    assert res_pdf.status_code == 200
    body1 = res_pdf.json()
    assert len(body1["fields"]) == 1
    fid = body1["fields"][0]["id"]

    # GET fields
    got_fields = client.get(f"/api/sessions/{sid1}/form/fields")
    assert got_fields.status_code == 200
    assert got_fields.json()["fields"][0]["semantic_type"] == "person.full_name"

    # PATCH field
    patched = client.patch(
        f"/api/sessions/{sid1}/form/fields/{fid}",
        json={"label": "Applicant Full Name", "skip": False},
    )
    assert patched.status_code == 200
    assert patched.json()["fields"][0]["label"] == "Applicant Full Name"

    # GET preview PNG
    prev1 = client.get(f"/api/sessions/{sid1}/form/preview/1")
    assert prev1.status_code == 200
    assert prev1.headers["content-type"] == "image/png"
    assert prev1.content.startswith(b"\x89PNG")
    assert (Path(cfg.data_dir) / sid1 / "logs" / "form_preview_page_1.png").is_file()

    # 2. DOCX form + preview
    sid2 = client.post("/api/sessions").json()["session_id"]
    docx_path = tmp_path / "form.docx"
    d = Document()
    d.add_paragraph("Mobile Number: ____________")
    d.save(docx_path)
    res_docx = client.post(
        f"/api/sessions/{sid2}/form",
        files={
            "file": (
                "form.docx",
                docx_path.read_bytes(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert res_docx.status_code == 200
    assert len(res_docx.json()["fields"]) == 1
    prev2 = client.get(f"/api/sessions/{sid2}/form/preview/1")
    assert prev2.status_code == 200
    assert prev2.content.startswith(b"\x89PNG")

    # 3. XLSX form + preview
    sid3 = client.post("/api/sessions").json()["session_id"]
    xlsx_path = tmp_path / "form.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws["A1"] = "Email"
    wb.save(xlsx_path)
    wb.close()
    res_xlsx = client.post(
        f"/api/sessions/{sid3}/form",
        files={
            "file": (
                "form.xlsx",
                xlsx_path.read_bytes(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert res_xlsx.status_code == 200
    assert res_xlsx.json()["fields"][0]["semantic_type"] == "contact.email"
    prev3 = client.get(f"/api/sessions/{sid3}/form/preview/1")
    assert prev3.status_code == 200
    assert prev3.content.startswith(b"\x89PNG")
