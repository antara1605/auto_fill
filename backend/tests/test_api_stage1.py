from __future__ import annotations

import json
from pathlib import Path

import fitz
import openpyxl
from docx import Document
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.config import Settings
from app.main import create_app


class _FakeOCR:
    def predict(self, img: object) -> list[dict]:
        return [
            {
                "rec_texts": ["Applicant:", "Rahul Sen", "PAN: ABCDE1234F"],
                "rec_scores": [0.98, 0.96, 0.99],
                "rec_boxes": [[20, 20, 120, 50], [140, 20, 280, 50], [20, 70, 260, 100]],
            }
        ]


def test_stage1_session_and_sources_acceptance(tmp_path: Path) -> None:
    cfg = Settings(_env_file=None, autofill_data_dir=str(tmp_path / "data"), openai_api_key="")
    app = create_app(cfg)
    app.state.ocr_engine = _FakeOCR()
    client = TestClient(app)

    # 1. Create session
    resp = client.post("/api/sessions")
    assert resp.status_code == 200
    session_id = resp.json()["session_id"]

    # Build scanned PDF, DOCX, and XLSX in tmp_path
    img_path = tmp_path / "scan.png"
    img = Image.new("RGB", (400, 200), "white")
    ImageDraw.Draw(img).text((10, 10), "scan", fill="black")
    img.save(img_path)

    scanned_pdf = tmp_path / "id_scan.pdf"
    pdf_doc = fitz.open()
    pg = pdf_doc.new_page(width=400, height=200)
    pg.insert_image(fitz.Rect(0, 0, 400, 200), filename=str(img_path))
    pdf_doc.save(scanned_pdf)
    pdf_doc.close()

    docx_path = tmp_path / "profile.docx"
    d = Document()
    d.add_paragraph("Address: 12 Park Street, Kolkata")
    d.save(docx_path)

    xlsx_path = tmp_path / "details.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws["A1"] = "Name"
    ws["B1"] = "Rahul"
    wb.save(xlsx_path)
    wb.close()

    # 2. Upload all three files
    upload_resp = client.post(
        f"/api/sessions/{session_id}/sources",
        files=[
            ("files", ("id_scan.pdf", scanned_pdf.read_bytes(), "application/pdf")),
            (
                "files",
                (
                    "profile.docx",
                    docx_path.read_bytes(),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                ),
            ),
            (
                "files",
                (
                    "details.xlsx",
                    xlsx_path.read_bytes(),
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                ),
            ),
        ],
    )
    assert upload_resp.status_code == 200
    sources = upload_resp.json()["sources"]
    assert len(sources) == 3

    by_name = {s["filename"]: s for s in sources}
    assert "Applicant: | Rahul Sen" in by_name["id_scan.pdf"]["layout_text"]
    assert "12 Park Street, Kolkata" in by_name["profile.docx"]["layout_text"]
    assert 'A1: "Name" | B1: "Rahul"' in by_name["details.xlsx"]["layout_text"]

    # 3. GET /sources
    list_resp = client.get(f"/api/sessions/{session_id}/sources")
    assert list_resp.status_code == 200
    listed = {s["filename"]: s for s in list_resp.json()["sources"]}
    assert listed["id_scan.pdf"]["page_count"] == 1
    assert listed["id_scan.pdf"]["status"] == "ready"
    assert listed["profile.docx"]["status"] == "ready"
    assert listed["details.xlsx"]["status"] == "ready"

    # 4. Verify logs preserve bboxes and cell refs
    logs_dir = Path(cfg.data_dir) / session_id / "logs"
    pdf_log = json.loads((logs_dir / "source_id_scan.json").read_text(encoding="utf-8"))
    assert len(pdf_log["data"]["pages"][0]["lines"][0]["bbox"]) == 4
    xlsx_log = json.loads((logs_dir / "source_details.json").read_text(encoding="utf-8"))
    assert xlsx_log["data"]["sheets"][0]["cells"][0]["ref"] == "A1"
