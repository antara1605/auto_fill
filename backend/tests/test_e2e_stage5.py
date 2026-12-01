from __future__ import annotations

import json
import os
import time
from pathlib import Path

import fitz
import httpx
import openpyxl
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.config import Settings
from app.llm import LLM
from app.main import MAX_UPLOAD_BYTES, create_app
from app.store import cleanup_old_sessions, mask_pii


class _E2ESourceAndFormOCR:
    def __init__(self) -> None:
        self._calls = 0

    def predict(self, img: object) -> list[dict]:
        self._calls += 1
        if self._calls == 1:
            # Aadhaar scan
            return [
                {
                    "rec_texts": [
                        "Government of India Aadhaar",
                        "Name: Rahul Sen",
                        "DOB: 15/05/1995",
                        "Address: 12 Park Street, Kolkata, West Bengal 700016",
                    ],
                    "rec_scores": [0.98, 0.96, 0.95, 0.94],
                    "rec_boxes": [
                        [20, 10, 300, 35],
                        [20, 45, 220, 70],
                        [20, 80, 200, 105],
                        [20, 115, 460, 145],
                    ],
                }
            ]
        if self._calls == 2:
            # PAN scan
            return [
                {
                    "rec_texts": [
                        "Income Tax Department PAN",
                        "Name: Rahul Sen",
                        "PAN: ABCDE1234F",
                    ],
                    "rec_scores": [0.98, 0.96, 0.99],
                    "rec_boxes": [
                        [20, 10, 300, 35],
                        [20, 45, 220, 70],
                        [20, 80, 240, 105],
                    ],
                }
            ]
        # Blank flat form OCR
        return [
            {
                "rec_texts": ["Applicant Name:", "PAN:", "Signature:"],
                "rec_scores": [0.97, 0.97, 0.98],
                "rec_boxes": [
                    [30, 80, 150, 105],
                    [30, 160, 90, 185],
                    [30, 240, 130, 265],
                ],
            }
        ]


def _make_mock_llm() -> LLM:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        user_msg = str(payload["messages"][1]["content"])
        schema_name = payload.get("response_format", {}).get("json_schema", {}).get("name", "")

        if schema_name == "ClassificationResult":
            doc_type = "aadhaar" if "Aadhaar" in user_msg else ("pan" if "PAN" in user_msg else "spreadsheet_records")
            body = {"doc_type": doc_type, "confidence": 0.97, "rationale": "Matched"}
        elif schema_name == "_LLMExtractedFactsPayload":
            if "12 Park Street" in user_msg:
                body = {
                    "facts": [
                        {"label_in_doc": "Name", "value": "Rahul Sen", "semantic_type": "person.full_name", "data_type": "string", "confidence": 0.96, "snippet": "Name: Rahul Sen"},
                        {"label_in_doc": "DOB", "value": "15/05/1995", "semantic_type": "person.dob", "data_type": "date", "confidence": 0.95, "snippet": "DOB: 15/05/1995"},
                        {"label_in_doc": "Address", "value": "12 Park Street, Kolkata, West Bengal 700016", "semantic_type": "address.line1", "data_type": "string", "confidence": 0.94, "snippet": "Address: 12 Park Street, Kolkata, West Bengal 700016"},
                    ]
                }
            elif "ABCDE1234F" in user_msg:
                body = {
                    "facts": [
                        {"label_in_doc": "Name", "value": "Rahul Sen", "semantic_type": "person.full_name", "data_type": "string", "confidence": 0.96, "snippet": "Name: Rahul Sen"},
                        {"label_in_doc": "PAN", "value": "ABCDE1234F", "semantic_type": "id.pan", "data_type": "string", "confidence": 0.99, "snippet": "PAN: ABCDE1234F"},
                    ]
                }
            else:
                body = {
                    "facts": [
                        {"label_in_doc": "Full Name", "value": "Anita Das", "semantic_type": "person.full_name", "data_type": "string", "confidence": 0.98, "snippet": "Full Name: Anita Das"},
                        {"label_in_doc": "Email", "value": "anita@example.com", "semantic_type": "contact.email", "data_type": "string", "confidence": 0.98, "snippet": "Email: anita@example.com"},
                    ]
                }
        elif schema_name == "_SOMResponse":
            body = {
                "fields": [
                    {"box_index": 1, "label": "Applicant Name", "semantic_type": "person.full_name", "kind": "text"},
                    {"box_index": 2, "label": "PAN", "semantic_type": "id.pan", "kind": "text"},
                    {"box_index": 3, "label": "Signature", "semantic_type": "doc.signature", "kind": "signature", "skip": True, "skip_reason": "signature"},
                ]
            }
        else:
            body = {"mappings": []}

        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(body)}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            },
        )

    return LLM(
        settings=Settings(_env_file=None, openai_api_key="sk-mock", llm_model="gpt-4o-mini", vision_model="gpt-4o"),
        backoff_base_s=0.0,
        transport=httpx.MockTransport(handler),
    )


def _scan_pdf(pdf_path: Path, img_path: Path, draw_lines: bool = False) -> None:
    img = Image.new("RGB", (600, 320), "white")
    draw = ImageDraw.Draw(img)
    if draw_lines:
        draw.line([(170, 102), (460, 102)], fill="black", width=3)
        draw.line([(170, 182), (400, 182)], fill="black", width=3)
        draw.rectangle([170, 235, 380, 275], outline="black", width=2)
    else:
        draw.text((10, 10), "scan", fill="black")
    img.save(img_path)

    doc = fitz.open()
    pg = doc.new_page(width=600, height=320)
    pg.insert_image(fitz.Rect(0, 0, 600, 320), filename=str(img_path))
    doc.save(pdf_path)
    doc.close()


def test_e2e_aadhaar_pan_scans_to_flat_filled_pdf(tmp_path: Path) -> None:
    cfg = Settings(_env_file=None, autofill_data_dir=str(tmp_path / "data"), openai_api_key="sk-mock")
    app = create_app(cfg)
    app.state.ocr_engine = _E2ESourceAndFormOCR()
    app.state.llm = _make_mock_llm()
    client = TestClient(app)

    sid = client.post("/api/sessions").json()["session_id"]

    aadhaar = tmp_path / "aadhaar.pdf"
    pan = tmp_path / "pan.pdf"
    flat_form = tmp_path / "flat_form.pdf"
    _scan_pdf(aadhaar, tmp_path / "a.png", draw_lines=False)
    _scan_pdf(pan, tmp_path / "p.png", draw_lines=False)
    _scan_pdf(flat_form, tmp_path / "f.png", draw_lines=True)

    assert (
        client.post(
            f"/api/sessions/{sid}/sources",
            files=[
                ("files", ("aadhaar.pdf", aadhaar.read_bytes(), "application/pdf")),
                ("files", ("pan.pdf", pan.read_bytes(), "application/pdf")),
            ],
        ).status_code
        == 200
    )
    assert client.post(f"/api/sessions/{sid}/extract").status_code == 200
    assert (
        client.post(
            f"/api/sessions/{sid}/form",
            files={"file": ("flat_form.pdf", flat_form.read_bytes(), "application/pdf")},
        ).status_code
        == 200
    )
    assert client.post(f"/api/sessions/{sid}/map").status_code == 200

    fill_res = client.post(f"/api/sessions/{sid}/fill")
    assert fill_res.status_code == 200
    fill_json = fill_res.json()
    assert fill_json["filename"] == "flat_form_filled.pdf"

    prev_res = client.get(f"/api/sessions/{sid}/preview/1")
    assert prev_res.status_code == 200
    assert prev_res.content.startswith(b"\x89PNG")

    dl_res = client.get(fill_json["download_url"])
    assert dl_res.status_code == 200
    out_pdf = tmp_path / "downloaded.pdf"
    out_pdf.write_bytes(dl_res.content)
    with fitz.open(out_pdf) as check:
        txt = check[0].get_text("text")
        assert "Rahul Sen" in txt
        assert "ABCDE1234F" in txt


def test_e2e_xlsx_source_to_xlsx_form(tmp_path: Path) -> None:
    cfg = Settings(_env_file=None, autofill_data_dir=str(tmp_path / "data"), openai_api_key="sk-mock")
    app = create_app(cfg)
    app.state.llm = _make_mock_llm()
    client = TestClient(app)

    sid = client.post("/api/sessions").json()["session_id"]

    src_xlsx = tmp_path / "src.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws["A1"] = "Full Name"
    ws["B1"] = "Anita Das"
    ws["A2"] = "Email"
    ws["B2"] = "anita@example.com"
    wb.save(src_xlsx)
    wb.close()

    form_xlsx = tmp_path / "blank_form.xlsx"
    fwb = openpyxl.Workbook()
    fws = fwb.active
    fws["A1"] = "Full Name"
    fws["A2"] = "Email"
    fwb.save(form_xlsx)
    fwb.close()

    client.post(
        f"/api/sessions/{sid}/sources",
        files=[("files", ("src.xlsx", src_xlsx.read_bytes(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"))],
    )
    client.post(f"/api/sessions/{sid}/extract")
    client.post(
        f"/api/sessions/{sid}/form",
        files={"file": ("blank_form.xlsx", form_xlsx.read_bytes(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    client.post(f"/api/sessions/{sid}/map")
    fill_res = client.post(f"/api/sessions/{sid}/fill")
    assert fill_res.status_code == 200

    dl_res = client.get(fill_res.json()["download_url"])
    out_xlsx = tmp_path / "filled.xlsx"
    out_xlsx.write_bytes(dl_res.content)
    check_wb = openpyxl.load_workbook(out_xlsx)
    check_ws = check_wb.active
    assert check_ws["B1"].value == "Anita Das"
    assert check_ws["B2"].value == "anita@example.com"
    check_wb.close()


def test_polish_cleanup_size_limit_pii_mask_and_encrypted_pdf(tmp_path: Path) -> None:
    # 1. PII masking
    masked = mask_pii("Aadhaar 1234 5678 9012 and PAN ABCDE1234F")
    assert "1234 5678 9012" not in masked
    assert "ABCDE1234F" not in masked
    assert "XXXX XXXX 9012" in masked

    # 2. 24h cleanup
    data_dir = tmp_path / "data"
    old_dir = data_dir / "old_sess"
    new_dir = data_dir / "new_sess"
    old_dir.mkdir(parents=True)
    new_dir.mkdir(parents=True)
    old_time = time.time() - (26 * 3600)
    os.utime(old_dir, (old_time, old_time))
    deleted = cleanup_old_sessions(data_dir, max_age_hours=24.0)
    assert deleted == 1
    assert not old_dir.exists()
    assert new_dir.exists()

    # 3. 25 MB upload limit & password-protected PDF rejection
    cfg = Settings(_env_file=None, autofill_data_dir=str(data_dir), openai_api_key="")
    app = create_app(cfg)
    client = TestClient(app)
    sid = client.post("/api/sessions").json()["session_id"]

    oversized = b"0" * (MAX_UPLOAD_BYTES + 10)
    r_big = client.post(
        f"/api/sessions/{sid}/form",
        files={"file": ("big.pdf", oversized, "application/pdf")},
    )
    assert r_big.status_code == 413

    enc_pdf = tmp_path / "locked.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(enc_pdf, encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="secret")
    doc.close()
    r_enc = client.post(
        f"/api/sessions/{sid}/form",
        files={"file": ("locked.pdf", enc_pdf.read_bytes(), "application/pdf")},
    )
    assert r_enc.status_code == 400
    assert "password-protected" in r_enc.json()["detail"].lower()
