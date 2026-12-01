from __future__ import annotations

import json
from pathlib import Path

import fitz
import httpx
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.config import Settings
from app.llm import LLM
from app.main import create_app


class _AadhaarPanFakeOCR:
    def __init__(self) -> None:
        self._call = 0

    def predict(self, img: object) -> list[dict]:
        self._call += 1
        if self._call == 1:
            return [
                {
                    "rec_texts": [
                        "Government of India Aadhaar",
                        "Name: Rahul Sen",
                        "DOB: 15/05/1995",
                        "Aadhaar No: 1234 5678 9012",
                        "Address: 12 Park Street, Kolkata, West Bengal 700016",
                    ],
                    "rec_scores": [0.97, 0.96, 0.95, 0.98, 0.93],
                    "rec_boxes": [
                        [20, 10, 320, 35],
                        [20, 45, 220, 70],
                        [20, 80, 200, 105],
                        [20, 115, 290, 140],
                        [20, 150, 480, 180],
                    ],
                }
            ]
        return [
            {
                "rec_texts": [
                    "Income Tax Department PAN Card",
                    "Name: Rahull Sen",
                    "DOB: 1995-05-15",
                    "PAN: ABCDE1234F",
                ],
                "rec_scores": [0.98, 0.91, 0.96, 0.99],
                "rec_boxes": [
                    [20, 10, 340, 35],
                    [20, 45, 220, 70],
                    [20, 80, 210, 105],
                    [20, 115, 240, 140],
                ],
            }
        ]


def _make_mock_llm(log_path: Path | None = None) -> LLM:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        user_msg = str(payload["messages"][1]["content"])
        schema_name = payload.get("response_format", {}).get("json_schema", {}).get("name", "")

        if schema_name == "ClassificationResult":
            doc_type = "aadhaar" if "Aadhaar" in user_msg else "pan"
            body = {"doc_type": doc_type, "confidence": 0.97, "rationale": "Matched header"}
        elif "1234 5678 9012" in user_msg:
            body = {
                "facts": [
                    {
                        "label_in_doc": "Name",
                        "value": "Rahul Sen",
                        "semantic_type": "person.full_name",
                        "data_type": "string",
                        "confidence": 0.96,
                        "snippet": "Name: Rahul Sen",
                    },
                    {
                        "label_in_doc": "DOB",
                        "value": "15/05/1995",
                        "semantic_type": "person.dob",
                        "data_type": "date",
                        "confidence": 0.95,
                        "snippet": "DOB: 15/05/1995",
                    },
                    {
                        "label_in_doc": "Aadhaar No",
                        "value": "1234 5678 9012",
                        "semantic_type": "id.aadhaar",
                        "data_type": "string",
                        "confidence": 0.98,
                        "snippet": "Aadhaar No: 1234 5678 9012",
                    },
                    {
                        "label_in_doc": "Address",
                        "value": "12 Park Street, Kolkata, West Bengal 700016",
                        "semantic_type": "address.line1",
                        "data_type": "string",
                        "confidence": 0.93,
                        "snippet": "Address: 12 Park Street, Kolkata, West Bengal 700016",
                    },
                ]
            }
        else:
            body = {
                "facts": [
                    {
                        "label_in_doc": "Name",
                        "value": "Rahull Sen",
                        "semantic_type": "person.full_name",
                        "data_type": "string",
                        "confidence": 0.91,
                        "snippet": "Name: Rahull Sen",
                    },
                    {
                        "label_in_doc": "DOB",
                        "value": "1995-05-15",
                        "semantic_type": "person.dob",
                        "data_type": "date",
                        "confidence": 0.96,
                        "snippet": "DOB: 1995-05-15",
                    },
                    {
                        "label_in_doc": "PAN",
                        "value": "ABCDE1234F",
                        "semantic_type": "id.pan",
                        "data_type": "string",
                        "confidence": 0.99,
                        "snippet": "PAN: ABCDE1234F",
                    },
                ]
            }

        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(body)}}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 30, "total_tokens": 70},
            },
        )

    return LLM(
        settings=Settings(_env_file=None, openai_api_key="sk-mock", llm_model="gpt-4o-mini"),
        log_path=log_path,
        backoff_base_s=0.0,
        transport=httpx.MockTransport(handler),
    )


def _make_blank_scan_pdf(path: Path, tmp_img: Path) -> None:
    img = Image.new("RGB", (520, 220), "white")
    ImageDraw.Draw(img).text((10, 10), "scan", fill="black")
    img.save(tmp_img)
    doc = fitz.open()
    pg = doc.new_page(width=520, height=220)
    pg.insert_image(fitz.Rect(0, 0, 520, 220), filename=str(tmp_img))
    doc.save(path)
    doc.close()


def test_stage2_aadhaar_and_pan_profile_acceptance(tmp_path: Path) -> None:
    cfg = Settings(_env_file=None, autofill_data_dir=str(tmp_path / "data"), openai_api_key="sk-mock")
    app = create_app(cfg)
    app.state.ocr_engine = _AadhaarPanFakeOCR()
    app.state.llm = _make_mock_llm()
    client = TestClient(app)

    sid = client.post("/api/sessions").json()["session_id"]

    aadhaar_pdf = tmp_path / "aadhaar_scan.pdf"
    pan_pdf = tmp_path / "pan_scan.pdf"
    _make_blank_scan_pdf(aadhaar_pdf, tmp_path / "a.png")
    _make_blank_scan_pdf(pan_pdf, tmp_path / "p.png")

    up = client.post(
        f"/api/sessions/{sid}/sources",
        files=[
            ("files", ("aadhaar_scan.pdf", aadhaar_pdf.read_bytes(), "application/pdf")),
            ("files", ("pan_scan.pdf", pan_pdf.read_bytes(), "application/pdf")),
        ],
    )
    assert up.status_code == 200

    ext = client.post(f"/api/sessions/{sid}/extract")
    assert ext.status_code == 200
    data = ext.json()
    assert len(data["profiles"]) == 1

    profile = data["profiles"][0]
    by_sem = {f["semantic_type"]: f for f in profile["facts"]}
    assert by_sem["person.full_name"]["value"] == "Rahul Sen"
    assert by_sem["person.dob"]["value"] == "1995-05-15"
    assert by_sem["id.aadhaar"]["value"] == "1234 5678 9012"
    assert by_sem["id.pan"]["value"] == "ABCDE1234F"
    assert by_sem["address.pincode"]["value"] == "700016"
    assert by_sem["address.state"]["value"] == "West Bengal"
    assert by_sem["address.city"]["value"] == "Kolkata"
    assert by_sem["id.pan"]["source"]["bbox"] is not None
    assert by_sem["id.aadhaar"]["source"]["bbox"] is not None

    # Name conflict flagged between Rahul Sen and Rahull Sen; same DOB (15/05/1995 vs 1995-05-15) NOT flagged
    assert len(profile["conflicts"]) == 1
    assert profile["conflicts"][0]["semantic_type"] == "person.full_name"
    assert profile["conflicts"][0]["conflict"] is True
    assert len(profile["conflicts"][0]["candidates"]) == 2

    # GET /profile returns persisted profile
    got = client.get(f"/api/sessions/{sid}/profile")
    assert got.status_code == 200
    assert got.json()["profiles"][0]["id"] == profile["id"]

    # PATCH /profile/facts/{fact_id} manually updates value and resolves conflict
    name_fact_id = by_sem["person.full_name"]["id"]
    patched = client.patch(
        f"/api/sessions/{sid}/profile/facts/{name_fact_id}",
        json={"value": "Rahul Kumar Sen", "resolve_conflict": True},
    )
    assert patched.status_code == 200
    patched_profile = patched.json()["profiles"][0]
    assert patched_profile["name"] == "Rahul Kumar Sen"
    assert patched_profile["conflicts"] == []
