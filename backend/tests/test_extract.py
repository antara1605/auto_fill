from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from app.config import Settings
from app.extract.classifier import ClassificationResult, classify_document
from app.extract.facts import chunk_layout_text, extract_facts, extract_sheet_profiles
from app.extract.merge import merge_facts
from app.llm import LLM
from app.models import Fact, SourceRef
from app.readers.common import CellMeta, OCRLine, PageContent, SheetContent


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


def test_classifier_uses_first_page_only() -> None:
    seen_prompts: list[str] = []

    def responder(payload: dict) -> dict:
        seen_prompts.append(payload["messages"][1]["content"])
        return {"doc_type": "aadhaar", "confidence": 0.96, "rationale": "UIDAI header"}

    llm = _mock_llm(responder)
    res = classify_document("Government of India | Aadhaar | 1234 5678 9012", llm=llm, file_type="pdf")
    assert isinstance(res, ClassificationResult)
    assert res.doc_type == "aadhaar"
    assert "Aadhaar" in seen_prompts[0]


def test_extract_facts_bbox_grounding_and_chunking() -> None:
    long_text = "\n".join(f"Line {i}: padding text for chunking test" for i in range(120))
    chunks = chunk_layout_text(long_text, max_chars=500, overlap=80)
    assert len(chunks) >= 3

    def responder(payload: dict) -> dict:
        return {
            "facts": [
                {
                    "label_in_doc": "Name",
                    "value": "Rahul Sen",
                    "semantic_type": "person.full_name",
                    "data_type": "string",
                    "confidence": 0.94,
                    "snippet": "Name: Rahul Sen",
                },
                {
                    "label_in_doc": "Blood Group",
                    "value": "O+",
                    "semantic_type": "Blood Group",
                    "data_type": "string",
                    "confidence": 0.9,
                    "snippet": "Blood Group: O+",
                },
            ]
        }

    page = PageContent(
        page_no=1,
        image_path=None,
        lines=[
            OCRLine(text="Name: Rahul Sen", bbox=[12.0, 30.0, 180.0, 48.0], conf=0.95),
            OCRLine(text="Blood Group: O+", bbox=[12.0, 60.0, 160.0, 78.0], conf=0.92),
        ],
        tables=[],
        layout_text="Name: Rahul Sen\nBlood Group: O+",
    )
    facts = extract_facts([page], doc_type="aadhaar", file_name="aadhaar.png", llm=_mock_llm(responder))
    assert len(facts) == 2
    by_sem = {f.semantic_type: f for f in facts}
    assert by_sem["person.full_name"].source.bbox == [12.0, 30.0, 180.0, 48.0]
    assert by_sem["other:blood_group"].value == "O+"


def test_extract_facts_low_conf_triggers_vision(tmp_path: Path) -> None:
    img_path = tmp_path / "blurry.png"
    Image.new("RGB", (100, 50), "white").save(img_path)

    saw_vision = {"flag": False}

    def responder(payload: dict) -> dict:
        user_content = payload["messages"][1]["content"]
        if isinstance(user_content, list):
            saw_vision["flag"] = True
        return {
            "facts": [
                {
                    "label_in_doc": "PAN",
                    "value": "ABCDE1234F",
                    "semantic_type": "id.pan",
                    "data_type": "string",
                    "confidence": 0.97,
                    "snippet": "PAN: ABCDE1234F",
                }
            ]
        }

    page = PageContent(
        page_no=1,
        image_path=str(img_path),
        lines=[OCRLine(text="PAN: ABCDE12340", bbox=[10.0, 10.0, 150.0, 30.0], conf=0.62)],
        tables=[],
        layout_text="PAN: ABCDE12340",
    )
    facts = extract_facts([page], doc_type="pan", file_name="pan.png", llm=_mock_llm(responder))
    assert saw_vision["flag"] is True
    assert facts[0].value == "ABCDE1234F"
    assert facts[0].source.bbox == [10.0, 10.0, 150.0, 30.0]


def test_extract_sheet_profiles_multi_row_records() -> None:
    def responder(payload: dict) -> dict:
        return {"is_record_table": True, "header_row_index": 0, "name_column_index": 0}

    sheet = SheetContent(
        sheet_name="Applicants",
        hidden=False,
        used_range="A1:C3",
        rows=[
            ["Full Name", "Email", "Mobile"],
            ["Rahul Sen", "rahul@example.com", "9876543210"],
            ["Priya Roy", "priya@example.com", "9123456789"],
        ],
        cells=[
            CellMeta(ref="A1", value="Full Name", raw_type="string"),
            CellMeta(ref="B1", value="Email", raw_type="string"),
            CellMeta(ref="C1", value="Mobile", raw_type="string"),
            CellMeta(ref="A2", value="Rahul Sen", raw_type="string"),
            CellMeta(ref="B2", value="rahul@example.com", raw_type="string"),
            CellMeta(ref="C2", value="9876543210", raw_type="string"),
            CellMeta(ref="A3", value="Priya Roy", raw_type="string"),
            CellMeta(ref="B3", value="priya@example.com", raw_type="string"),
            CellMeta(ref="C3", value="9123456789", raw_type="string"),
        ],
        layout_text='A1: "Full Name" | B1: "Email" | C1: "Mobile"',
    )
    profiles = extract_sheet_profiles([sheet], file_name="records.xlsx", llm=_mock_llm(responder))
    assert profiles is not None
    assert len(profiles) == 2
    assert profiles[0].name == "Rahul Sen"
    assert profiles[1].name == "Priya Roy"
    assert any(f.source.cell == "B2" for f in profiles[0].facts)


def test_merge_normalizes_detects_conflicts_and_derives_facts() -> None:
    aadhaar_src = SourceRef(file="aadhaar.png", page=1, bbox=[10, 20, 200, 40], snippet="Name: RAHUL KUMAR SEN")
    pan_src = SourceRef(file="pan.png", page=1, bbox=[15, 25, 210, 45], snippet="Name: RAHULL SEN")
    addr_src = SourceRef(
        file="aadhaar.png",
        page=1,
        bbox=[10, 80, 300, 120],
        snippet="12 Park Street, Kolkata, West Bengal 700016",
    )
    dob_src = SourceRef(file="pan.png", page=1, bbox=[15, 60, 160, 80], snippet="DOB: 15/05/1995")

    facts = [
        Fact(
            id="f1",
            label_in_doc="Name",
            value="  RAHUL   KUMAR   SEN ",
            semantic_type="person.full_name",
            data_type="string",
            confidence=0.96,
            source=aadhaar_src,
        ),
        Fact(
            id="f2",
            label_in_doc="Name",
            value="RAHULL SEN",
            semantic_type="person.full_name",
            data_type="string",
            confidence=0.88,
            source=pan_src,
        ),
        Fact(
            id="f3",
            label_in_doc="DOB",
            value="15/05/1995",
            semantic_type="person.dob",
            data_type="date",
            confidence=0.95,
            source=dob_src,
        ),
        Fact(
            id="f4",
            label_in_doc="Address",
            value="12 Park Street, Kolkata, West Bengal 700016",
            semantic_type="address.line1",
            data_type="string",
            confidence=0.92,
            source=addr_src,
        ),
    ]

    profile = merge_facts(facts, reference_date=date(2026, 12, 1))
    assert profile.name == "Rahul Kumar Sen"
    assert len(profile.conflicts) == 1
    conf = profile.conflicts[0]
    assert conf.semantic_type == "person.full_name"
    assert conf.conflict is True
    assert len(conf.candidates) == 2

    by_sem = {f.semantic_type: f for f in profile.facts}
    assert by_sem["person.first_name"].value == "Rahul"
    assert by_sem["person.middle_name"].value == "Kumar"
    assert by_sem["person.last_name"].value == "Sen"
    assert by_sem["person.first_name"].source == aadhaar_src
    assert by_sem["person.age"].value == "31"
    assert by_sem["person.age"].source == dob_src
    assert by_sem["address.pincode"].value == "700016"
    assert by_sem["address.state"].value == "West Bengal"
    assert by_sem["address.city"].value == "Kolkata"
    assert by_sem["address.city"].source == addr_src
