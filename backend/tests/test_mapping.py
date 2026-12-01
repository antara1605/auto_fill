from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import httpx

from app.analyzers.xlsx_form import TableTarget
from app.config import Settings
from app.llm import LLM
from app.mapping.mapper import map_fields, map_table_target
from app.mapping.memory import lookup_memory, record_feedback
from app.mapping.validate import validate_field_value, verhoeff_compute_check_digit, verhoeff_validate
from app.models import Fact, FactConflict, FormField, Profile, SourceRef


def _src(snippet: str = "src") -> SourceRef:
    return SourceRef(file="doc.pdf", page=1, bbox=[10, 10, 100, 30], snippet=snippet)


def _mock_llm(responder: Any) -> LLM:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        content = responder(payload)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(content)}}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 20, "total_tokens": 50},
            },
        )

    return LLM(
        settings=Settings(_env_file=None, openai_api_key="sk-mock", llm_model="gpt-4o-mini"),
        backoff_base_s=0.0,
        transport=httpx.MockTransport(handler),
    )


def _valid_aadhaar(prefix11: str = "23456789012") -> str:
    return prefix11 + verhoeff_compute_check_digit(prefix11)


def test_verhoeff_and_validators() -> None:
    good_aadhaar = _valid_aadhaar("49911866524")
    assert verhoeff_validate(good_aadhaar) is True
    bad_aadhaar = good_aadhaar[:-1] + ("0" if good_aadhaar[-1] != "0" else "1")
    assert verhoeff_validate(bad_aadhaar) is False

    pan_fld = FormField(
        id="f_pan",
        label="PAN",
        semantic_type="id.pan",
        kind="comb",
        max_len=10,
        location={"page": 1, "bbox": [0, 0, 10, 10]},
    )
    assert validate_field_value("ABCDE1234F", pan_fld)[0] is True
    assert validate_field_value("INVALIDPAN", pan_fld)[0] is False

    pin_fld = FormField(
        id="f_pin",
        label="Pincode",
        semantic_type="address.pincode",
        kind="text",
        location={"page": 1, "bbox": [0, 0, 10, 10]},
    )
    assert validate_field_value("700016", pin_fld)[0] is True
    assert validate_field_value("000016", pin_fld)[0] is False
    assert validate_field_value("70001", pin_fld)[0] is False

    aad_fld = FormField(
        id="f_aad",
        label="Aadhaar",
        semantic_type="id.aadhaar",
        kind="text",
        location={"page": 1, "bbox": [0, 0, 10, 10]},
    )
    assert validate_field_value(good_aadhaar, aad_fld)[0] is True
    assert validate_field_value(bad_aadhaar, aad_fld)[0] is False


def test_mapping_name_split_dob_comb_gender_validation_and_conflicts() -> None:
    good_aadhaar = _valid_aadhaar("49911866524")
    f_name = Fact(
        id="f1",
        label_in_doc="Name",
        value="Rahul Kumar Sen",
        semantic_type="person.full_name",
        data_type="string",
        confidence=0.95,
        source=_src("Rahul Kumar Sen"),
    )
    f_name_alt = Fact(
        id="f1_alt",
        label_in_doc="Name",
        value="Rahull Sen",
        semantic_type="person.full_name",
        data_type="string",
        confidence=0.88,
        source=_src("Rahull Sen"),
    )
    f_dob = Fact(
        id="f2",
        label_in_doc="DOB",
        value="1995-05-15",
        semantic_type="person.dob",
        data_type="date",
        confidence=0.96,
        source=_src("1995-05-15"),
    )
    f_gender = Fact(
        id="f3",
        label_in_doc="Gender",
        value="पुरुष",
        semantic_type="person.gender",
        data_type="string",
        confidence=0.94,
        source=_src("पुरुष"),
    )
    f_pan = Fact(
        id="f4",
        label_in_doc="PAN",
        value="abcde1234f",
        semantic_type="id.pan",
        data_type="string",
        confidence=0.97,
        source=_src("abcde1234f"),
    )
    f_pin = Fact(
        id="f5",
        label_in_doc="Pincode",
        value="70001",  # bad 5-digit pincode
        semantic_type="address.pincode",
        data_type="string",
        confidence=0.95,
        source=_src("70001"),
    )
    f_mob = Fact(
        id="f6",
        label_in_doc="Mobile",
        value="+91 9876543210",
        semantic_type="contact.mobile",
        data_type="string",
        confidence=0.95,
        source=_src("+91 9876543210"),
    )
    f_aad = Fact(
        id="f7",
        label_in_doc="Aadhaar",
        value=good_aadhaar,
        semantic_type="id.aadhaar",
        data_type="string",
        confidence=0.96,
        source=_src(good_aadhaar),
    )

    profile = Profile(
        id="profile_1",
        name="Rahul Kumar Sen",
        facts=[f_name, f_dob, f_gender, f_pan, f_pin, f_mob, f_aad],
        conflicts=[
            FactConflict(
                semantic_type="person.full_name",
                conflict=True,
                selected_fact_id="f1",
                candidates=[f_name, f_name_alt],
            )
        ],
    )

    fields = [
        FormField(
            id="fld_first",
            label="First Name",
            semantic_type="person.first_name",
            kind="text",
            location={"page": 1, "bbox": [0, 0, 10, 10]},
        ),
        FormField(
            id="fld_last",
            label="Last Name",
            semantic_type="person.last_name",
            kind="text",
            location={"page": 1, "bbox": [0, 0, 10, 10]},
        ),
        FormField(
            id="fld_full",
            label="Full Name",
            semantic_type="person.full_name",
            kind="text",
            location={"page": 1, "bbox": [0, 0, 10, 10]},
        ),
        FormField(
            id="fld_dob_comb",
            label="Date of Birth",
            semantic_type="person.dob",
            kind="comb",
            max_len=8,
            location={"page": 1, "bbox": [0, 0, 10, 10]},
        ),
        FormField(
            id="fld_dob_year",
            label="Birth Year",
            semantic_type="other:birth_year",
            kind="text",
            location={"page": 1, "bbox": [0, 0, 10, 10]},
        ),
        FormField(
            id="fld_gender",
            label="Gender",
            semantic_type="person.gender",
            kind="checkbox",
            options=["Male", "Female", "Other"],
            location={"page": 1, "bbox": [0, 0, 10, 10]},
        ),
        FormField(
            id="fld_pan",
            label="PAN",
            semantic_type="id.pan",
            kind="comb",
            max_len=10,
            location={"page": 1, "bbox": [0, 0, 10, 10]},
        ),
        FormField(
            id="fld_pin",
            label="PIN Code",
            semantic_type="address.pincode",
            kind="text",
            location={"page": 1, "bbox": [0, 0, 10, 10]},
        ),
        FormField(
            id="fld_mob",
            label="Mobile",
            semantic_type="contact.mobile",
            kind="text",
            location={"page": 1, "bbox": [0, 0, 10, 10]},
        ),
        FormField(
            id="fld_aad",
            label="Aadhaar",
            semantic_type="id.aadhaar",
            kind="comb",
            max_len=12,
            location={"page": 1, "bbox": [0, 0, 10, 10]},
        ),
        FormField(
            id="fld_sig",
            label="Signature",
            semantic_type="doc.signature",
            kind="signature",
            skip=True,
            skip_reason="signature",
            location={"page": 1, "bbox": [0, 0, 10, 10]},
        ),
    ]

    mappings = map_fields(fields, profile, today=date(2026, 12, 1))
    by_id = {m.field_id: m for m in mappings}

    assert by_id["fld_first"].value == "Rahul"
    assert by_id["fld_first"].status == "review"  # derived from conflicted full_name fact
    assert by_id["fld_last"].value == "Sen"
    assert by_id["fld_full"].status == "review"  # flagged due to conflict on person.full_name
    assert by_id["fld_dob_comb"].value == "15051995"
    assert by_id["fld_dob_comb"].status == "auto"
    assert by_id["fld_dob_year"].value == "1995"
    assert by_id["fld_gender"].value == "Male"
    assert by_id["fld_gender"].status == "auto"
    assert by_id["fld_pan"].value == "ABCDE1234F"
    assert by_id["fld_pan"].status == "auto"
    assert by_id["fld_pin"].status == "review"
    assert "pincode" in (by_id["fld_pin"].reason or "").lower()
    assert by_id["fld_mob"].value == "9876543210"
    assert by_id["fld_aad"].value == good_aadhaar
    assert by_id["fld_aad"].status == "auto"
    assert by_id["fld_sig"].status == "skipped"

    valid_fact_ids = {f.id for f in profile.facts}
    for m in mappings:
        if m.value is not None:
            assert m.source_fact_ids
            assert all(fid in valid_fact_ids for fid in m.source_fact_ids)


def test_layer3_llm_rejects_missing_source_ids_and_retries_validation() -> None:
    calls = {"count": 0}

    def responder(payload: dict) -> dict:
        calls["count"] += 1
        user_msg = str(payload["messages"][1]["content"])
        if "retry_reason" in user_msg:
            return {
                "mappings": [
                    {
                        "field_id": "fld_ifsc",
                        "value": "SBIN0001234",
                        "source_fact_ids": ["f_ifsc"],
                        "confidence": 0.92,
                    }
                ]
            }
        return {
            "mappings": [
                {
                    "field_id": "fld_hallucinated",
                    "value": "Invented Value",
                    "source_fact_ids": ["nonexistent_fact"],
                    "confidence": 0.99,
                },
                {
                    "field_id": "fld_ifsc",
                    "value": "BAD_IFSC",
                    "source_fact_ids": ["f_ifsc"],
                    "confidence": 0.91,
                },
            ]
        }

    profile = Profile(
        id="p1",
        name="Test",
        facts=[
            Fact(
                id="f_ifsc",
                label_in_doc="Branch Routing",
                value="SBIN0001234",
                semantic_type="other:routing",
                data_type="string",
                confidence=0.95,
                source=_src("SBIN0001234"),
            )
        ],
    )
    fields = [
        FormField(
            id="fld_hallucinated",
            label="Passport Country",
            semantic_type="other:passport_country",
            kind="text",
            location={"page": 1, "bbox": [0, 0, 10, 10]},
        ),
        FormField(
            id="fld_ifsc",
            label="Bank Routing Code",
            semantic_type="bank.ifsc",
            kind="text",
            location={"page": 1, "bbox": [0, 0, 10, 10]},
        ),
    ]
    # Ensure f_ifsc doesn't resolve in Layer 1/2 by giving it a different semantic_type/label
    mappings = map_fields(fields, profile, llm=_mock_llm(responder))
    by_id = {m.field_id: m for m in mappings}

    assert by_id["fld_hallucinated"].value is None
    assert by_id["fld_hallucinated"].status == "empty"
    assert by_id["fld_ifsc"].value == "SBIN0001234"
    assert by_id["fld_ifsc"].status == "auto"
    assert calls["count"] == 2  # initial batch + 1 targeted validation retry


def test_memory_and_table_target_mapping(tmp_path: Path) -> None:
    mem_path = tmp_path / "memory.json"
    record_feedback("Guardian Handle", "person.father_name", mem_path)
    assert lookup_memory("Guardian Handle!", mem_path) == "person.father_name"

    p1 = Profile(
        id="p1",
        name="Rahul Sen",
        facts=[
            Fact(
                id="p1_f1",
                label_in_doc="Name",
                value="Rahul Sen",
                semantic_type="person.full_name",
                data_type="string",
                confidence=0.95,
                source=_src(),
            ),
            Fact(
                id="p1_f2",
                label_in_doc="Father",
                value="Anil Sen",
                semantic_type="person.father_name",
                data_type="string",
                confidence=0.95,
                source=_src(),
            ),
        ],
    )
    p2 = Profile(
        id="p2",
        name="Priya Roy",
        facts=[
            Fact(
                id="p2_f1",
                label_in_doc="Name",
                value="Priya Roy",
                semantic_type="person.full_name",
                data_type="string",
                confidence=0.95,
                source=_src(),
            ),
            Fact(
                id="p2_f2",
                label_in_doc="Father",
                value="Suman Roy",
                semantic_type="person.father_name",
                data_type="string",
                confidence=0.95,
                source=_src(),
            ),
        ],
    )

    tt = TableTarget(
        sheet="Applicants",
        header_row=1,
        first_empty_row=2,
        columns=[
            FormField(
                id="col_1",
                label="Full Name",
                semantic_type="person.full_name",
                kind="table_cell",
                location={"sheet": "Applicants", "cell": "A2"},
            ),
            FormField(
                id="col_2",
                label="Guardian Handle",
                semantic_type="other:guardian_handle",
                kind="table_cell",
                location={"sheet": "Applicants", "cell": "B2"},
            ),
        ],
    )
    rows = map_table_target(tt, [p1, p2], memory_path=mem_path)
    assert len(rows) == 2
    assert [m.value for m in rows[0]] == ["Rahul Sen", "Anil Sen"]
    assert [m.value for m in rows[1]] == ["Priya Roy", "Suman Roy"]
