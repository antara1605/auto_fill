from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import openpyxl

from app.analyzers.xlsx_form import analyze_xlsx_detailed
from app.config import Settings
from app.llm import LLM
from app.mapping.mapper import map_fields
from app.mapping.transform import split_name
from app.models import Fact, FormField, Mapping, Profile, SourceRef
from app.writers.xlsx_writer import write_xlsx


def _src(snippet: str = "src") -> SourceRef:
    return SourceRef(file="aadhaar.pdf", page=1, bbox=[10, 10, 120, 30], snippet=snippet)


def test_split_name_helper() -> None:
    assert split_name("Nasib Huf") == ("Nasib", "", "Huf")
    assert split_name("Rahul Kumar Sen") == ("Rahul", "Kumar", "Sen")
    assert split_name("  NASIB ") == ("Nasib", "", "")


def test_merged_name_parent_sublabels_mapping_and_writer_protection(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "loan_form.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Application"

    # Merged "Name" label spanning 4 rows (A2:A5), sub-labels in B2:B5, empty value column C2:C5
    ws.merge_cells("A2:A5")
    ws["A2"] = "Name"
    ws["B2"] = "First"
    ws["B3"] = "Title"
    ws["B4"] = "Middle"
    ws["B5"] = "Last"

    # Merged value cell + IDs + Amounts + Pre-populated cell
    ws["A6"] = "PIN Code"
    ws.merge_cells("B6:C6")
    ws["A7"] = "Account Number"
    ws["A8"] = "Loan Amount"
    ws["A9"] = "EMI"
    ws["A10"] = "Existing Note"
    ws["B10"] = "Do not overwrite"

    wb.save(xlsx_path)
    wb.close()

    # Spy on LLM prompt to verify both parent_label and sub_label are sent
    seen_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen_prompts.append(str(payload["messages"][1]["content"]))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"fields": []})}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    mock_llm = LLM(
        settings=Settings(_env_file=None, openai_api_key="sk-mock", llm_model="gpt-4o-mini"),
        backoff_base_s=0.0,
        transport=httpx.MockTransport(handler),
    )

    report = analyze_xlsx_detailed(xlsx_path, llm=mock_llm)
    assert seen_prompts, "Expected LLM prompt to be invoked"
    assert "parent_label='Name'" in seen_prompts[0]
    assert "sub_label='First'" in seen_prompts[0]

    by_vcell = {f.location["value_cell"]: f for f in report.fields}
    assert set(["C2", "C3", "C4", "C5", "B6", "B7", "B8", "B9"]).issubset(by_vcell.keys())
    # Ensure A3/A4/A5 inside merged Name were NOT mistaken for empty input cells
    assert "A3" not in by_vcell and "A4" not in by_vcell and "A5" not in by_vcell

    # Location metadata check
    c2 = by_vcell["C2"]
    assert c2.location["label_cell"] == "B2"
    assert c2.location["value_cell"] == "C2"
    assert c2.location["parent_label_cell"] == "A2"
    assert c2.location["value_merged_range"] is None
    assert c2.semantic_type == "person.first_name"
    assert by_vcell["C3"].semantic_type == "other:title"
    assert by_vcell["C4"].semantic_type == "person.middle_name"
    assert by_vcell["C5"].semantic_type == "person.last_name"
    assert by_vcell["B6"].location["value_merged_range"] == "B6:C6"

    # Map with full_name = "Nasib Huf"
    profile = Profile(
        id="p1",
        name="Nasib Huf",
        facts=[
            Fact(
                id="f_full",
                label_in_doc="Name",
                value="Nasib Huf",
                semantic_type="person.full_name",
                data_type="string",
                confidence=0.98,
                source=_src("Name: Nasib Huf"),
            ),
            Fact(
                id="f_pin",
                label_in_doc="PIN Code",
                value="700016",
                semantic_type="address.pincode",
                data_type="string",
                confidence=0.97,
                source=_src("700016"),
            ),
            Fact(
                id="f_acc",
                label_in_doc="Account Number",
                value="001234567890",
                semantic_type="bank.account_no",
                data_type="string",
                confidence=0.97,
                source=_src("001234567890"),
            ),
            Fact(
                id="f_loan",
                label_in_doc="Loan Amount",
                value="₹ 5,00,000",
                semantic_type="other:loan_amount",
                data_type="number",
                confidence=0.95,
                source=_src("500000"),
            ),
            Fact(
                id="f_emi",
                label_in_doc="EMI",
                value="12500.50",
                semantic_type="other:emi",
                data_type="number",
                confidence=0.95,
                source=_src("12500.50"),
            ),
        ],
    )

    mappings = map_fields(report.fields, profile)
    m_by_vcell = {
        f.location["value_cell"]: next(m for m in mappings if m.field_id == f.id)
        for f in report.fields
    }

    assert m_by_vcell["C2"].value == "Nasib"
    assert m_by_vcell["C5"].value == "Huf"
    assert m_by_vcell["C4"].value is None  # Middle must NOT receive full name "Nasib Huf"
    assert m_by_vcell["C4"].status == "empty"

    out_xlsx = tmp_path / "filled.xlsx"
    write_xlsx(xlsx_path, report.fields, mappings, out_xlsx)

    res_wb = openpyxl.load_workbook(out_xlsx)
    res_ws = res_wb["Application"]
    # Label cells unchanged!
    assert res_ws["A2"].value == "Name"
    assert res_ws["B2"].value == "First"
    assert res_ws["B3"].value == "Title"
    assert res_ws["B4"].value == "Middle"
    assert res_ws["B5"].value == "Last"
    assert res_ws["A6"].value == "PIN Code"
    assert res_ws["B10"].value == "Do not overwrite"

    # Filled values
    assert res_ws["C2"].value == "Nasib"
    assert res_ws["C4"].value is None
    assert res_ws["C5"].value == "Huf"

    # IDs written as text with number_format "@"
    assert res_ws["B6"].value == "700016"
    assert res_ws["B6"].number_format == "@"
    assert res_ws["B7"].value == "001234567890"
    assert res_ws["B7"].number_format == "@"

    # Amounts/EMI written as real numbers
    assert isinstance(res_ws["B8"].value, int) and res_ws["B8"].value == 500000
    assert isinstance(res_ws["B9"].value, float) and res_ws["B9"].value == 12500.5
    res_wb.close()


def test_duplicate_values_in_same_section_and_writer_refusal(tmp_path: Path) -> None:
    # 1. Duplicate value in same section -> both set to "review"
    profile = Profile(
        id="p1",
        name="Nasib Huf",
        facts=[
            Fact(
                id="f1",
                label_in_doc="Mobile",
                value="9876543210",
                semantic_type="contact.mobile",
                data_type="string",
                confidence=0.98,
                source=_src("9876543210"),
            )
        ],
    )
    dup_fields = [
        FormField(
            id="fld_a",
            label="Mobile",
            semantic_type="contact.mobile",
            kind="text",
            section="Contact",
            location={"sheet": "S1", "cell": "B1", "label_cell": "A1", "value_cell": "B1"},
        ),
        FormField(
            id="fld_b",
            label="Phone Number",
            semantic_type="contact.mobile",
            kind="text",
            section="Contact",
            location={"sheet": "S1", "cell": "B2", "label_cell": "A2", "value_cell": "B2"},
        ),
    ]
    maps = map_fields(dup_fields, profile)
    assert maps[0].status == "review"
    assert maps[1].status == "review"
    assert "duplicate" in (maps[0].reason or "").lower()

    # 2. Writer refuses to write to a label cell or non-placeholder cell and marks mapping "review"
    xlsx_path = tmp_path / "guard.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "S1"
    ws["A1"] = "Protected Label"
    ws["B2"] = "Existing Value"
    wb.save(xlsx_path)
    wb.close()

    guard_fields = [
        FormField(
            id="g1",
            label="Label Target",
            semantic_type="person.first_name",
            kind="text",
            location={"sheet": "S1", "cell": "A1", "label_cell": "A1", "value_cell": "A1"},
        ),
        FormField(
            id="g2",
            label="Occupied Target",
            semantic_type="person.last_name",
            kind="text",
            location={"sheet": "S1", "cell": "B2", "label_cell": "A2", "value_cell": "B2"},
        ),
    ]
    guard_maps = [
        Mapping(field_id="g1", value="Nasib", source_fact_ids=["f1"], confidence=0.98, status="auto"),
        Mapping(field_id="g2", value="Huf", source_fact_ids=["f2"], confidence=0.98, status="auto"),
    ]
    out_path = tmp_path / "guard_out.xlsx"
    write_xlsx(xlsx_path, guard_fields, guard_maps, out_path)

    assert guard_maps[0].status == "review"
    assert "label cell" in (guard_maps[0].reason or "").lower()
    assert guard_maps[1].status == "review"
    assert "non-placeholder" in (guard_maps[1].reason or "").lower()

    chk = openpyxl.load_workbook(out_path)
    assert chk["S1"]["A1"].value == "Protected Label"
    assert chk["S1"]["B2"].value == "Existing Value"
    chk.close()
