from __future__ import annotations

import json
from pathlib import Path

import fitz
import httpx
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm import LLM
from app.main import create_app


def _make_mock_llm() -> LLM:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        schema_name = payload.get("response_format", {}).get("json_schema", {}).get("name", "")
        if schema_name == "ClassificationResult":
            body = {"doc_type": "pan", "confidence": 0.96, "rationale": "PAN"}
        elif schema_name == "_LLMExtractedFactsPayload":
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
                        "label_in_doc": "Father's Name",
                        "value": "Anil Sen",
                        "semantic_type": "person.father_name",
                        "data_type": "string",
                        "confidence": 0.95,
                        "snippet": "Father's Name: Anil Sen",
                    },
                    {
                        "label_in_doc": "PAN",
                        "value": "ABCDE1234F",
                        "semantic_type": "id.pan",
                        "data_type": "string",
                        "confidence": 0.98,
                        "snippet": "PAN: ABCDE1234F",
                    },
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
        settings=Settings(_env_file=None, openai_api_key="sk-mock", llm_model="gpt-4o-mini"),
        backoff_base_s=0.0,
        transport=httpx.MockTransport(handler),
    )


def test_stage4_map_and_patch_endpoints_with_memory(tmp_path: Path) -> None:
    cfg = Settings(_env_file=None, autofill_data_dir=str(tmp_path / "data"), openai_api_key="sk-mock")
    app = create_app(cfg)
    app.state.llm = _make_mock_llm()
    client = TestClient(app)

    sid = client.post("/api/sessions").json()["session_id"]

    # Source native PDF
    src_pdf = tmp_path / "src.pdf"
    sdoc = fitz.open()
    spg = sdoc.new_page(width=500, height=300)
    spg.insert_text((30, 50), "Income Tax PAN Card\nName: Rahul Sen\nFather's Name: Anil Sen\nPAN: ABCDE1234F", fontsize=11)
    sdoc.save(src_pdf)
    sdoc.close()

    client.post(f"/api/sessions/{sid}/sources", files=[("files", ("src.pdf", src_pdf.read_bytes(), "application/pdf"))])
    ext_res = client.post(f"/api/sessions/{sid}/extract").json()
    father_fact_id = next(
        f["id"] for f in ext_res["profiles"][0]["facts"] if f["semantic_type"] == "person.father_name"
    )

    # Blank AcroForm PDF with an ambiguous custom field "Parent Alias"
    form_pdf = tmp_path / "blank.pdf"
    fdoc = fitz.open()
    fpg = fdoc.new_page(width=500, height=300)
    fpg.insert_text((30, 60), "Full Name:", fontsize=11)
    w1 = fitz.Widget()
    w1.field_name = "full_name"
    w1.field_type = fitz.PDF_WIDGET_TYPE_TEXT
    w1.rect = fitz.Rect(140, 45, 340, 68)
    fpg.add_widget(w1)

    fpg.insert_text((30, 110), "Parent Alias:", fontsize=11)
    w2 = fitz.Widget()
    w2.field_name = "parent_alias"
    w2.field_type = fitz.PDF_WIDGET_TYPE_TEXT
    w2.rect = fitz.Rect(140, 95, 340, 118)
    fpg.add_widget(w2)
    fdoc.save(form_pdf)
    fdoc.close()

    form_res = client.post(
        f"/api/sessions/{sid}/form",
        files={"file": ("blank.pdf", form_pdf.read_bytes(), "application/pdf")},
    ).json()
    fields_by_acro = {f["location"]["acro_name"]: f for f in form_res["fields"]}
    parent_fid = fields_by_acro["parent_alias"]["id"]

    # Map -> full_name is auto, parent_alias is empty
    map_res = client.post(f"/api/sessions/{sid}/map")
    assert map_res.status_code == 200
    by_fid = {m["field_id"]: m for m in map_res.json()["mappings"]}
    assert by_fid[fields_by_acro["full_name"]["id"]]["value"] == "Rahul Sen"
    assert by_fid[parent_fid]["status"] == "empty"

    # Patch parent_alias by selecting father_fact_id -> updates mapping and records memory
    patch_res = client.patch(
        f"/api/sessions/{sid}/mappings/{parent_fid}",
        json={"source_fact_id": father_fact_id},
    )
    assert patch_res.status_code == 200
    patched_by_fid = {m["field_id"]: m for m in patch_res.json()["mappings"]}
    assert patched_by_fid[parent_fid]["value"] == "Anil Sen"
    assert patched_by_fid[parent_fid]["source_fact_ids"] == [father_fact_id]

    mem_file = Path(cfg.data_dir) / "memory.json"
    assert mem_file.is_file()
    mem_data = json.loads(mem_file.read_text(encoding="utf-8"))
    assert mem_data["parent alias"] == "person.father_name"

    # Re-run map -> Parent Alias now resolves automatically via feedback memory!
    remap_res = client.post(f"/api/sessions/{sid}/map")
    assert remap_res.status_code == 200
    remapped = {m["field_id"]: m for m in remap_res.json()["mappings"]}
    assert remapped[parent_fid]["value"] == "Anil Sen"
    assert remapped[parent_fid]["status"] == "auto"
