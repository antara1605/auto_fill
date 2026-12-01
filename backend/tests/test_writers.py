from __future__ import annotations

from datetime import date
from pathlib import Path

import fitz
import openpyxl
import pytest
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt
from openpyxl.worksheet.datavalidation import DataValidation

from app.analyzers.docx_form import analyze_docx_form
from app.models import FormField, Mapping
from app.writers.docx_writer import write_docx
from app.writers.pdf_writer import write_pdf
from app.writers.xlsx_writer import ProtectedSheetError, write_xlsx


def test_pdf_writer_acroform_and_skip(tmp_path: Path) -> None:
    blank = tmp_path / "acro.pdf"
    doc = fitz.open()
    page = doc.new_page(width=500, height=300)

    w1 = fitz.Widget()
    w1.field_name = "full_name"
    w1.field_type = fitz.PDF_WIDGET_TYPE_TEXT
    w1.rect = fitz.Rect(50, 40, 260, 64)
    page.add_widget(w1)

    w2 = fitz.Widget()
    w2.field_name = "agree"
    w2.field_type = fitz.PDF_WIDGET_TYPE_CHECKBOX
    w2.rect = fitz.Rect(50, 90, 68, 108)
    page.add_widget(w2)

    w3 = fitz.Widget()
    w3.field_name = "signature"
    w3.field_type = fitz.PDF_WIDGET_TYPE_TEXT
    w3.rect = fitz.Rect(50, 140, 220, 170)
    page.add_widget(w3)
    doc.save(blank)
    doc.close()

    fields = [
        FormField(
            id="f1",
            label="Full Name",
            semantic_type="person.full_name",
            kind="text",
            location={"page": 1, "bbox": [50, 40, 260, 64], "acro_name": "full_name"},
        ),
        FormField(
            id="f2",
            label="Agree",
            semantic_type="other:agree",
            kind="checkbox",
            location={"page": 1, "bbox": [50, 90, 68, 108], "acro_name": "agree"},
        ),
        FormField(
            id="f3",
            label="Signature",
            semantic_type="doc.signature",
            kind="signature",
            skip=True,
            skip_reason="signature",
            location={"page": 1, "bbox": [50, 140, 220, 170], "acro_name": "signature"},
        ),
    ]
    mappings = [
        Mapping(field_id="f1", value="Rahul Sen", source_fact_ids=["x1"], confidence=0.95, status="auto"),
        Mapping(field_id="f2", value="true", source_fact_ids=["x2"], confidence=0.95, status="auto"),
        Mapping(field_id="f3", value="SHOULD NOT WRITE", source_fact_ids=[], confidence=1.0, status="skipped"),
    ]

    out = tmp_path / "filled_acro.pdf"
    write_pdf(blank, fields, mappings, out)
    assert out.is_file()

    with fitz.open(out) as filled_doc:
        widgets = {w.field_name: w for w in filled_doc[0].widgets()}
        assert widgets["full_name"].field_value == "Rahul Sen"
        assert widgets["agree"].field_value != "Off"
        assert not widgets["signature"].field_value


def test_pdf_writer_flat_text_comb_and_checkbox(tmp_path: Path) -> None:
    blank = tmp_path / "flat.pdf"
    doc = fitz.open()
    pg = doc.new_page(width=500, height=400)
    pg.insert_text((30, 50), "Full Name:", fontsize=11)
    pg.draw_rect(fitz.Rect(140, 35, 320, 58))
    pg.insert_text((30, 100), "PAN:", fontsize=11)
    pg.draw_rect(fitz.Rect(140, 85, 340, 108))
    pg.draw_rect(fitz.Rect(140, 130, 158, 148))
    doc.save(blank)
    doc.close()

    fields = [
        FormField(
            id="f1",
            label="Full Name",
            semantic_type="person.full_name",
            kind="text",
            location={"page": 1, "bbox": [140, 35, 220, 58]},  # narrow box triggers auto-shrink
        ),
        FormField(
            id="f2",
            label="PAN",
            semantic_type="id.pan",
            kind="comb",
            max_len=10,
            location={"page": 1, "bbox": [140, 85, 340, 108]},
        ),
        FormField(
            id="f3",
            label="Gender",
            semantic_type="person.gender",
            kind="radio",
            options=["Male", "Female"],
            location={
                "page": 1,
                "bbox": [140, 130, 220, 148],
                "option_bboxes": {"Male": [140, 130, 158, 148], "Female": [190, 130, 208, 148]},
            },
        ),
        FormField(
            id="f4",
            label="Signature",
            semantic_type="doc.signature",
            kind="signature",
            skip=True,
            location={"page": 1, "bbox": [140, 200, 300, 240]},
        ),
    ]
    mappings = [
        Mapping(field_id="f1", value="Rahul Kumar Sen", source_fact_ids=["s1"], confidence=0.95, status="auto"),
        Mapping(field_id="f2", value="ABCDE1234F", source_fact_ids=["s2"], confidence=0.95, status="auto"),
        Mapping(field_id="f3", value="Male", source_fact_ids=["s3"], confidence=0.95, status="auto"),
        Mapping(field_id="f4", value="DO_NOT_DRAW", source_fact_ids=[], confidence=1.0, status="skipped"),
    ]

    out = tmp_path / "filled_flat.pdf"
    write_pdf(blank, fields, mappings, out)

    with fitz.open(out) as check_doc:
        text = check_doc[0].get_text("text")
        assert "Rahul Kumar Sen" in text
        assert "X" in text
        assert "DO_NOT_DRAW" not in text
        for ch in "ABCDE1234F":
            assert ch in text


def test_docx_writer_preserves_formatting_sdt_and_checkbox(tmp_path: Path) -> None:
    docx_path = tmp_path / "form.docx"
    doc = Document()
    p1 = doc.add_paragraph()
    r1 = p1.add_run("Full Name: ______________")
    r1.bold = True
    r1.font.size = Pt(12)

    doc.add_paragraph("Consent: ☐ I agree")

    tbl = doc.add_table(rows=1, cols=2)
    tbl.cell(0, 0).text = "PAN Number"
    tbl.cell(0, 1).text = ""

    # Add an SDT content control
    p_sdt = doc.add_paragraph()
    sdt = OxmlElement("w:sdt")
    sdt_pr = OxmlElement("w:sdtPr")
    alias = OxmlElement("w:alias")
    alias.set(qn("w:val"), "City")
    sdt_pr.append(alias)
    sdt.append(sdt_pr)
    sdt_content = OxmlElement("w:sdtContent")
    r_el = OxmlElement("w:r")
    t_el = OxmlElement("w:t")
    t_el.text = "Placeholder"
    r_el.append(t_el)
    sdt_content.append(r_el)
    sdt.append(sdt_content)
    p_sdt._p.append(sdt)

    doc.save(docx_path)

    fields = analyze_docx_form(docx_path)
    by_loc_prefix = {str(f.location["locator"]): f for f in fields}

    mappings: list[Mapping] = []
    for f in fields:
        loc = str(f.location["locator"])
        if loc.startswith("sdt:"):
            mappings.append(Mapping(field_id=f.id, value="Kolkata", source_fact_ids=["f1"], confidence=0.95, status="auto"))
        elif f.kind == "checkbox":
            mappings.append(Mapping(field_id=f.id, value="yes", source_fact_ids=["f2"], confidence=0.95, status="auto"))
        elif f.semantic_type == "person.full_name":
            mappings.append(Mapping(field_id=f.id, value="Rahul Sen", source_fact_ids=["f3"], confidence=0.95, status="auto"))
        else:
            mappings.append(Mapping(field_id=f.id, value="ABCDE1234F", source_fact_ids=["f4"], confidence=0.95, status="auto"))

    out_docx = tmp_path / "filled.docx"
    write_docx(docx_path, fields, mappings, out_docx)

    res = Document(str(out_docx))
    assert "Rahul Sen" in res.paragraphs[0].text
    assert res.paragraphs[0].runs[0].bold is True
    assert "☒" in res.paragraphs[1].text
    assert res.tables[0].cell(0, 1).text.strip() == "ABCDE1234F"
    sdt_texts = [t.text for s in res.element.body.iter(qn("w:sdt")) for t in s.iter(qn("w:t"))]
    assert "Kolkata" in sdt_texts
    assert len(by_loc_prefix) >= 4


def test_xlsx_writer_dates_formulas_tables_and_protection(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "form.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Main"
    ws.merge_cells("B1:C1")
    ws["A1"] = "DOB"
    ws["A2"] = "Age"
    ws["A3"] = "DoubleAge"
    ws["B3"] = "=B2*2"
    dv = DataValidation(type="list", formula1='"Male,Female"')
    ws.add_data_validation(dv)
    dv.add("B4")

    ws_tbl = wb.create_sheet("Records")
    ws_tbl["A1"] = "Name"
    ws_tbl["B1"] = "PAN"
    wb.save(xlsx_path)
    wb.close()

    fields = [
        FormField(id="f_dob", label="DOB", semantic_type="person.dob", kind="date", location={"sheet": "Main", "cell": "B1"}),
        FormField(id="f_age", label="Age", semantic_type="person.age", kind="text", location={"sheet": "Main", "cell": "B2"}),
        FormField(id="f_formula", label="DoubleAge", semantic_type="other:double_age", kind="text", location={"sheet": "Main", "cell": "B3"}),
        FormField(id="t_name", label="Name", semantic_type="person.full_name", kind="table_cell", location={"sheet": "Records", "cell": "A2", "table_target": {"sheet": "Records", "header_row": 1, "first_empty_row": 2}}),
        FormField(id="t_pan", label="PAN", semantic_type="id.pan", kind="table_cell", location={"sheet": "Records", "cell": "B2", "table_target": {"sheet": "Records", "header_row": 1, "first_empty_row": 2}}),
    ]
    mappings = [
        Mapping(field_id="f_dob", value="15/05/1995", source_fact_ids=["s1"], confidence=0.95, status="auto"),
        Mapping(field_id="f_age", value="31", source_fact_ids=["s2"], confidence=0.95, status="auto"),
        Mapping(field_id="f_formula", value="999", source_fact_ids=["s3"], confidence=0.95, status="auto"),
    ]
    table_mappings = [
        {
            "sheet": "Records",
            "header_row": 1,
            "first_empty_row": 2,
            "rows": [
                [
                    {"field_id": "t_name", "value": "Rahul Sen", "source_fact_ids": ["p1"], "confidence": 0.95, "status": "auto"},
                    {"field_id": "t_pan", "value": "ABCDE1234F", "source_fact_ids": ["p2"], "confidence": 0.95, "status": "auto"},
                ],
                [
                    {"field_id": "t_name", "value": "Priya Roy", "source_fact_ids": ["p3"], "confidence": 0.95, "status": "auto"},
                    {"field_id": "t_pan", "value": "FGHIJ5678K", "source_fact_ids": ["p4"], "confidence": 0.95, "status": "auto"},
                ],
            ],
        }
    ]

    out = tmp_path / "filled.xlsx"
    write_xlsx(xlsx_path, fields, mappings, out, table_mappings=table_mappings)

    res_wb = openpyxl.load_workbook(out, data_only=False)
    res_ws = res_wb["Main"]
    assert isinstance(res_ws["B1"].value, (date, object))
    assert res_ws["B1"].value.year == 1995
    assert res_ws["B2"].value == 31
    assert res_ws["B3"].value == "=B2*2"  # formula never overwritten!

    rec_ws = res_wb["Records"]
    assert rec_ws["A2"].value == "Rahul Sen"
    assert rec_ws["B3"].value == "FGHIJ5678K"
    res_wb.close()

    # Protected sheet raises ProtectedSheetError
    prot_xlsx = tmp_path / "protected.xlsx"
    pwb = openpyxl.Workbook()
    pws = pwb.active
    pws.title = "Main"
    pws.protection.sheet = True
    pwb.save(prot_xlsx)
    pwb.close()

    with pytest.raises(ProtectedSheetError):
        write_xlsx(prot_xlsx, fields[:1], mappings[:1], tmp_path / "fail.xlsx")
