from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.models import Fact, FormField, Mapping, SourceRef
from app.vocab import (
    VOCAB,
    infer_data_type,
    match_label_to_semantic_type,
    normalize_semantic_type,
)


def test_shared_models_validation() -> None:
    src = SourceRef(
        file="aadhaar.pdf",
        page=1,
        bbox=[10.0, 20.0, 120.0, 40.0],
        sheet=None,
        cell=None,
        snippet="Name: Rahul Sen",
    )
    fact = Fact(
        id="f1",
        label_in_doc="Name",
        value="Rahul Sen",
        semantic_type="person.full_name",
        data_type="string",
        confidence=0.95,
        source=src,
    )
    field = FormField(
        id="fld_1",
        label="Applicant Name",
        semantic_type="person.full_name",
        kind="text",
        options=None,
        format=None,
        max_len=40,
        section="Personal Details",
        location={"page": 1, "bbox": [100.0, 200.0, 300.0, 220.0]},
    )
    mapping = Mapping(
        field_id=field.id,
        value=fact.value,
        source_fact_ids=[fact.id],
        confidence=0.95,
        status="auto",
        reason=None,
    )
    assert mapping.status == "auto"

    with pytest.raises(ValidationError):
        SourceRef(file="bad.pdf", bbox=[1.0, 2.0, 3.0], snippet="bad bbox")


def test_vocab_multilingual_synonyms_and_other() -> None:
    assert "person.full_name" in VOCAB
    assert match_label_to_semantic_type("Applicant Name")[0] == "person.full_name"
    assert match_label_to_semantic_type("आवेदक का नाम")[0] == "person.full_name"
    assert match_label_to_semantic_type("আবেদনকারীর নাম")[0] == "person.full_name"
    assert match_label_to_semantic_type("जन्म तिथि")[0] == "person.dob"
    assert match_label_to_semantic_type("প্যান নম্বর")[0] == "id.pan"

    unknown_sem, _ = match_label_to_semantic_type("Blood Group Preference")
    assert unknown_sem == "other:blood_group_preference"
    assert normalize_semantic_type("other:Favorite Color!") == "other:favorite_color"
    assert infer_data_type("person.dob") == "date"
    assert infer_data_type("person.age") == "number"
