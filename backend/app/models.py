from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

DataType = Literal["string", "date", "number", "bool"]
FieldKind = Literal[
    "text",
    "date",
    "checkbox",
    "radio",
    "dropdown",
    "comb",
    "signature",
    "table_cell",
    "textarea",
]
MappingStatus = Literal["auto", "review", "empty", "skipped"]


class SourceRef(BaseModel):
    """Reference pointing back to the exact origin of an extracted fact."""

    file: str
    page: int | None = None
    bbox: list[float] | None = None  # [x0, y0, x1, y1]
    sheet: str | None = None
    cell: str | None = None
    snippet: str = ""

    @field_validator("bbox")
    @classmethod
    def _validate_bbox(cls, v: list[float] | None) -> list[float] | None:
        if v is None:
            return None
        if len(v) != 4:
            raise ValueError("bbox must contain exactly 4 coordinates [x0, y0, x1, y1]")
        return [float(c) for c in v]


class Fact(BaseModel):
    """Atomic fact extracted from a user's source document."""

    id: str
    label_in_doc: str
    value: str
    semantic_type: str
    data_type: DataType
    confidence: float = Field(ge=0.0, le=1.0)
    source: SourceRef


class FormField(BaseModel):
    """Runtime-discovered field inside a blank form (PDF, DOCX, or XLSX)."""

    id: str
    label: str
    semantic_type: str
    kind: FieldKind
    options: list[str] | None = None
    format: str | None = None
    max_len: int | None = None
    section: str | None = None
    skip: bool = False
    skip_reason: str | None = None
    location: dict[str, Any]


class Mapping(BaseModel):
    """Resolved mapping between a FormField and one or more extracted Facts."""

    field_id: str
    value: str | None = None
    source_fact_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    status: MappingStatus
    reason: str | None = None


class FactConflict(BaseModel):
    """Represents conflicting candidate facts for the same semantic_type."""

    semantic_type: str
    conflict: bool = True
    selected_fact_id: str | None = None
    candidates: list[Fact] = Field(default_factory=list)


class Profile(BaseModel):
    """Merged person/entity profile containing canonical facts and any conflicts."""

    id: str
    name: str
    facts: list[Fact] = Field(default_factory=list)
    conflicts: list[FactConflict] = Field(default_factory=list)
