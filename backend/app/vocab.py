from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

from rapidfuzz import fuzz

from app.models import DataType

VOCAB: tuple[str, ...] = (
    "person.full_name",
    "person.first_name",
    "person.middle_name",
    "person.last_name",
    "person.father_name",
    "person.mother_name",
    "person.spouse_name",
    "person.dob",
    "person.age",
    "person.gender",
    "person.marital_status",
    "person.nationality",
    "person.occupation",
    "contact.mobile",
    "contact.email",
    "address.line1",
    "address.line2",
    "address.city",
    "address.district",
    "address.state",
    "address.pincode",
    "address.country",
    "id.pan",
    "id.aadhaar",
    "id.passport",
    "id.voter",
    "id.driving_license",
    "bank.account_no",
    "bank.ifsc",
    "bank.name",
    "bank.branch",
    "org.name",
    "org.gst",
    "doc.date_today",
    "doc.signature",
    "doc.place",
)

VOCAB_SET: frozenset[str] = frozenset(VOCAB)

DEFAULT_DATA_TYPE: dict[str, DataType] = {
    "person.dob": "date",
    "doc.date_today": "date",
    "person.age": "number",
}

_SYNONYMS_PATH = Path(__file__).resolve().parent / "synonyms.json"
_PUNCT_RE = re.compile(r"[:：*_#\-–—/()\[\]{}.,;?!'\"`~]+")
_SPACE_RE = re.compile(r"\s+")


def clean_label_text(label: str) -> str:
    """Normalize whitespace and punctuation while keeping Unicode letters (EN/HI/BN)."""
    stripped = _PUNCT_RE.sub(" ", label.strip().lower())
    return _SPACE_RE.sub(" ", stripped).strip()


def to_snake_case(text: str) -> str:
    """Convert arbitrary text into a safe ASCII snake_case identifier."""
    ascii_like = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return ascii_like or "field"


def make_other_semantic_type(label: str) -> str:
    """Construct an 'other:<snake_case_label>' semantic type."""
    return f"other:{to_snake_case(label)}"


@lru_cache(maxsize=1)
def load_synonyms() -> dict[str, list[str]]:
    """Load synonym dictionary from app/synonyms.json."""
    raw = json.loads(_SYNONYMS_PATH.read_text(encoding="utf-8"))
    return {str(k): [str(item) for item in v] for k, v in raw.items()}


@lru_cache(maxsize=1)
def _build_lookup() -> tuple[dict[str, str], list[tuple[str, str]]]:
    synonyms = load_synonyms()
    exact: dict[str, str] = {}
    all_pairs: list[tuple[str, str]] = []
    for sem_type, labels in synonyms.items():
        if sem_type not in VOCAB_SET:
            continue
        exact[clean_label_text(sem_type.replace(".", " "))] = sem_type
        for lbl in labels:
            cleaned = clean_label_text(lbl)
            if cleaned:
                exact.setdefault(cleaned, sem_type)
                all_pairs.append((cleaned, sem_type))
    return exact, all_pairs


def normalize_semantic_type(raw: str, fallback_label: str = "") -> str:
    """Ensure semantic_type is in VOCAB or strictly formatted as 'other:<snake_case_label>'."""
    candidate = (raw or "").strip()
    if candidate in VOCAB_SET:
        return candidate
    if candidate.startswith("other:"):
        suffix = candidate.removeprefix("other:")
        return make_other_semantic_type(suffix or fallback_label)
    matched, score = match_label_to_semantic_type(candidate or fallback_label)
    if matched in VOCAB_SET and score >= 0.82:
        return matched
    return make_other_semantic_type(candidate or fallback_label or "unknown")


def match_label_to_semantic_type(label: str, threshold: float = 82.0) -> tuple[str, float]:
    """Match a label (English, Hindi, or Bengali) to VOCAB or 'other:<snake_case>'."""
    cleaned = clean_label_text(label)
    if not cleaned:
        return make_other_semantic_type("unknown"), 0.0

    exact_map, all_pairs = _build_lookup()
    if cleaned in exact_map:
        return exact_map[cleaned], 0.96

    best_sem = ""
    best_score = 0.0
    for syn_clean, sem_type in all_pairs:
        score = float(fuzz.token_sort_ratio(cleaned, syn_clean))
        if score > best_score:
            best_score = score
            best_sem = sem_type

    if best_sem and best_score >= threshold:
        return best_sem, round(best_score / 100.0, 4)

    return make_other_semantic_type(cleaned), 0.4


def infer_data_type(semantic_type: str, kind: str | None = None) -> Literal["string", "date", "number", "bool"]:
    """Infer Fact/Field data_type from semantic_type and optional field kind."""
    if kind == "date" or semantic_type in {"person.dob", "doc.date_today"}:
        return "date"
    if kind == "checkbox":
        return "bool"
    if semantic_type in DEFAULT_DATA_TYPE:
        return DEFAULT_DATA_TYPE[semantic_type]
    return "string"
