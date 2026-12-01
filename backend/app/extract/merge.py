from __future__ import annotations

import re
import uuid
from datetime import date, datetime

from app.models import Fact, FactConflict, Profile

NAME_SEMANTIC_TYPES: frozenset[str] = frozenset(
    {
        "person.full_name",
        "person.first_name",
        "person.middle_name",
        "person.last_name",
        "person.father_name",
        "person.mother_name",
        "person.spouse_name",
    }
)

UPPERCASE_ID_TYPES: frozenset[str] = frozenset(
    {
        "id.pan",
        "bank.ifsc",
        "org.gst",
        "id.passport",
        "id.voter",
        "id.driving_license",
    }
)

_INDIAN_STATES: tuple[str, ...] = (
    "Andhra Pradesh",
    "Arunachal Pradesh",
    "Assam",
    "Bihar",
    "Chhattisgarh",
    "Goa",
    "Gujarat",
    "Haryana",
    "Himachal Pradesh",
    "Jharkhand",
    "Karnataka",
    "Kerala",
    "Madhya Pradesh",
    "Maharashtra",
    "Manipur",
    "Meghalaya",
    "Mizoram",
    "Nagaland",
    "Odisha",
    "Punjab",
    "Rajasthan",
    "Sikkim",
    "Tamil Nadu",
    "Telangana",
    "Tripura",
    "Uttar Pradesh",
    "Uttarakhand",
    "West Bengal",
    "Delhi",
    "New Delhi",
    "Chandigarh",
    "Puducherry",
    "Jammu and Kashmir",
    "Ladakh",
)

_PINCODE_RE = re.compile(r"\b([1-9]\d{5})\b")
_DATE_FORMATS: tuple[str, ...] = (
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%d.%m.%Y",
    "%m/%d/%Y",
    "%d %b %Y",
    "%d %B %Y",
    "%Y/%m/%d",
)


def collapse_whitespace(value: str) -> str:
    """Strip leading/trailing whitespace and collapse internal runs to single spaces."""
    return " ".join(value.split()).strip()


def unify_name_case(name: str) -> str:
    """Normalize personal name casing to consistent Title Case."""
    cleaned = collapse_whitespace(name)
    if not cleaned:
        return ""
    tokens = cleaned.split(" ")
    normalized: list[str] = []
    for tok in tokens:
        if len(tok) <= 2 and tok.replace(".", "").isalpha() and tok.isupper():
            normalized.append(tok)
        else:
            normalized.append(tok.capitalize())
    return " ".join(normalized)


def parse_date_iso(raw: str) -> date | None:
    """Parse common printed date strings into a Python date, or None."""
    cleaned = collapse_whitespace(raw)
    if not cleaned:
        return None
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    return None


def normalize_fact_value(value: str, semantic_type: str, data_type: str) -> str:
    """Normalize a fact value for consistent display and downstream mapping."""
    cleaned = collapse_whitespace(value)
    if not cleaned:
        return ""
    if semantic_type in NAME_SEMANTIC_TYPES:
        return unify_name_case(cleaned)
    if semantic_type in UPPERCASE_ID_TYPES:
        return re.sub(r"\s+", "", cleaned).upper()
    if semantic_type == "id.aadhaar":
        digits = re.sub(r"\D", "", cleaned)
        if len(digits) == 12:
            return f"{digits[0:4]} {digits[4:8]} {digits[8:12]}"
        return cleaned
    if semantic_type == "contact.email":
        return cleaned.lower()
    if semantic_type == "contact.mobile":
        digits = re.sub(r"\D", "", cleaned)
        if len(digits) == 12 and digits.startswith("91"):
            return digits[2:]
        return digits if len(digits) == 10 else cleaned
    if data_type == "date" or semantic_type in {"person.dob", "doc.date_today"}:
        parsed = parse_date_iso(cleaned)
        if parsed is not None:
            return parsed.isoformat()
    return cleaned


def comparison_key(value: str, semantic_type: str, data_type: str) -> str:
    """Produce a canonical comparison key to detect genuine value conflicts."""
    norm = normalize_fact_value(value, semantic_type, data_type)
    if semantic_type in NAME_SEMANTIC_TYPES:
        return re.sub(r"\s+", " ", norm).lower()
    if semantic_type == "id.aadhaar":
        return re.sub(r"\D", "", norm)
    if semantic_type in UPPERCASE_ID_TYPES:
        return re.sub(r"[^A-Z0-9]", "", norm.upper())
    return norm.lower()


def derive_facts(
    facts: list[Fact],
    reference_date: date | None = None,
) -> list[Fact]:
    """Derive child facts (name parts, age from dob, city/state/pincode from address)."""
    existing_types = {f.semantic_type for f in facts}
    derived: list[Fact] = []
    ref_today = reference_date or date.today()

    # 1. Name parts from person.full_name
    full_name_fact = next((f for f in facts if f.semantic_type == "person.full_name"), None)
    if full_name_fact is not None:
        parts = collapse_whitespace(full_name_fact.value).split(" ")
        if len(parts) >= 1 and "person.first_name" not in existing_types:
            derived.append(_make_derived(full_name_fact, "person.first_name", unify_name_case(parts[0]), "string"))
            existing_types.add("person.first_name")
        if len(parts) >= 3 and "person.middle_name" not in existing_types:
            middle = unify_name_case(" ".join(parts[1:-1]))
            derived.append(_make_derived(full_name_fact, "person.middle_name", middle, "string"))
            existing_types.add("person.middle_name")
        if len(parts) >= 2 and "person.last_name" not in existing_types:
            derived.append(_make_derived(full_name_fact, "person.last_name", unify_name_case(parts[-1]), "string"))
            existing_types.add("person.last_name")

    # 2. Age from person.dob
    dob_fact = next((f for f in facts if f.semantic_type == "person.dob"), None)
    if dob_fact is not None and "person.age" not in existing_types:
        dob = parse_date_iso(dob_fact.value)
        if dob is not None and dob <= ref_today:
            age = ref_today.year - dob.year - ((ref_today.month, ref_today.day) < (dob.month, dob.day))
            if 0 <= age <= 130:
                derived.append(_make_derived(dob_fact, "person.age", str(age), "number"))
                existing_types.add("person.age")

    # 3. Address pieces (pincode, state, city) from address.line1 / address.line2
    addr_facts = [f for f in facts if f.semantic_type in {"address.line1", "address.line2"}]
    if addr_facts:
        parent_addr = addr_facts[0]
        combined_addr = ", ".join(collapse_whitespace(f.value) for f in addr_facts if f.value.strip())

        pin_match = _PINCODE_RE.search(combined_addr)
        if pin_match and "address.pincode" not in existing_types:
            derived.append(_make_derived(parent_addr, "address.pincode", pin_match.group(1), "string"))
            existing_types.add("address.pincode")

        found_state: str | None = None
        lower_addr = combined_addr.lower()
        for state in sorted(_INDIAN_STATES, key=len, reverse=True):
            if re.search(rf"\b{re.escape(state.lower())}\b", lower_addr):
                found_state = state
                break
        if found_state and "address.state" not in existing_types:
            derived.append(_make_derived(parent_addr, "address.state", found_state, "string"))
            existing_types.add("address.state")

        if "address.city" not in existing_types:
            city = _extract_city_from_address(combined_addr, found_state)
            if city:
                derived.append(_make_derived(parent_addr, "address.city", unify_name_case(city), "string"))
                existing_types.add("address.city")

    return derived


def _extract_city_from_address(address: str, state: str | None) -> str | None:
    cleaned = _PINCODE_RE.sub("", address)
    if state:
        cleaned = re.sub(rf"\b{re.escape(state)}\b", "", cleaned, flags=re.IGNORECASE)
    tokens = [t.strip(" -") for t in cleaned.split(",") if t.strip(" -")]
    if len(tokens) >= 2:
        candidate = tokens[-1]
        if 2 <= len(candidate) <= 40 and not candidate.isdigit():
            return candidate
    return None


def _make_derived(parent: Fact, semantic_type: str, value: str, data_type: str) -> Fact:
    return Fact(
        id=f"fact_{uuid.uuid4().hex[:10]}",
        label_in_doc=f"derived:{parent.label_in_doc}",
        value=value,
        semantic_type=semantic_type,
        data_type=data_type,  # type: ignore[arg-type]
        confidence=round(max(0.0, min(1.0, parent.confidence * 0.95)), 4),
        source=parent.source.model_copy(deep=True),
    )


def merge_facts(
    facts: list[Fact],
    profile_id: str = "profile_1",
    profile_name: str | None = None,
    reference_date: date | None = None,
) -> Profile:
    """Normalize, deduplicate, detect conflicts, and derive facts into a single Profile."""
    normalized_facts: list[Fact] = []
    for f in facts:
        norm_val = normalize_fact_value(f.value, f.semantic_type, f.data_type)
        if not norm_val:
            continue
        normalized_facts.append(
            f.model_copy(update={"value": norm_val})
        )

    grouped: dict[str, list[Fact]] = {}
    for f in normalized_facts:
        grouped.setdefault(f.semantic_type, []).append(f)

    merged_primary: list[Fact] = []
    conflicts: list[FactConflict] = []

    for sem_type, candidates in grouped.items():
        # Deduplicate exact comparison-key duplicates keeping highest confidence
        by_key: dict[str, list[Fact]] = {}
        for cand in candidates:
            key = comparison_key(cand.value, sem_type, cand.data_type)
            by_key.setdefault(key, []).append(cand)

        unique_representatives = [
            max(group, key=lambda item: item.confidence)
            for group in by_key.values()
        ]
        unique_representatives.sort(key=lambda item: item.confidence, reverse=True)
        winner = unique_representatives[0]
        merged_primary.append(winner)

        if len(unique_representatives) > 1:
            conflicts.append(
                FactConflict(
                    semantic_type=sem_type,
                    conflict=True,
                    selected_fact_id=winner.id,
                    candidates=unique_representatives,
                )
            )

    derived = derive_facts(merged_primary, reference_date=reference_date)
    all_facts = merged_primary + derived

    resolved_name = profile_name
    if not resolved_name:
        full_name_fact = next((f for f in all_facts if f.semantic_type == "person.full_name"), None)
        resolved_name = full_name_fact.value if full_name_fact else "Primary Profile"

    return Profile(
        id=profile_id,
        name=resolved_name,
        facts=all_facts,
        conflicts=conflicts,
    )
