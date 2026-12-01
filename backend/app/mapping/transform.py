from __future__ import annotations

import re
from datetime import date
from typing import Iterable

from app.extract.merge import collapse_whitespace, parse_date_iso, unify_name_case
from app.models import Fact, FormField, Profile

_NUMERIC_LABEL_RE = re.compile(
    r"\b(amount|income|salary|total|balance|age|marks|score|fee|price|qty|quantity|count|years)\b",
    re.IGNORECASE,
)

_GENDER_SYNONYMS: dict[str, str] = {
    "m": "male",
    "male": "male",
    "man": "male",
    "boy": "male",
    "पुरुष": "male",
    "পুরুষ": "male",
    "f": "female",
    "female": "female",
    "woman": "female",
    "girl": "female",
    "महिला": "female",
    "स्त्री": "female",
    "মহিলা": "female",
    "নারী": "female",
    "o": "other",
    "other": "other",
    "transgender": "other",
    "third gender": "other",
    "अन्य": "other",
    "অন্যান্য": "other",
}

_BOOL_SYNONYMS: dict[str, str] = {
    "y": "yes",
    "yes": "yes",
    "true": "yes",
    "1": "yes",
    "checked": "yes",
    "हाँ": "yes",
    "हां": "yes",
    "হ্যাঁ": "yes",
    "n": "no",
    "no": "no",
    "false": "no",
    "0": "no",
    "unchecked": "no",
    "नहीं": "no",
    "না": "no",
}

_MARITAL_SYNONYMS: dict[str, str] = {
    "married": "married",
    "विवाहित": "married",
    "বিবাহিত": "married",
    "single": "single",
    "unmarried": "unmarried",
    "अविवाहित": "unmarried",
    "অবিবাহিত": "unmarried",
}


def format_date_value(raw_date: str, target_format: str | None = None, is_comb: bool = False) -> str | None:
    """Format a parsed date string into the field's target format (default DD/MM/YYYY)."""
    dt = parse_date_iso(raw_date)
    if dt is None:
        return None

    fmt = (target_format or "").strip()
    if not fmt:
        return dt.strftime("%d%m%Y") if is_comb else dt.strftime("%d/%m/%Y")

    upper = fmt.upper()
    if upper in {"DD/MM/YYYY", "DD-MM-YYYY", "YYYY-MM-DD", "MM/DD/YYYY", "DDMMYYYY", "YYYY/MM/DD"}:
        mapping = {
            "DD/MM/YYYY": "%d/%m/%Y",
            "DD-MM-YYYY": "%d-%m-%Y",
            "YYYY-MM-DD": "%Y-%m-%d",
            "MM/DD/YYYY": "%m/%d/%Y",
            "DDMMYYYY": "%d%m%Y",
            "YYYY/MM/DD": "%Y/%m/%d",
        }
        return dt.strftime(mapping[upper])

    # Support Python strftime format directly if supplied
    if "%" in fmt:
        return dt.strftime(fmt)

    # Generic token replacement (YYYY, MM, DD)
    out = upper.replace("YYYY", f"{dt.year:04d}").replace("MM", f"{dt.month:02d}").replace("DD", f"{dt.day:02d}")
    return out


def extract_date_part(raw_date: str, label: str) -> str | None:
    """Extract DD, MM, or YYYY when a form splits DOB across three separate fields."""
    dt = parse_date_iso(raw_date)
    if dt is None:
        return None
    low = label.lower()
    if any(k in low for k in ("day", "dd", "birth day")):
        return f"{dt.day:02d}"
    if any(k in low for k in ("month", "mm", "birth month")):
        return f"{dt.month:02d}"
    if any(k in low for k in ("year", "yyyy", "birth year")):
        return f"{dt.year:04d}"
    return None


def normalize_mobile_10(value: str) -> str:
    """Normalize phone/mobile numbers to 10 digits (dropping +91 or leading 0)."""
    digits = re.sub(r"\D", "", value)
    if len(digits) == 12 and digits.startswith("91"):
        return digits[2:]
    if len(digits) == 11 and digits.startswith("0"):
        return digits[1:]
    return digits or collapse_whitespace(value)


def strip_numeric_formatting(value: str) -> str:
    """Strip currency symbols and commas from numeric values."""
    cleaned = re.sub(r"[₹$€£,]", "", value)
    cleaned = re.sub(r"\b(?:INR|Rs\.?|USD)\b", "", cleaned, flags=re.IGNORECASE)
    return collapse_whitespace(cleaned)


def match_option(value: str, options: Iterable[str]) -> str | None:
    """Match a candidate value to one of the field's exact options using synonyms."""
    opt_list = [o for o in options if o.strip()]
    if not opt_list:
        return None

    val_clean = collapse_whitespace(value).lower()
    if not val_clean:
        return None

    # 1. Exact case-insensitive match
    for opt in opt_list:
        if opt.strip().lower() == val_clean:
            return opt

    # 2. Canonical synonym lookup
    canon_val = (
        _GENDER_SYNONYMS.get(val_clean)
        or _BOOL_SYNONYMS.get(val_clean)
        or _MARITAL_SYNONYMS.get(val_clean)
        or val_clean
    )
    for opt in opt_list:
        opt_low = opt.strip().lower()
        canon_opt = (
            _GENDER_SYNONYMS.get(opt_low)
            or _BOOL_SYNONYMS.get(opt_low)
            or _MARITAL_SYNONYMS.get(opt_low)
            or opt_low
        )
        if canon_val == canon_opt:
            return opt

    # 3. Prefix/initial match (e.g. "M" -> "Male")
    for opt in opt_list:
        if len(val_clean) == 1 and opt.strip().lower().startswith(val_clean):
            return opt

    return None


def split_name(full_name: str) -> tuple[str, str, str]:
    """Split a full name into (first_name, middle_name, last_name) without duplicating full_name."""
    tokens = [t for t in collapse_whitespace(full_name).split(" ") if t]
    if not tokens:
        return "", "", ""
    if len(tokens) == 1:
        return unify_name_case(tokens[0]), "", ""
    if len(tokens) == 2:
        return unify_name_case(tokens[0]), "", unify_name_case(tokens[1])
    return (
        unify_name_case(tokens[0]),
        unify_name_case(" ".join(tokens[1:-1])),
        unify_name_case(tokens[-1]),
    )


def assemble_or_split_name(profile: Profile, target_sem: str) -> tuple[str | None, list[str]]:
    """Derive full_name from parts or parts from full_name using split_name."""
    by_sem = {f.semantic_type: f for f in profile.facts}

    if target_sem in {"person.first_name", "person.middle_name", "person.last_name"}:
        full = by_sem.get("person.full_name")
        if target_sem in by_sem:
            explicit = by_sem[target_sem]
            # Never allow an unsplit multi-word full_name copied into a sub-part
            if not (full and collapse_whitespace(explicit.value).lower() == collapse_whitespace(full.value).lower() and " " in explicit.value.strip()):
                return explicit.value, [explicit.id]
        if full:
            first, middle, last = split_name(full.value)
            chosen = {"person.first_name": first, "person.middle_name": middle, "person.last_name": last}[target_sem]
            if chosen:
                return chosen, [full.id]
            return None, []
        return None, []

    if target_sem in by_sem:
        return by_sem[target_sem].value, [by_sem[target_sem].id]

    if target_sem == "person.full_name":
        parts: list[str] = []
        src_ids: list[str] = []
        for k in ("person.first_name", "person.middle_name", "person.last_name"):
            if k in by_sem and by_sem[k].value.strip():
                parts.append(by_sem[k].value.strip())
                src_ids.append(by_sem[k].id)
        if parts:
            return unify_name_case(" ".join(parts)), src_ids

    return None, []


def assemble_address(profile: Profile, target_sem: str) -> tuple[str | None, list[str]]:
    """Combine address parts if full address is needed or return matching part."""
    by_sem = {f.semantic_type: f for f in profile.facts}
    if target_sem in by_sem:
        return by_sem[target_sem].value, [by_sem[target_sem].id]

    if target_sem == "address.line1":
        parts: list[str] = []
        src_ids: list[str] = []
        for k in ("address.line2", "address.city", "address.district", "address.state", "address.pincode"):
            if k in by_sem and by_sem[k].value.strip():
                parts.append(by_sem[k].value.strip())
                src_ids.append(by_sem[k].id)
        if parts:
            return ", ".join(parts), src_ids

    return None, []


def transform_for_field(
    raw_value: str,
    field: FormField,
    fact: Fact | None = None,
    today: date | None = None,
) -> str:
    """Apply deterministic formatting/normalization rules for a target FormField."""
    value = collapse_whitespace(raw_value)
    sem = field.semantic_type

    if sem == "doc.date_today":
        ref_day = today or date.today()
        formatted = format_date_value(ref_day.isoformat(), field.format, is_comb=(field.kind == "comb"))
        return formatted or ref_day.strftime("%d/%m/%Y")

    # Date formatting and DD/MM/YYYY comb or split parts
    if field.kind == "date" or sem == "person.dob" or (fact and fact.data_type == "date"):
        part = extract_date_part(value, field.label)
        if part is not None and not any(k in field.label.lower() for k in ("date of birth", "dob", "birth date")):
            return part
        is_comb_date = field.kind == "comb" or (field.max_len == 8 and (field.format or "").upper() in {"", "DDMMYYYY"})
        formatted = format_date_value(value, field.format, is_comb=is_comb_date)
        if formatted is not None:
            return formatted

    # Choice / checkbox / radio / dropdown option matching
    if field.options:
        matched = match_option(value, field.options)
        if matched is not None:
            return matched
    elif field.kind == "checkbox":
        canon = _BOOL_SYNONYMS.get(value.lower())
        if canon == "yes":
            return "true"
        if canon == "no":
            return "false"

    # Mobile normalization
    if sem == "contact.mobile":
        return normalize_mobile_10(value)

    # Numeric field cleanup
    if (fact and fact.data_type == "number") or _NUMERIC_LABEL_RE.search(field.label):
        return strip_numeric_formatting(value)

    # Uppercase IDs & comb normalization
    if sem in {"id.pan", "bank.ifsc", "org.gst"}:
        return re.sub(r"\s+", "", value).upper()
    if sem == "id.aadhaar" and field.kind == "comb":
        return re.sub(r"\D", "", value)
    if field.kind == "comb":
        return re.sub(r"\s+", "", value).upper() if sem.startswith("id.") or sem.startswith("bank.") else value

    return value
