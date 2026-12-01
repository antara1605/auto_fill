from __future__ import annotations

import re

from app.extract.merge import parse_date_iso
from app.models import FormField

_PAN_RE = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")
_PINCODE_RE = re.compile(r"^[1-9][0-9]{5}$")
_IFSC_RE = re.compile(r"^[A-Z]{4}0[A-Z0-9]{6}$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_AADHAAR_DIGITS_RE = re.compile(r"^\d{12}$")

# Verhoeff multiplication, permutation, and inverse tables for Aadhaar checksum
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def verhoeff_validate(number: str) -> bool:
    """Validate a numeric string with the Verhoeff checksum (used by UIDAI Aadhaar)."""
    if not number.isdigit():
        return False
    c = 0
    for idx, ch in enumerate(reversed(number)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][int(ch)]]
    return c == 0


def verhoeff_compute_check_digit(partial: str) -> str:
    """Compute the Verhoeff check digit for a digit prefix (useful for fixtures/tests)."""
    inv = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)
    c = 0
    for idx, ch in enumerate(reversed(partial)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(idx + 1) % 8][int(ch)]]
    return str(inv[c])


def validate_field_value(value: str | None, field: FormField) -> tuple[bool, str | None]:
    """Validate a mapped value against semantic, format, length, and option constraints."""
    if value is None or not value.strip():
        return False, "Empty value"

    val = value.strip()
    sem = field.semantic_type

    if field.max_len is not None and len(val) > field.max_len:
        return False, f"Value length {len(val)} exceeds max_len {field.max_len}"

    if field.kind in {"dropdown", "radio"} and field.options:
        if val not in field.options:
            return False, f"Value '{val}' is not one of allowed options {field.options}"

    if sem == "id.pan":
        if not _PAN_RE.match(val):
            return False, f"Invalid PAN format '{val}' (expected AAAAA9999A)"

    elif sem == "address.pincode":
        if not _PINCODE_RE.match(val):
            return False, f"Invalid pincode '{val}' (expected 6 digits)"

    elif sem == "bank.ifsc":
        if not _IFSC_RE.match(val):
            return False, f"Invalid IFSC format '{val}' (expected AAAA0XXXXXX)"

    elif sem == "contact.email":
        if not _EMAIL_RE.match(val):
            return False, f"Invalid email format '{val}'"

    elif sem == "id.aadhaar":
        digits = re.sub(r"[\s-]+", "", val)
        if not _AADHAAR_DIGITS_RE.match(digits):
            return False, f"Invalid Aadhaar '{val}' (expected 12 digits)"
        if not verhoeff_validate(digits):
            return False, f"Aadhaar '{val}' failed Verhoeff checksum"

    elif field.kind == "date" or sem in {"person.dob", "doc.date_today"}:
        if not _is_valid_date_str(val):
            return False, f"Invalid date '{val}'"

    return True, None


def _is_valid_date_str(val: str) -> bool:
    if parse_date_iso(val) is not None:
        return True
    # Support DDMMYYYY compact comb date
    if re.fullmatch(r"\d{8}", val):
        dd = f"{val[0:2]}/{val[2:4]}/{val[4:8]}"
        if parse_date_iso(dd) is not None:
            return True
    # Support split 2-digit day/month or 4-digit year
    if re.fullmatch(r"\d{2}", val):
        return 1 <= int(val) <= 31
    if re.fullmatch(r"\d{4}", val):
        return 1900 <= int(val) <= 2100
    return False
