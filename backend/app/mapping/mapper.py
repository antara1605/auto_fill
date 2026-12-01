from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from app.analyzers.xlsx_form import TableTarget
from app.llm import LLM, LLMUnavailableError
from app.mapping.memory import lookup_memory
from app.mapping.transform import (
    assemble_address,
    assemble_or_split_name,
    extract_date_part,
    split_name,
    transform_for_field,
)
from app.mapping.validate import validate_field_value
from app.models import Fact, FormField, Mapping, Profile
from app.vocab import VOCAB_SET, clean_label_text, load_synonyms, match_label_to_semantic_type

_LLM_MAP_SYSTEM_PROMPT = """You map blank form fields onto extracted profile facts.

Strict rules:
1. Use ONLY the provided profile facts.
2. Return value=null if the required information is absent in the profile. NEVER guess or invent data.
3. For every non-null value, you MUST return non-empty source_fact_ids referencing exact fact IDs from the provided profile.
4. If the field provides options, your returned value MUST match one of those options exactly.
5. Return confidence in [0.0, 1.0]."""


class _LLMFieldMapping(BaseModel):
    field_id: str
    value: str | None = None
    source_fact_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str | None = None


class _LLMMapPayload(BaseModel):
    mappings: list[_LLMFieldMapping] = Field(default_factory=list)


def _index_profile(profile: Profile) -> tuple[dict[str, Fact], dict[str, Fact], set[str]]:
    """Return (facts_by_id, best_fact_by_semantic_type, conflicting_semantic_types)."""
    by_id: dict[str, Fact] = {}
    by_sem: dict[str, Fact] = {}
    for fact in profile.facts:
        by_id[fact.id] = fact
        prev = by_sem.get(fact.semantic_type)
        if prev is None or fact.confidence > prev.confidence:
            by_sem[fact.semantic_type] = fact
    conflict_sems = {c.semantic_type for c in profile.conflicts if c.conflict}
    return by_id, by_sem, conflict_sems


def _finalize_mapping(
    field: FormField,
    raw_value: str | None,
    source_fact_ids: list[str],
    confidence: float,
    profile: Profile,
    by_id: dict[str, Fact],
    conflict_sems: set[str],
    today: date | None = None,
    extra_reason: str | None = None,
) -> Mapping:
    valid_ids = [fid for fid in source_fact_ids if fid in by_id]
    if raw_value is None or not str(raw_value).strip() or not valid_ids:
        return Mapping(
            field_id=field.id,
            value=None,
            source_fact_ids=[],
            confidence=0.0,
            status="empty",
            reason=extra_reason or "No matching source fact",
        )

    primary_fact = by_id[valid_ids[0]]
    effective_raw = str(raw_value)
    # Never allow raw full_name to flow unsplit into first/middle/last name fields
    if field.semantic_type in {"person.first_name", "person.middle_name", "person.last_name"}:
        if primary_fact.semantic_type == "person.full_name" and (
            " ".join(effective_raw.split()).lower() == " ".join(primary_fact.value.split()).lower()
        ):
            first, middle, last = split_name(effective_raw)
            slot = {
                "person.first_name": first,
                "person.middle_name": middle,
                "person.last_name": last,
            }[field.semantic_type]
            if not slot:
                return Mapping(
                    field_id=field.id,
                    value=None,
                    source_fact_ids=[],
                    confidence=0.0,
                    status="empty",
                    reason="No name component after split_name",
                )
            effective_raw = slot

    transformed = transform_for_field(effective_raw, field, fact=primary_fact, today=today)
    is_valid, val_err = validate_field_value(transformed, field)

    has_conflict = (
        field.semantic_type in conflict_sems
        or any(by_id[fid].semantic_type in conflict_sems for fid in valid_ids)
    )

    reasons: list[str] = []
    if extra_reason:
        reasons.append(extra_reason)
    if has_conflict:
        reasons.append(f"Source conflict on {primary_fact.semantic_type}")
    if not is_valid and val_err:
        reasons.append(val_err)

    if is_valid and not has_conflict and confidence >= 0.85:
        status = "auto"
    else:
        status = "review"

    return Mapping(
        field_id=field.id,
        value=transformed,
        source_fact_ids=valid_ids,
        confidence=round(max(0.0, min(1.0, confidence)), 4),
        status=status,  # type: ignore[arg-type]
        reason="; ".join(reasons) if reasons else None,
    )


def _resolve_by_semantic_type(
    target_sem: str,
    field: FormField,
    profile: Profile,
    by_sem: dict[str, Fact],
) -> tuple[str | None, list[str], float]:
    # Name parts always go through split_name/assemble_or_split_name, never raw full_name
    if target_sem in {"person.first_name", "person.middle_name", "person.last_name"}:
        val, ids = assemble_or_split_name(profile, target_sem)
        if val is not None and ids:
            return val, ids, min(by_sem_id_conf(profile, ids), 0.94)
        return None, [], 0.0

    # Direct exact fact lookup
    if target_sem in by_sem:
        fact = by_sem[target_sem]
        return fact.value, [fact.id], fact.confidence

    # Deterministic name/address assembly
    if target_sem == "person.full_name":
        val, ids = assemble_or_split_name(profile, target_sem)
        if val is not None and ids:
            avg_conf = min(by_sem_id_conf(profile, ids), 0.92)
            return val, ids, avg_conf

    if target_sem == "address.line1":
        val, ids = assemble_address(profile, target_sem)
        if val is not None and ids:
            return val, ids, min(by_sem_id_conf(profile, ids), 0.90)

    # Split DOB fields (e.g. "Birth Day", "DOB Month", "DOB Year")
    if "person.dob" in by_sem and _looks_like_dob_part(field.label):
        dob_fact = by_sem["person.dob"]
        part = extract_date_part(dob_fact.value, field.label)
        if part is not None:
            return part, [dob_fact.id], dob_fact.confidence

    return None, [], 0.0


def by_sem_id_conf(profile: Profile, ids: list[str]) -> float:
    by_id = {f.id: f.confidence for f in profile.facts}
    vals = [by_id[i] for i in ids if i in by_id]
    return min(vals) if vals else 0.85


def _looks_like_dob_part(label: str) -> bool:
    low = label.lower()
    has_part = any(k in low for k in ("day", "month", "year", "dd", "mm", "yyyy"))
    has_dob = any(k in low for k in ("dob", "birth", "date"))
    return has_part and has_dob


def _layer2_fuzzy_match(
    field: FormField,
    profile: Profile,
    by_sem: dict[str, Fact],
) -> tuple[Fact | None, float]:
    norm_lbl = clean_label_text(field.label)
    if not norm_lbl:
        return None, 0.0

    # 2a. Synonym-dictionary match (EN/HI/BN)
    syn_sem, syn_score = match_label_to_semantic_type(field.label, threshold=85.0)
    if syn_sem in VOCAB_SET and syn_sem in by_sem:
        fact = by_sem[syn_sem]
        return fact, min(fact.confidence, syn_score)

    # 2b. RapidFuzz token_set_ratio >= 88 against fact labels & synonyms
    synonyms = load_synonyms()
    best_fact: Fact | None = None
    best_ratio = 0.0

    for fact in profile.facts:
        candidates = [clean_label_text(fact.label_in_doc)]
        for syn in synonyms.get(fact.semantic_type, []):
            candidates.append(clean_label_text(syn))
        for cand in candidates:
            if not cand:
                continue
            ratio = float(fuzz.token_set_ratio(norm_lbl, cand))
            if ratio >= 88.0 and ratio > best_ratio:
                best_ratio = ratio
                best_fact = fact

    if best_fact is not None:
        return best_fact, min(best_fact.confidence, round(best_ratio / 100.0, 4))
    return None, 0.0


def _layer3_llm_batch(
    unresolved: list[FormField],
    profile: Profile,
    llm: LLM,
    by_id: dict[str, Fact],
    conflict_sems: set[str],
    today: date | None,
) -> dict[str, Mapping]:
    results: dict[str, Mapping] = {}
    if not unresolved:
        return results

    # Group by section, max 15 fields per LLM call
    by_section: dict[str, list[FormField]] = {}
    for fld in unresolved:
        by_section.setdefault(fld.section or "__default__", []).append(fld)

    compact_facts = [
        {
            "id": f.id,
            "label_in_doc": f.label_in_doc,
            "semantic_type": f.semantic_type,
            "value": f.value,
            "data_type": f.data_type,
        }
        for f in profile.facts
    ]

    for _, sec_fields in by_section.items():
        for start in range(0, len(sec_fields), 15):
            batch = sec_fields[start : start + 15]
            field_specs = [
                {
                    "field_id": f.id,
                    "label": f.label,
                    "semantic_type": f.semantic_type,
                    "kind": f.kind,
                    "format": f.format,
                    "options": f.options,
                    "max_len": f.max_len,
                    "section": f.section,
                }
                for f in batch
            ]
            try:
                payload = llm.chat_json(
                    system=_LLM_MAP_SYSTEM_PROMPT,
                    user=json.dumps({"fields": field_specs, "profile": compact_facts}, ensure_ascii=False),
                    schema=_LLMMapPayload,
                )
            except LLMUnavailableError:
                continue

            by_fid = {f.id: f for f in batch}
            for item in payload.mappings:
                fld = by_fid.get(item.field_id)
                if fld is None:
                    continue
                if item.value is None or not str(item.value).strip():
                    results[fld.id] = Mapping(
                        field_id=fld.id,
                        value=None,
                        source_fact_ids=[],
                        confidence=0.0,
                        status="empty",
                        reason=item.reason or "Absent in profile",
                    )
                    continue

                valid_ids = [fid for fid in item.source_fact_ids if fid in by_id]
                if not valid_ids:
                    # Reject hallucinated/ungrounded LLM output
                    results[fld.id] = Mapping(
                        field_id=fld.id,
                        value=None,
                        source_fact_ids=[],
                        confidence=0.0,
                        status="empty",
                        reason="Rejected LLM answer: missing valid source_fact_ids",
                    )
                    continue

                mapped = _finalize_mapping(
                    field=fld,
                    raw_value=item.value,
                    source_fact_ids=valid_ids,
                    confidence=item.confidence,
                    profile=profile,
                    by_id=by_id,
                    conflict_sems=conflict_sems,
                    today=today,
                    extra_reason=item.reason,
                )

                # ONE targeted retry if validation failed on an LLM-sourced value
                if mapped.status == "review" and mapped.value is not None:
                    is_ok, err = validate_field_value(mapped.value, fld)
                    if not is_ok and err:
                        mapped = _retry_single_llm_field(
                            fld=fld,
                            bad_value=mapped.value,
                            err_msg=err,
                            compact_facts=compact_facts,
                            llm=llm,
                            profile=profile,
                            by_id=by_id,
                            conflict_sems=conflict_sems,
                            today=today,
                            fallback=mapped,
                        )
                results[fld.id] = mapped

    return results


def _retry_single_llm_field(
    fld: FormField,
    bad_value: str,
    err_msg: str,
    compact_facts: list[dict[str, Any]],
    llm: LLM,
    profile: Profile,
    by_id: dict[str, Fact],
    conflict_sems: set[str],
    today: date | None,
    fallback: Mapping,
) -> Mapping:
    try:
        retry_payload = llm.chat_json(
            system=_LLM_MAP_SYSTEM_PROMPT,
            user=json.dumps(
                {
                    "retry_reason": f"Previous value '{bad_value}' failed validation: {err_msg}",
                    "field": {
                        "field_id": fld.id,
                        "label": fld.label,
                        "semantic_type": fld.semantic_type,
                        "kind": fld.kind,
                        "format": fld.format,
                        "options": fld.options,
                        "max_len": fld.max_len,
                    },
                    "profile": compact_facts,
                },
                ensure_ascii=False,
            ),
            schema=_LLMMapPayload,
        )
    except LLMUnavailableError:
        return fallback

    for item in retry_payload.mappings:
        if item.field_id == fld.id and item.value is not None:
            valid_ids = [fid for fid in item.source_fact_ids if fid in by_id]
            if valid_ids:
                return _finalize_mapping(
                    field=fld,
                    raw_value=item.value,
                    source_fact_ids=valid_ids,
                    confidence=item.confidence,
                    profile=profile,
                    by_id=by_id,
                    conflict_sems=conflict_sems,
                    today=today,
                    extra_reason=item.reason,
                )
    return fallback


def map_fields(
    fields: list[FormField],
    profile: Profile,
    llm: LLM | None = None,
    memory_path: Path | None = None,
    today: date | None = None,
) -> list[Mapping]:
    """Map profile facts onto form fields using 3 deterministic/LLM layers."""
    by_id, by_sem, conflict_sems = _index_profile(profile)
    resolved: dict[str, Mapping] = {}
    unresolved: list[FormField] = []

    for fld in fields:
        if fld.skip:
            resolved[fld.id] = Mapping(
                field_id=fld.id,
                value=None,
                source_fact_ids=[],
                confidence=1.0,
                status="skipped",
                reason=fld.skip_reason or "skipped",
            )
            continue

        # Layer 1: exact semantic_type (or deterministic name/address/dob derivation)
        val, src_ids, conf = _resolve_by_semantic_type(fld.semantic_type, fld, profile, by_sem)
        if val is not None and src_ids:
            resolved[fld.id] = _finalize_mapping(
                field=fld,
                raw_value=val,
                source_fact_ids=src_ids,
                confidence=conf,
                profile=profile,
                by_id=by_id,
                conflict_sems=conflict_sems,
                today=today,
            )
            continue

        # Name parts never fall back to raw full_name in Layer 2/3 when absent after split_name
        if fld.semantic_type in {"person.first_name", "person.middle_name", "person.last_name"}:
            resolved[fld.id] = Mapping(
                field_id=fld.id,
                value=None,
                source_fact_ids=[],
                confidence=0.0,
                status="empty",
                reason="Name component absent after split_name",
            )
            continue

        # Feedback memory (consulted before Layer 2)
        mem_sem = lookup_memory(fld.label, memory_path)
        if mem_sem:
            m_val, m_ids, m_conf = _resolve_by_semantic_type(mem_sem, fld, profile, by_sem)
            if m_val is not None and m_ids:
                resolved[fld.id] = _finalize_mapping(
                    field=fld,
                    raw_value=m_val,
                    source_fact_ids=m_ids,
                    confidence=max(m_conf, 0.90),
                    profile=profile,
                    by_id=by_id,
                    conflict_sems=conflict_sems,
                    today=today,
                    extra_reason=f"Matched via feedback memory ({mem_sem})",
                )
                continue

        # Layer 2: synonym dictionary + rapidfuzz >= 88
        l2_fact, l2_conf = _layer2_fuzzy_match(fld, profile, by_sem)
        if l2_fact is not None:
            resolved[fld.id] = _finalize_mapping(
                field=fld,
                raw_value=l2_fact.value,
                source_fact_ids=[l2_fact.id],
                confidence=l2_conf,
                profile=profile,
                by_id=by_id,
                conflict_sems=conflict_sems,
                today=today,
            )
            continue

        unresolved.append(fld)

    # Layer 3: LLM for leftovers only
    if unresolved and llm is not None:
        llm_results = _layer3_llm_batch(
            unresolved=unresolved,
            profile=profile,
            llm=llm,
            by_id=by_id,
            conflict_sems=conflict_sems,
            today=today,
        )
        resolved.update(llm_results)

    # Return mappings in original field order; flag duplicate non-empty values in same section as "review"
    final_mappings: list[Mapping] = []
    for fld in fields:
        if fld.id in resolved:
            final_mappings.append(resolved[fld.id])
        else:
            final_mappings.append(
                Mapping(
                    field_id=fld.id,
                    value=None,
                    source_fact_ids=[],
                    confidence=0.0,
                    status="empty",
                    reason="No matching fact in profile",
                )
            )

    field_by_id = {f.id: f for f in fields}
    dup_groups: dict[tuple[str, str], list[int]] = {}
    for idx, m in enumerate(final_mappings):
        if m.status in {"skipped", "empty"} or m.value is None or not m.value.strip():
            continue
        sec = field_by_id[m.field_id].section or "__default__"
        dup_groups.setdefault((sec, m.value.strip().lower()), []).append(idx)

    for _, indices in dup_groups.items():
        if len(indices) >= 2:
            for idx in indices:
                old = final_mappings[idx]
                msg = "Duplicate value within same section"
                new_reason = f"{old.reason}; {msg}" if old.reason else msg
                final_mappings[idx] = old.model_copy(update={"status": "review", "reason": new_reason})

    return final_mappings


def map_table_target(
    table_target: TableTarget,
    profiles: list[Profile],
    llm: LLM | None = None,
    memory_path: Path | None = None,
    today: date | None = None,
) -> list[list[Mapping]]:
    """Map XLSX table columns once by header meaning, then emit one Mapping row per profile."""
    if not profiles or not table_target.columns:
        return []

    # Map columns once using first profile (or combined column schema) to lock semantic assignments
    template_mappings = map_fields(
        table_target.columns,
        profiles[0],
        llm=llm,
        memory_path=memory_path,
        today=today,
    )
    first_by_id = {f.id: f for f in profiles[0].facts}

    col_semantic_overrides: dict[str, str] = {}
    for col, m in zip(table_target.columns, template_mappings):
        if m.source_fact_ids:
            src_fact = first_by_id.get(m.source_fact_ids[0])
            if src_fact is not None:
                col_semantic_overrides[col.id] = src_fact.semantic_type

    reusable_cols = [
        col.model_copy(update={"semantic_type": col_semantic_overrides.get(col.id, col.semantic_type)})
        for col in table_target.columns
    ]

    rows_mappings: list[list[Mapping]] = []
    for prof in profiles:
        # Subsequent rows reuse deterministic column semantics without extra LLM calls
        row_map = map_fields(
            reusable_cols,
            prof,
            llm=None,
            memory_path=memory_path,
            today=today,
        )
        rows_mappings.append(row_map)
    return rows_mappings
