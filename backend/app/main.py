from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from app.analyzers import SUPPORTED_FORM_EXTENSIONS, analyze_form_detailed
from app.analyzers.pdf_form import draw_annotated_boxes
from app.analyzers.xlsx_form import TableTarget
from app.config import Settings, get_settings
from app.extract.classifier import ClassificationResult, classify_document
from app.extract.facts import extract_facts, extract_sheet_profiles
from app.extract.merge import merge_facts, normalize_fact_value
from app.llm import LLM
from app.mapping.mapper import map_fields, map_table_target
from app.mapping.memory import record_feedback
from app.mapping.transform import transform_for_field
from app.mapping.validate import validate_field_value
from app.models import Fact, FieldKind, FormField, Mapping, Profile
from app.readers import SUPPORTED_SOURCE_EXTENSIONS, read_source_document
from app.readers.common import LibreOfficeNotFoundError, PageContent, SheetContent, convert_with_soffice
from app.store import (
    SessionStore,
    cleanup_old_sessions,
    create_session,
    get_session,
    mask_pii,
    sanitize_filename,
    to_jsonable,
)
from app.writers import write_filled_form
from app.writers.xlsx_writer import ProtectedSheetError, UnexpectedWriteError

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB per file
logger = logging.getLogger("autofill")


class SessionCreateResponse(BaseModel):
    """Response payload for session creation."""

    session_id: str


class SourceItemSummary(BaseModel):
    """Cached source document summary and layout_text returned by sources API."""

    filename: str
    file_type: str
    page_count: int
    status: str
    layout_text: str = ""
    error: str | None = None
    pages: list[PageContent] | None = None
    sheets: list[SheetContent] | None = None


class SourcesResponse(BaseModel):
    """Response payload for source upload and listing endpoints."""

    session_id: str
    sources: list[SourceItemSummary] = Field(default_factory=list)


class SourceClassificationItem(BaseModel):
    """Classification output for a single uploaded source."""

    filename: str
    classification: ClassificationResult


class ProfileResponse(BaseModel):
    """Response payload containing extracted and merged profiles."""

    session_id: str
    profiles: list[Profile] = Field(default_factory=list)
    classifications: list[SourceClassificationItem] = Field(default_factory=list)


class FactPatchRequest(BaseModel):
    """Payload to manually update an extracted or conflicting fact value."""

    value: str
    semantic_type: str | None = None
    resolve_conflict: bool = True


class FormFieldsResponse(BaseModel):
    """Response payload for form analysis and field listing."""

    session_id: str
    filename: str
    file_type: str
    page_count: int
    fields: list[FormField] = Field(default_factory=list)
    table_targets: list[TableTarget] = Field(default_factory=list)
    protected_sheets: list[str] = Field(default_factory=list)


class FormFieldPatchRequest(BaseModel):
    """Payload to manually adjust a discovered form field."""

    label: str | None = None
    semantic_type: str | None = None
    kind: FieldKind | None = None
    options: list[str] | None = None
    format: str | None = None
    max_len: int | None = None
    section: str | None = None
    skip: bool | None = None
    skip_reason: str | None = None


class TableMappingResult(BaseModel):
    """Row-wise mappings for an XLSX TableTarget."""

    sheet: str
    header_row: int
    first_empty_row: int
    rows: list[list[Mapping]] = Field(default_factory=list)


class MapRequest(BaseModel):
    """Optional request body for POST /api/sessions/{id}/map."""

    profile_id: str | None = None


class MappingsResponse(BaseModel):
    """Response payload for field-to-fact mappings."""

    session_id: str
    profile_id: str
    mappings: list[Mapping] = Field(default_factory=list)
    table_mappings: list[TableMappingResult] = Field(default_factory=list)


class MappingPatchRequest(BaseModel):
    """Payload to manually override a mapping value or choose another source fact."""

    value: str | None = None
    source_fact_id: str | None = None
    semantic_type: str | None = None


class FillResponse(BaseModel):
    """Response payload for form filling endpoint."""

    session_id: str
    filename: str
    download_url: str
    preview_pages: int


def _emit_event(
    queues: dict[str, list[asyncio.Queue[dict[str, Any]]]],
    session_id: str,
    stage: str,
    message: str,
    progress: int,
    status: str = "running",
) -> None:
    event = {"stage": stage, "message": mask_pii(message), "progress": progress, "status": status}
    logger.info("[%s] %s (%d%%): %s", session_id, stage, progress, event["message"])
    for q in list(queues.get(session_id, [])):
        try:
            q.put_nowait(event)
        except asyncio.QueueFull:
            pass


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the AutoFill FastAPI application."""
    cfg = settings or get_settings()
    event_queues: dict[str, list[asyncio.Queue[dict[str, Any]]]] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        _app.state.shutting_down = False
        cleanup_old_sessions(cfg.data_dir, max_age_hours=24.0)

        async def _cleanup_loop() -> None:
            while not _app.state.shutting_down:
                await asyncio.sleep(3600)
                cleanup_old_sessions(cfg.data_dir, max_age_hours=24.0)

        task = asyncio.create_task(_cleanup_loop())
        try:
            yield
        finally:
            _app.state.shutting_down = True
            task.cancel()

    app = FastAPI(title="AutoFill API", version="0.1.0", lifespan=lifespan)
    app.state.settings = cfg
    app.state.event_queues = event_queues
    app.state.shutting_down = False

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/sessions", response_model=SessionCreateResponse)
    def create_new_session() -> SessionCreateResponse:
        store = create_session(cfg.data_dir)
        store.save_state("sources", [])
        store.log_stage("session_created", {"session_id": store.session_id})
        return SessionCreateResponse(session_id=store.session_id)

    @app.post("/api/sessions/{session_id}/sources", response_model=SourcesResponse)
    async def upload_sources(
        session_id: str,
        files: list[UploadFile] = File(...),
    ) -> SourcesResponse:
        store = _resolve_store(cfg.data_dir, session_id)
        existing_raw: list[dict[str, Any]] = store.load_state("sources") or []
        by_name: dict[str, SourceItemSummary] = {
            item["filename"]: SourceItemSummary.model_validate(item) for item in existing_raw
        }

        ocr_override = getattr(app.state, "ocr_engine", None)

        for upload in files:
            raw_name = upload.filename or "unnamed"
            safe_name = sanitize_filename(raw_name)
            ext = Path(safe_name).suffix.lower()
            if ext not in SUPPORTED_SOURCE_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file format '{ext}' for '{raw_name}'. Supported: {sorted(SUPPORTED_SOURCE_EXTENSIONS)}",
                )

            content = await upload.read()
            if len(content) > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"File '{raw_name}' exceeds the 25 MB size limit.",
                )
            _emit_event(event_queues, session_id, "sources", f"Reading {safe_name}...", 25)
            saved_path = store.save_source(safe_name, content)
            summary = await asyncio.to_thread(
                _process_and_cache_source,
                store,
                saved_path,
                ocr_override,
            )
            by_name[summary.filename] = summary

        ordered = list(by_name.values())
        store.save_state("sources", to_jsonable(ordered))
        store.log_stage("sources", ordered)
        _emit_event(event_queues, session_id, "sources", f"Processed {len(ordered)} source file(s).", 100, "done")
        return SourcesResponse(session_id=session_id, sources=ordered)

    @app.get("/api/sessions/{session_id}/sources", response_model=SourcesResponse)
    def list_sources(session_id: str) -> SourcesResponse:
        store = _resolve_store(cfg.data_dir, session_id)
        cached: list[dict[str, Any]] = store.load_state("sources") or []
        summaries = [SourceItemSummary.model_validate(item) for item in cached]
        return SourcesResponse(session_id=session_id, sources=summaries)

    @app.post("/api/sessions/{session_id}/extract", response_model=ProfileResponse)
    def run_extraction(session_id: str) -> ProfileResponse:
        store = _resolve_store(cfg.data_dir, session_id)
        cached: list[dict[str, Any]] = store.load_state("sources") or []
        if not cached:
            raise HTTPException(status_code=400, detail="No source documents uploaded for this session.")

        sources = [SourceItemSummary.model_validate(item) for item in cached]
        llm_client: LLM = getattr(app.state, "llm", None) or LLM(settings=cfg, log_path=store.llm_log_path)
        _emit_event(event_queues, session_id, "extract", "Classifying and extracting facts...", 30)

        classifications: list[SourceClassificationItem] = []
        raw_facts_pool: list[Fact] = []
        tabular_profiles: list[Profile] = []

        for src in sources:
            if src.status != "ready":
                continue

            first_text = ""
            if src.pages:
                first_text = src.pages[0].layout_text
            elif src.sheets:
                first_text = src.sheets[0].layout_text

            cls_result = classify_document(first_text, llm=llm_client, file_type=src.file_type)
            classifications.append(SourceClassificationItem(filename=src.filename, classification=cls_result))

            if src.sheets:
                row_profiles = extract_sheet_profiles(src.sheets, file_name=src.filename, llm=llm_client)
                if row_profiles:
                    for idx, rp in enumerate(row_profiles, start=len(tabular_profiles) + 1):
                        merged_rp = merge_facts(rp.facts, profile_id=f"profile_{idx}", profile_name=rp.name)
                        tabular_profiles.append(merged_rp)
                    continue
                extracted = extract_facts(
                    src.sheets,
                    doc_type=cls_result.doc_type,
                    file_name=src.filename,
                    llm=llm_client,
                )
                raw_facts_pool.extend(extracted)
            elif src.pages:
                extracted = extract_facts(
                    src.pages,
                    doc_type=cls_result.doc_type,
                    file_name=src.filename,
                    llm=llm_client,
                )
                raw_facts_pool.extend(extracted)

        store.log_stage("classify", classifications)
        store.log_stage("extract", raw_facts_pool)

        profiles: list[Profile] = []
        if raw_facts_pool or not tabular_profiles:
            primary = merge_facts(raw_facts_pool, profile_id="profile_1")
            profiles.append(primary)
        if tabular_profiles:
            offset = len(profiles)
            for idx, tp in enumerate(tabular_profiles, start=1):
                profiles.append(tp.model_copy(update={"id": f"profile_{offset + idx}"}))

        store.log_stage("merge", profiles)
        store.save_state("profiles", profiles)
        store.save_state("classifications", classifications)
        _emit_event(event_queues, session_id, "extract", f"Extracted {sum(len(p.facts) for p in profiles)} fact(s).", 100, "done")
        return ProfileResponse(
            session_id=session_id,
            profiles=profiles,
            classifications=classifications,
        )

    @app.get("/api/sessions/{session_id}/profile", response_model=ProfileResponse)
    def get_profile(session_id: str) -> ProfileResponse:
        store = _resolve_store(cfg.data_dir, session_id)
        raw_profiles = store.load_state("profiles") or []
        raw_cls = store.load_state("classifications") or []
        profiles = [Profile.model_validate(item) for item in raw_profiles]
        classifications = [SourceClassificationItem.model_validate(item) for item in raw_cls]
        return ProfileResponse(
            session_id=session_id,
            profiles=profiles,
            classifications=classifications,
        )

    @app.patch("/api/sessions/{session_id}/profile/facts/{fact_id}", response_model=ProfileResponse)
    def patch_fact(session_id: str, fact_id: str, body: FactPatchRequest) -> ProfileResponse:
        store = _resolve_store(cfg.data_dir, session_id)
        raw_profiles = store.load_state("profiles") or []
        raw_cls = store.load_state("classifications") or []
        if not raw_profiles:
            raise HTTPException(status_code=404, detail="No extracted profile found for this session.")

        profiles = [Profile.model_validate(item) for item in raw_profiles]
        classifications = [SourceClassificationItem.model_validate(item) for item in raw_cls]

        updated = False
        new_profiles: list[Profile] = []
        for prof in profiles:
            target_fact: Fact | None = next((f for f in prof.facts if f.id == fact_id), None)
            if target_fact is None:
                for conf in prof.conflicts:
                    target_fact = next((c for c in conf.candidates if c.id == fact_id), None)
                    if target_fact is not None:
                        break

            if target_fact is None:
                new_profiles.append(prof)
                continue

            updated = True
            new_sem = body.semantic_type or target_fact.semantic_type
            norm_val = normalize_fact_value(body.value, new_sem, target_fact.data_type)
            patched_fact = target_fact.model_copy(
                update={
                    "value": norm_val,
                    "semantic_type": new_sem,
                    "confidence": 1.0,
                }
            )

            # Replace in prof.facts (or replace the active fact for that semantic_type)
            updated_facts: list[Fact] = []
            replaced = False
            for f in prof.facts:
                if f.id == fact_id or (body.resolve_conflict and f.semantic_type == new_sem and not replaced):
                    if not replaced:
                        updated_facts.append(patched_fact)
                        replaced = True
                else:
                    updated_facts.append(f)
            if not replaced:
                updated_facts.append(patched_fact)

            remaining_conflicts = (
                [c for c in prof.conflicts if c.semantic_type != new_sem]
                if body.resolve_conflict
                else prof.conflicts
            )
            new_name = (
                patched_fact.value
                if new_sem == "person.full_name"
                else prof.name
            )
            new_profiles.append(
                prof.model_copy(
                    update={
                        "name": new_name,
                        "facts": updated_facts,
                        "conflicts": remaining_conflicts,
                    }
                )
            )

        if not updated:
            raise HTTPException(status_code=404, detail=f"Fact '{fact_id}' not found.")

        store.save_state("profiles", new_profiles)
        store.log_stage("profile_patch", {"fact_id": fact_id, "value": body.value, "profiles": new_profiles})
        return ProfileResponse(
            session_id=session_id,
            profiles=new_profiles,
            classifications=classifications,
        )

    @app.post("/api/sessions/{session_id}/form", response_model=FormFieldsResponse)
    async def upload_and_analyze_form(
        session_id: str,
        file: UploadFile = File(...),
    ) -> FormFieldsResponse:
        store = _resolve_store(cfg.data_dir, session_id)
        raw_name = file.filename or "blank_form"
        safe_name = sanitize_filename(raw_name)
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_FORM_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported form format '{ext}'. Supported: {sorted(SUPPORTED_FORM_EXTENSIONS)}",
            )

        content = await file.read()
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File '{raw_name}' exceeds the 25 MB size limit.",
            )
        _emit_event(event_queues, session_id, "form", f"Analyzing form {safe_name}...", 30)
        form_path = store.save_form(safe_name, content)

        llm_client: LLM = getattr(app.state, "llm", None) or LLM(settings=cfg, log_path=store.llm_log_path)
        ocr_override = getattr(app.state, "ocr_engine", None)
        conv_dir = store.uploads_dir / "_converted"

        try:
            analysis = await asyncio.to_thread(
                analyze_form_detailed,
                form_path,
                llm_client,
                ocr_override,
                conv_dir,
                store.logs_dir,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        page_count = await asyncio.to_thread(
            _ensure_form_previews,
            form_path,
            analysis.file_type,
            analysis.fields,
            conv_dir,
            store.logs_dir,
        )
        _emit_event(
            event_queues,
            session_id,
            "form",
            f"Discovered {len(analysis.fields)} fields across {page_count} page(s).",
            100,
            "done",
        )

        meta = {
            "form_file": form_path.name,
            "file_type": analysis.file_type,
            "page_count": page_count,
            "table_targets": to_jsonable(analysis.table_targets),
            "protected_sheets": analysis.protected_sheets,
        }
        store.save_state("meta", meta)
        store.save_state("fields", analysis.fields)
        store.log_stage("form_fields", {"meta": meta, "fields": analysis.fields})

        return FormFieldsResponse(
            session_id=session_id,
            filename=form_path.name,
            file_type=analysis.file_type,
            page_count=page_count,
            fields=analysis.fields,
            table_targets=analysis.table_targets,
            protected_sheets=analysis.protected_sheets,
        )

    @app.get("/api/sessions/{session_id}/form/fields", response_model=FormFieldsResponse)
    def get_form_fields(session_id: str) -> FormFieldsResponse:
        store = _resolve_store(cfg.data_dir, session_id)
        meta = store.load_state("meta") or {}
        raw_fields = store.load_state("fields")
        if raw_fields is None:
            raise HTTPException(status_code=404, detail="No form analyzed for this session.")

        fields = [FormField.model_validate(item) for item in raw_fields]
        targets = [TableTarget.model_validate(t) for t in meta.get("table_targets", [])]
        return FormFieldsResponse(
            session_id=session_id,
            filename=str(meta.get("form_file", "")),
            file_type=str(meta.get("file_type", "")),
            page_count=int(meta.get("page_count", 1)),
            fields=fields,
            table_targets=targets,
            protected_sheets=[str(s) for s in meta.get("protected_sheets", [])],
        )

    @app.patch("/api/sessions/{session_id}/form/fields/{field_id}", response_model=FormFieldsResponse)
    def patch_form_field(
        session_id: str,
        field_id: str,
        body: FormFieldPatchRequest,
    ) -> FormFieldsResponse:
        store = _resolve_store(cfg.data_dir, session_id)
        meta = store.load_state("meta") or {}
        raw_fields = store.load_state("fields")
        if raw_fields is None:
            raise HTTPException(status_code=404, detail="No form analyzed for this session.")

        fields = [FormField.model_validate(item) for item in raw_fields]
        updates = body.model_dump(exclude_none=True)
        found = False
        new_fields: list[FormField] = []
        for fld in fields:
            if fld.id == field_id:
                found = True
                new_fields.append(fld.model_copy(update=updates))
            else:
                new_fields.append(fld)

        if not found:
            raise HTTPException(status_code=404, detail=f"Form field '{field_id}' not found.")

        store.save_state("fields", new_fields)
        store.log_stage("form_fields_patch", {"field_id": field_id, "updates": updates, "fields": new_fields})
        targets = [TableTarget.model_validate(t) for t in meta.get("table_targets", [])]
        return FormFieldsResponse(
            session_id=session_id,
            filename=str(meta.get("form_file", "")),
            file_type=str(meta.get("file_type", "")),
            page_count=int(meta.get("page_count", 1)),
            fields=new_fields,
            table_targets=targets,
            protected_sheets=[str(s) for s in meta.get("protected_sheets", [])],
        )

    @app.get("/api/sessions/{session_id}/form/preview/{page}")
    def get_form_preview(session_id: str, page: int) -> Response:
        store = _resolve_store(cfg.data_dir, session_id)
        if page < 1:
            raise HTTPException(status_code=400, detail="Page number must be >= 1.")

        preview_path = store.logs_dir / f"form_preview_page_{page}.png"
        if not preview_path.is_file():
            raise HTTPException(status_code=404, detail=f"Preview page {page} not found.")
        return Response(content=preview_path.read_bytes(), media_type="image/png")

    @app.post("/api/sessions/{session_id}/map", response_model=MappingsResponse)
    def run_mapping(session_id: str, body: MapRequest | None = None) -> MappingsResponse:
        store = _resolve_store(cfg.data_dir, session_id)
        raw_fields = store.load_state("fields")
        raw_profiles = store.load_state("profiles")
        if raw_fields is None:
            raise HTTPException(status_code=404, detail="No analyzed form fields found for this session.")
        if not raw_profiles:
            raise HTTPException(status_code=404, detail="No extracted profiles found for this session.")

        fields = [FormField.model_validate(item) for item in raw_fields]
        profiles = [Profile.model_validate(item) for item in raw_profiles]
        selected_profile = profiles[0]
        if body and body.profile_id:
            selected_profile = next(
                (p for p in profiles if p.id == body.profile_id),
                profiles[0],
            )

        meta = store.load_state("meta") or {}
        table_targets = [TableTarget.model_validate(t) for t in meta.get("table_targets", [])]
        llm_client: LLM = getattr(app.state, "llm", None) or LLM(settings=cfg, log_path=store.llm_log_path)
        memory_path = cfg.data_dir / "memory.json"

        mappings = map_fields(
            fields=fields,
            profile=selected_profile,
            llm=llm_client,
            memory_path=memory_path,
        )

        table_results: list[TableMappingResult] = []
        if table_targets:
            for tt in table_targets:
                rows_maps = map_table_target(
                    table_target=tt,
                    profiles=profiles,
                    llm=llm_client,
                    memory_path=memory_path,
                )
                table_results.append(
                    TableMappingResult(
                        sheet=tt.sheet,
                        header_row=tt.header_row,
                        first_empty_row=tt.first_empty_row,
                        rows=rows_maps,
                    )
                )

        store.save_state("mappings", mappings)
        store.save_state("table_mappings", table_results)
        store.save_state("active_profile_id", selected_profile.id)
        _emit_event(event_queues, session_id, "map", f"Mapped {len(mappings)} field(s).", 100, "done")
        store.log_stage(
            "mappings",
            {
                "profile_id": selected_profile.id,
                "mappings": mappings,
                "table_mappings": table_results,
            },
        )
        return MappingsResponse(
            session_id=session_id,
            profile_id=selected_profile.id,
            mappings=mappings,
            table_mappings=table_results,
        )

    @app.patch("/api/sessions/{session_id}/mappings/{field_id}", response_model=MappingsResponse)
    def patch_mapping(
        session_id: str,
        field_id: str,
        body: MappingPatchRequest,
    ) -> MappingsResponse:
        store = _resolve_store(cfg.data_dir, session_id)
        raw_fields = store.load_state("fields") or []
        raw_mappings = store.load_state("mappings")
        raw_profiles = store.load_state("profiles") or []
        if raw_mappings is None:
            raise HTTPException(status_code=404, detail="No mappings found for this session.")

        fields = [FormField.model_validate(item) for item in raw_fields]
        mappings = [Mapping.model_validate(item) for item in raw_mappings]
        profiles = [Profile.model_validate(item) for item in raw_profiles]
        active_pid = store.load_state("active_profile_id") or (profiles[0].id if profiles else "profile_1")
        active_profile = next((p for p in profiles if p.id == active_pid), profiles[0] if profiles else None)

        fld = next((f for f in fields if f.id == field_id), None)
        if fld is None:
            raise HTTPException(status_code=404, detail=f"Form field '{field_id}' not found.")

        memory_path = cfg.data_dir / "memory.json"
        new_mappings: list[Mapping] = []
        found = False

        for m in mappings:
            if m.field_id != field_id:
                new_mappings.append(m)
                continue
            found = True

            chosen_fact: Fact | None = None
            if body.source_fact_id and active_profile is not None:
                chosen_fact = next((f for f in active_profile.facts if f.id == body.source_fact_id), None)
                if chosen_fact is None:
                    for conf in active_profile.conflicts:
                        chosen_fact = next((c for c in conf.candidates if c.id == body.source_fact_id), None)
                        if chosen_fact is not None:
                            break
                if chosen_fact is None:
                    raise HTTPException(status_code=404, detail=f"Fact '{body.source_fact_id}' not found.")

            raw_val = body.value if body.value is not None else (chosen_fact.value if chosen_fact else None)
            src_ids = [chosen_fact.id] if chosen_fact is not None else ([] if body.value is not None else m.source_fact_ids)

            learned_sem = body.semantic_type or (chosen_fact.semantic_type if chosen_fact else None)
            if learned_sem:
                record_feedback(fld.label, learned_sem, memory_path)

            if raw_val is None or not str(raw_val).strip():
                new_mappings.append(
                    Mapping(
                        field_id=field_id,
                        value=None,
                        source_fact_ids=[],
                        confidence=1.0,
                        status="empty",
                        reason="Manually cleared",
                    )
                )
            else:
                formatted = transform_for_field(str(raw_val), fld, fact=chosen_fact)
                is_valid, val_err = validate_field_value(formatted, fld)
                new_mappings.append(
                    Mapping(
                        field_id=field_id,
                        value=formatted,
                        source_fact_ids=src_ids,
                        confidence=1.0,
                        status="auto" if is_valid else "review",
                        reason=val_err or ("Manually set" if chosen_fact is None else f"Selected fact {chosen_fact.id}"),
                    )
                )

        if not found:
            raise HTTPException(status_code=404, detail=f"Mapping for field '{field_id}' not found.")

        raw_table_maps = store.load_state("table_mappings") or []
        table_results = [TableMappingResult.model_validate(item) for item in raw_table_maps]
        store.save_state("mappings", new_mappings)
        store.log_stage("mappings_patch", {"field_id": field_id, "patch": body, "mappings": new_mappings})

        return MappingsResponse(
            session_id=session_id,
            profile_id=str(active_pid),
            mappings=new_mappings,
            table_mappings=table_results,
        )

    @app.post("/api/sessions/{session_id}/fill", response_model=FillResponse)
    def fill_form(session_id: str) -> FillResponse:
        store = _resolve_store(cfg.data_dir, session_id)
        form_path = store.get_form_file()
        if form_path is None or not form_path.is_file():
            raise HTTPException(status_code=404, detail="No target form uploaded for this session.")

        raw_fields = store.load_state("fields")
        raw_mappings = store.load_state("mappings")
        if raw_fields is None or raw_mappings is None:
            raise HTTPException(status_code=400, detail="Run form analysis and mapping before filling.")

        fields = [FormField.model_validate(item) for item in raw_fields]
        mappings = [Mapping.model_validate(item) for item in raw_mappings]
        table_mappings = store.load_state("table_mappings") or None
        _emit_event(event_queues, session_id, "fill", "Writing mapped values into form...", 40)

        ext = form_path.suffix.lower()
        out_ext = ".docx" if ext == ".doc" else (".xlsx" if ext == ".xls" else ext)
        out_name = f"{form_path.stem}_filled{out_ext}"
        out_path = store.output_dir / out_name

        try:
            write_filled_form(
                form_path=form_path,
                fields=fields,
                mappings=mappings,
                out_path=out_path,
                table_mappings=table_mappings,
                work_dir=store.uploads_dir / "_converted",
            )
        except (ProtectedSheetError, UnexpectedWriteError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to write filled form: {exc}") from exc

        store.save_state("mappings", mappings)

        preview_pages = _ensure_filled_previews(
            filled_path=out_path,
            fields=fields,
            mappings=mappings,
            conv_dir=store.uploads_dir / "_converted",
            logs_dir=store.logs_dir,
        )
        store.save_state("output", {"filename": out_name, "preview_pages": preview_pages})
        store.log_stage("fill", {"output_file": out_name, "preview_pages": preview_pages})
        _emit_event(event_queues, session_id, "fill", "Filled form ready for download.", 100, "done")

        return FillResponse(
            session_id=session_id,
            filename=out_name,
            download_url=f"/api/sessions/{session_id}/download",
            preview_pages=preview_pages,
        )

    @app.get("/api/sessions/{session_id}/preview/{page}")
    def get_filled_preview(session_id: str, page: int) -> Response:
        store = _resolve_store(cfg.data_dir, session_id)
        if page < 1:
            raise HTTPException(status_code=400, detail="Page number must be >= 1.")
        preview_path = store.logs_dir / f"filled_preview_page_{page}.png"
        if not preview_path.is_file():
            raise HTTPException(status_code=404, detail=f"Filled preview page {page} not found.")
        return Response(content=preview_path.read_bytes(), media_type="image/png")

    @app.get("/api/sessions/{session_id}/download")
    def download_filled_form(session_id: str) -> FileResponse:
        store = _resolve_store(cfg.data_dir, session_id)
        out_meta = store.load_state("output") or {}
        fname = out_meta.get("filename")
        if not fname:
            raise HTTPException(status_code=404, detail="No filled output file generated yet.")
        target = store.output_dir / str(fname)
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Filled output file not found on disk.")
        return FileResponse(
            path=str(target),
            filename=target.name,
            media_type="application/octet-stream",
        )

    @app.get("/api/sessions/{session_id}/source-crop")
    def get_source_crop(
        session_id: str,
        file: str = Query(...),
        page: int = Query(1, ge=1),
        x0: float | None = Query(None),
        y0: float | None = Query(None),
        x1: float | None = Query(None),
        y1: float | None = Query(None),
    ) -> Response:
        """Render a highlighted source page or cropped bbox image for Review Data inspection."""
        import fitz
        import io as _io

        store = _resolve_store(cfg.data_dir, session_id)
        safe = sanitize_filename(file)
        render_candidate = store.renders_dir / f"{Path(safe).stem}_page_{page}.png"
        src_candidate = store.sources_dir / safe

        img: Image.Image | None = None
        scale_x = 1.0
        scale_y = 1.0

        if render_candidate.is_file():
            img = Image.open(render_candidate).convert("RGB")
            if src_candidate.is_file() and src_candidate.suffix.lower() == ".pdf":
                with fitz.open(src_candidate) as doc:
                    if 1 <= page <= len(doc):
                        pg = doc[page - 1]
                        scale_x = img.width / max(1.0, pg.rect.width)
                        scale_y = img.height / max(1.0, pg.rect.height)
        elif src_candidate.is_file() and src_candidate.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
            img = Image.open(src_candidate).convert("RGB")
        elif src_candidate.is_file() and src_candidate.suffix.lower() == ".pdf":
            with fitz.open(src_candidate) as doc:
                if 1 <= page <= len(doc):
                    pg = doc[page - 1]
                    pix = pg.get_pixmap(matrix=fitz.Matrix(2.0, 2.0), alpha=False)
                    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    scale_x = img.width / max(1.0, pg.rect.width)
                    scale_y = img.height / max(1.0, pg.rect.height)

        if img is None:
            raise HTTPException(status_code=404, detail="Source visual preview not available.")

        if None not in (x0, y0, x1, y1):
            rx0 = max(0, int(round(float(x0) * scale_x)))
            ry0 = max(0, int(round(float(y0) * scale_y)))
            rx1 = min(img.width, int(round(float(x1) * scale_x)))
            ry1 = min(img.height, int(round(float(y1) * scale_y)))
            bx0, bx1 = min(rx0, rx1), max(rx0, rx1)
            by0, by1 = min(ry0, ry1), max(ry0, ry1)
            if bx1 == bx0:
                bx1 = min(img.width, bx0 + 2)
            if by1 == by0:
                by1 = min(img.height, by0 + 2)
            draw = ImageDraw.Draw(img)
            draw.rectangle([bx0, by0, bx1, by1], outline=(37, 99, 235), width=4)
            pad = 60
            crop_box = (
                max(0, bx0 - pad),
                max(0, by0 - pad),
                min(img.width, bx1 + pad),
                min(img.height, by1 + pad),
            )
            if crop_box[2] > crop_box[0] and crop_box[3] > crop_box[1]:
                img = img.crop(crop_box)

        buf = _io.BytesIO()
        img.save(buf, format="PNG")
        return Response(content=buf.getvalue(), media_type="image/png")

    @app.get("/api/sessions/{session_id}/events")
    async def stream_session_events(session_id: str, request: Request) -> StreamingResponse:
        _resolve_store(cfg.data_dir, session_id)
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=100)
        event_queues.setdefault(session_id, []).append(queue)

        async def _gen():
            try:
                yield f"data: {json.dumps({'stage': 'connected', 'message': 'Listening for progress', 'progress': 0, 'status': 'ready'})}\n\n"
                ticks = 0
                while not getattr(app.state, "shutting_down", False):
                    if await request.is_disconnected():
                        break
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=1.0)
                        yield f"data: {json.dumps(item)}\n\n"
                        ticks = 0
                    except asyncio.TimeoutError:
                        ticks += 1
                        if ticks >= 15:
                            yield ": keep-alive\n\n"
                            ticks = 0
            finally:
                lst = event_queues.get(session_id, [])
                if queue in lst:
                    lst.remove(queue)

        return StreamingResponse(_gen(), media_type="text/event-stream")

    return app


def _ensure_form_previews(
    form_path: Path,
    file_type: str,
    fields: list[FormField],
    conv_dir: Path,
    logs_dir: Path,
) -> int:
    """Ensure annotated PNG previews exist in logs/ for PDF, image, DOCX, and XLSX forms."""
    import fitz
    import numpy as np

    logs_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(logs_dir.glob("form_preview_page_*.png"))
    if existing and file_type in {"pdf", "image"}:
        return len(existing)

    pdf_to_render: Path | None = form_path if file_type == "pdf" else None
    if file_type in {"docx", "doc", "xlsx", "xlsm", "xls"}:
        try:
            pdf_to_render = convert_with_soffice(form_path, "pdf", conv_dir)
        except (LibreOfficeNotFoundError, RuntimeError, FileNotFoundError):
            pdf_to_render = None

    if pdf_to_render is not None and pdf_to_render.is_file():
        with fitz.open(pdf_to_render) as doc:
            zoom = 150.0 / 72.0
            for idx, pg in enumerate(doc, start=1):
                pix = pg.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
                rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                sx = pg.rect.width / float(pix.width)
                sy = pg.rect.height / float(pix.height)
                boxes = [
                    (
                        f"{f.id}:{f.kind}",
                        [
                            f.location["bbox"][0] / sx,
                            f.location["bbox"][1] / sy,
                            f.location["bbox"][2] / sx,
                            f.location["bbox"][3] / sy,
                        ],
                    )
                    for f in fields
                    if f.location.get("page") == idx and isinstance(f.location.get("bbox"), list)
                ]
                png_bytes = draw_annotated_boxes(rgb, boxes, color_rgb=(37, 99, 235))
                (logs_dir / f"form_preview_page_{idx}.png").write_bytes(png_bytes)
            return max(1, len(doc))

    # Fallback schematic preview PNG (e.g. DOCX/XLSX when LibreOffice is not installed)
    height = max(320, 90 + len(fields) * 28)
    img = Image.new("RGB", (900, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((24, 20), f"Form Preview: {form_path.name} ({file_type.upper()})", fill=(15, 23, 42))
    y = 60
    for fld in fields:
        color = (148, 163, 184) if fld.skip else (37, 99, 235)
        draw.rectangle([24, y, 876, y + 22], outline=color, width=1)
        loc_desc = fld.location.get("cell") or fld.location.get("locator") or str(fld.location)
        draw.text(
            (32, y + 4),
            f"[{fld.id}] {fld.label} ({fld.kind} | {fld.semantic_type}) -> {loc_desc}",
            fill=(30, 41, 59),
        )
        y += 28
    out_path = logs_dir / "form_preview_page_1.png"
    img.save(out_path, format="PNG")
    return 1


def _ensure_filled_previews(
    filled_path: Path,
    fields: list[FormField],
    mappings: list[Mapping],
    conv_dir: Path,
    logs_dir: Path,
) -> int:
    """Render filled output pages to logs/filled_preview_page_{n}.png."""
    import fitz

    logs_dir.mkdir(parents=True, exist_ok=True)
    ext = filled_path.suffix.lower()

    if ext in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
        img = Image.open(filled_path).convert("RGB")
        img.save(logs_dir / "filled_preview_page_1.png", format="PNG")
        return 1

    pdf_path: Path | None = filled_path if ext == ".pdf" else None
    if ext in {".docx", ".xlsx", ".xlsm"}:
        try:
            pdf_path = convert_with_soffice(filled_path, "pdf", conv_dir / "_filled_preview")
        except (LibreOfficeNotFoundError, RuntimeError, FileNotFoundError):
            pdf_path = None

    if pdf_path is not None and pdf_path.is_file():
        with fitz.open(pdf_path) as doc:
            for idx, pg in enumerate(doc, start=1):
                pix = pg.get_pixmap(matrix=fitz.Matrix(150.0 / 72.0, 150.0 / 72.0), alpha=False)
                pix.save(str(logs_dir / f"filled_preview_page_{idx}.png"))
            return max(1, len(doc))

    # Clean schematic preview fallback when LibreOffice is unavailable for DOCX/XLSX
    map_by_id = {m.field_id: m for m in mappings}
    height = max(320, 90 + len(fields) * 28)
    img = Image.new("RGB", (900, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((24, 20), f"Filled Output Preview: {filled_path.name}", fill=(15, 23, 42))
    y = 60
    for fld in fields:
        m = map_by_id.get(fld.id)
        val_txt = m.value if (m and m.value is not None) else "[empty]"
        if fld.skip:
            val_txt = "[skipped]"
        color = (22, 163, 74) if (m and m.status == "auto") else ((217, 119, 6) if (m and m.status == "review") else (148, 163, 184))
        draw.rectangle([24, y, 876, y + 22], outline=color, width=1)
        draw.text((32, y + 4), f"{fld.label}: {val_txt}", fill=(30, 41, 59))
        y += 28
    img.save(logs_dir / "filled_preview_page_1.png", format="PNG")
    return 1


def _resolve_store(data_dir: Path, session_id: str) -> SessionStore:
    try:
        return get_session(data_dir, session_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _process_and_cache_source(
    store: SessionStore,
    saved_path: Path,
    ocr_engine: Any = None,
) -> SourceItemSummary:
    ext = saved_path.suffix.lower().lstrip(".")
    try:
        file_type, parsed = read_source_document(
            saved_path,
            render_dir=store.renders_dir,
            work_dir=store.uploads_dir / "_converted",
            ocr_engine=ocr_engine,
        )
        if parsed and isinstance(parsed[0], SheetContent):
            sheets = [item for item in parsed if isinstance(item, SheetContent)]
            layout_text = "\n\n".join(
                f"## Sheet: {s.sheet_name}" + (" (hidden)" if s.hidden else "") + f"\n{s.layout_text}"
                for s in sheets
                if s.layout_text
            )
            summary = SourceItemSummary(
                filename=saved_path.name,
                file_type=file_type,
                page_count=len(sheets),
                status="ready",
                layout_text=layout_text,
                sheets=sheets,
            )
        else:
            pages = [item for item in parsed if isinstance(item, PageContent)]
            layout_text = "\n\n".join(
                f"--- Page {p.page_no} ---\n{p.layout_text}" if len(pages) > 1 else p.layout_text
                for p in pages
                if p.layout_text
            )
            summary = SourceItemSummary(
                filename=saved_path.name,
                file_type=file_type,
                page_count=len(pages),
                status="ready",
                layout_text=layout_text,
                pages=pages,
            )
        store.log_stage(f"source_{saved_path.stem}", summary)
        return summary
    except Exception as exc:
        failed = SourceItemSummary(
            filename=saved_path.name,
            file_type=ext,
            page_count=0,
            status="error",
            layout_text="",
            error=str(exc),
        )
        store.log_stage(f"source_{saved_path.stem}", failed)
        return failed


app = create_app()
