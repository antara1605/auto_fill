from __future__ import annotations

import json
import re
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_AADHAAR_MASK_RE = re.compile(r"\b(\d{4})[\s-]?(\d{4})[\s-]?(\d{4})\b")
_PAN_MASK_RE = re.compile(r"\b([A-Z]{5})([0-9]{4})([A-Z])\b")


def mask_pii(text: str) -> str:
    """Mask Aadhaar and PAN numbers before writing console log lines."""
    masked = _AADHAAR_MASK_RE.sub(r"XXXX XXXX \3", text)
    masked = _PAN_MASK_RE.sub(r"XXXXX\2\3", masked)
    return masked


def cleanup_old_sessions(data_dir: Path, max_age_hours: float = 24.0) -> int:
    """Delete session directories older than max_age_hours; return deleted count."""
    if not data_dir.is_dir():
        return 0
    cutoff = time.time() - (max_age_hours * 3600.0)
    removed = 0
    for entry in data_dir.iterdir():
        if not entry.is_dir():
            continue
        try:
            mtime = entry.stat().st_mtime
            if mtime < cutoff:
                shutil.rmtree(entry, ignore_errors=True)
                removed += 1
        except OSError:
            continue
    return removed


def sanitize_filename(filename: str) -> str:
    """Return a safe single-segment filename without path traversal."""
    base = Path(filename).name.strip()
    if not base or base in {".", ".."}:
        return "unnamed_file"
    cleaned = _SAFE_FILENAME_RE.sub("_", base)
    return cleaned.lstrip(".") or "unnamed_file"


def to_jsonable(obj: Any) -> Any:
    """Recursively convert Pydantic models, Paths, and sets into JSON-serializable values."""
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(item) for item in obj]
    if isinstance(obj, datetime):
        return obj.isoformat()
    return obj


class SessionStore:
    """Per-session storage under data/<session_id>/{uploads,logs,output}."""

    def __init__(self, data_dir: Path, session_id: str) -> None:
        self.data_dir = data_dir.resolve()
        self.session_id = _validate_session_id(session_id)
        self.root = self.data_dir / self.session_id
        self.uploads_dir = self.root / "uploads"
        self.sources_dir = self.uploads_dir / "sources"
        self.form_dir = self.uploads_dir / "form"
        self.renders_dir = self.uploads_dir / "renders"
        self.logs_dir = self.root / "logs"
        self.output_dir = self.root / "output"

    def ensure_dirs(self) -> None:
        """Create session directories data/<id>/{uploads,logs,output} and subfolders."""
        for directory in (
            self.root,
            self.uploads_dir,
            self.sources_dir,
            self.form_dir,
            self.renders_dir,
            self.logs_dir,
            self.output_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    @property
    def llm_log_path(self) -> Path:
        """Path to per-call LLM token/cost JSONL log."""
        return self.logs_dir / "llm_calls.jsonl"

    def save_source(self, filename: str, content: bytes) -> Path:
        """Persist an uploaded source document under uploads/sources/."""
        self.ensure_dirs()
        target = self.sources_dir / sanitize_filename(filename)
        target.write_bytes(content)
        return target

    def save_form(self, filename: str, content: bytes) -> Path:
        """Persist an uploaded blank form under uploads/form/."""
        self.ensure_dirs()
        target = self.form_dir / sanitize_filename(filename)
        target.write_bytes(content)
        return target

    def list_sources(self) -> list[Path]:
        """Return sorted list of uploaded source files."""
        if not self.sources_dir.exists():
            return []
        return sorted(p for p in self.sources_dir.iterdir() if p.is_file())

    def get_form_file(self) -> Path | None:
        """Return the uploaded form file in uploads/form/."""
        meta = self.load_state("meta")
        if isinstance(meta, dict) and meta.get("form_file"):
            candidate = self.form_dir / str(meta["form_file"])
            if candidate.is_file():
                return candidate
        if not self.form_dir.exists():
            return None
        files = sorted(p for p in self.form_dir.iterdir() if p.is_file())
        return files[0] if files else None

    def log_stage(self, stage: str, payload: Any) -> Path:
        """Write stage output JSON to data/<session_id>/logs/<stage>.json."""
        self.ensure_dirs()
        safe_stage = sanitize_filename(stage).removesuffix(".json")
        target = self.logs_dir / f"{safe_stage}.json"
        record = {
            "stage": safe_stage,
            "session_id": self.session_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "data": to_jsonable(payload),
        }
        target.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        return target

    def load_stage(self, stage: str) -> dict[str, Any] | None:
        """Read a logged stage JSON file if present."""
        safe_stage = sanitize_filename(stage).removesuffix(".json")
        target = self.logs_dir / f"{safe_stage}.json"
        if not target.is_file():
            return None
        return json.loads(target.read_text(encoding="utf-8"))

    def save_state(self, name: str, payload: Any) -> Path:
        """Save session state JSON under logs/<name>.state.json."""
        self.ensure_dirs()
        safe_name = sanitize_filename(name).removesuffix(".json")
        target = self.logs_dir / f"{safe_name}.state.json"
        target.write_text(json.dumps(to_jsonable(payload), indent=2, ensure_ascii=False), encoding="utf-8")
        return target

    def load_state(self, name: str) -> Any | None:
        """Load session state JSON if present."""
        safe_name = sanitize_filename(name).removesuffix(".json")
        target = self.logs_dir / f"{safe_name}.state.json"
        if not target.is_file():
            return None
        return json.loads(target.read_text(encoding="utf-8"))

    def list_logs(self) -> list[str]:
        """List available stage log names."""
        if not self.logs_dir.exists():
            return []
        return sorted(p.stem for p in self.logs_dir.glob("*.json") if not p.name.endswith(".state.json"))


def create_session(data_dir: Path, session_id: str | None = None) -> SessionStore:
    """Create and initialize a new session store."""
    sid = session_id or uuid.uuid4().hex[:12]
    store = SessionStore(data_dir=data_dir, session_id=sid)
    store.ensure_dirs()
    return store


def get_session(data_dir: Path, session_id: str) -> SessionStore:
    """Return an existing SessionStore or raise FileNotFoundError."""
    store = SessionStore(data_dir=data_dir, session_id=session_id)
    if not store.root.is_dir():
        raise FileNotFoundError(f"Session not found: {session_id}")
    return store


def _validate_session_id(session_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "", session_id)
    if not cleaned or cleaned != session_id:
        raise ValueError(f"Invalid session_id: {session_id!r}")
    return cleaned
