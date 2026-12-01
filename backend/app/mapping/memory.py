from __future__ import annotations

import json
from pathlib import Path

from app.vocab import clean_label_text, normalize_semantic_type


def normalize_memory_label(label: str) -> str:
    """Normalize a form field label for feedback memory lookup."""
    return clean_label_text(label)


def load_memory(memory_path: Path) -> dict[str, str]:
    """Load persisted {normalized_label -> semantic_type} dictionary."""
    if not memory_path.is_file():
        return {}
    try:
        raw = json.loads(memory_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k): str(v) for k, v in raw.items()}
    except (json.JSONDecodeError, OSError):
        return {}
    return {}


def lookup_memory(label: str, memory_path: Path | None) -> str | None:
    """Look up a previously learned semantic_type for a normalized label."""
    if memory_path is None:
        return None
    key = normalize_memory_label(label)
    if not key:
        return None
    return load_memory(memory_path).get(key)


def record_feedback(label: str, semantic_type: str, memory_path: Path | None) -> None:
    """Persist user feedback {normalized_label -> semantic_type} in memory.json."""
    if memory_path is None:
        return
    key = normalize_memory_label(label)
    if not key:
        return
    norm_sem = normalize_semantic_type(semantic_type, label)
    data = load_memory(memory_path)
    data[key] = norm_sem
    memory_path.parent.mkdir(parents=True, exist_ok=True)
    memory_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
