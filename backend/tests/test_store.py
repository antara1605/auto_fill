from __future__ import annotations

import json
from pathlib import Path

from app.store import create_session, get_session, sanitize_filename


def test_session_store_layout_and_logging(tmp_path: Path) -> None:
    store = create_session(tmp_path, session_id="sess_01")
    assert store.uploads_dir.is_dir()
    assert store.logs_dir.is_dir()
    assert store.output_dir.is_dir()

    saved = store.save_source("../../evil/doc.pdf", b"%PDF-1.4")
    assert saved.parent == store.sources_dir
    assert saved.name == "doc.pdf"
    assert sanitize_filename("../a/b c.xlsx") == "b_c.xlsx"

    log_path = store.log_stage("extract", {"facts": [{"id": "f1"}]})
    assert log_path == store.logs_dir / "extract.json"
    loaded = json.loads(log_path.read_text(encoding="utf-8"))
    assert loaded["stage"] == "extract"
    assert loaded["data"]["facts"][0]["id"] == "f1"

    reloaded = get_session(tmp_path, "sess_01")
    assert reloaded.session_id == "sess_01"
