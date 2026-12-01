from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel, Field

from app.config import Settings
from app.llm import LLM, LLMUnavailableError


class _PersonOut(BaseModel):
    full_name: str
    age: int = Field(ge=0)


def _ok_body(content: str, prompt_tokens: int = 10, completion_tokens: int = 5) -> dict:
    return {
        "choices": [{"message": {"content": content}}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def test_llm_chat_json_retries_and_logging(tmp_path: Path) -> None:
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] < 3:
            return httpx.Response(503, json={"error": "temporary"})
        return httpx.Response(200, json=_ok_body('{"full_name": "Rahul Sen", "age": 30}', 100, 20))

    log_file = tmp_path / "logs" / "llm_calls.jsonl"
    settings = Settings(_env_file=None, openai_api_key="sk-test-key", llm_model="gpt-4o-mini")
    llm = LLM(
        settings=settings,
        log_path=log_file,
        max_retries=3,
        backoff_base_s=0.0,
        transport=httpx.MockTransport(handler),
    )

    result = llm.chat_json("sys", "usr", _PersonOut)
    assert result.full_name == "Rahul Sen"
    assert result.age == 30
    assert attempts["count"] == 3

    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    last_entry = json.loads(lines[-1])
    assert last_entry["success"] is True
    assert last_entry["total_tokens"] == 120
    assert last_entry["estimated_cost_usd"] > 0


def test_llm_validation_repair_retry(tmp_path: Path) -> None:
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        calls.append(payload)
        if len(calls) == 1:
            # Negative age fails pydantic ge=0 validation
            return httpx.Response(200, json=_ok_body('{"full_name": "Rahul Sen", "age": -5}'))
        return httpx.Response(200, json=_ok_body('{"full_name": "Rahul Sen", "age": 29}'))

    settings = Settings(_env_file=None, openai_api_key="sk-test-key", llm_model="gpt-4o-mini")
    llm = LLM(
        settings=settings,
        log_path=tmp_path / "llm_calls.jsonl",
        backoff_base_s=0.0,
        transport=httpx.MockTransport(handler),
    )
    out = llm.chat_json("sys", "usr", _PersonOut)
    assert out.age == 29
    assert len(calls) == 2
    assert "failed schema validation" in calls[1]["messages"][-1]["content"]


def test_llm_vision_json_sends_image_and_validates(tmp_path: Path) -> None:
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json=_ok_body('{"full_name": "Anita Das", "age": 25}'))

    settings = Settings(_env_file=None, openai_api_key="sk-test-key", vision_model="gpt-4o")
    llm = LLM(
        settings=settings,
        backoff_base_s=0.0,
        transport=httpx.MockTransport(handler),
    )
    out = llm.vision_json("sys", "read card", [b"\x89PNG\r\n\x1a\n"], _PersonOut)
    assert out.full_name == "Anita Das"
    user_parts = captured[0]["messages"][1]["content"]
    assert user_parts[1]["type"] == "image_url"
    assert user_parts[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_llm_unconfigured_raises() -> None:
    llm = LLM(settings=Settings(_env_file=None, openai_api_key=""))
    with pytest.raises(LLMUnavailableError):
        llm.chat_json("sys", "usr", _PersonOut)


def test_llm_groq_json_schema_fallback_and_env() -> None:
    seen_urls: list[str] = []
    formats_tried: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        payload = json.loads(request.content.decode("utf-8"))
        rf = payload.get("response_format")
        formats_tried.append(rf.get("type") if rf else None)
        if rf and rf.get("type") == "json_schema":
            return httpx.Response(400, json={"error": {"message": "json_schema not supported"}})
        assert "json" in payload["messages"][0]["content"].lower()
        return httpx.Response(200, json=_ok_body('{"full_name": "Priya Roy", "age": 27}'))

    settings = Settings(_env_file=None, groq_api_key="gsk-test", groq_model="llama-3.3-70b-versatile")
    llm = LLM(settings=settings, backoff_base_s=0.0, transport=httpx.MockTransport(handler))
    out = llm.chat_json("Extract person", "Priya Roy, 27", _PersonOut)
    assert out.full_name == "Priya Roy"
    assert seen_urls[0] == "https://api.groq.com/openai/v1/chat/completions"
    assert formats_tried == ["json_schema", "json_object"]
