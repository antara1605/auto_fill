from __future__ import annotations

import base64
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)

# Approximate USD per 1M tokens for cost tracking; unknown models default to 0.0
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
}


class LLMUnavailableError(RuntimeError):
    """Raised when the LLM endpoint is unconfigured, unreachable, or exhausted retries."""


def extract_json_payload(text: str) -> Any:
    """Parse JSON from raw model text, stripping optional markdown fences."""
    cleaned = text.strip()
    fence_match = _JSON_FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return json.loads(cleaned)


def _enforce_strict_schema(node: Any) -> Any:
    """Recursively normalize a JSON schema for OpenAI strict structured outputs."""
    if isinstance(node, dict):
        out = {k: _enforce_strict_schema(v) for k, v in node.items()}
        if out.get("type") == "object" or "properties" in out:
            out.setdefault("additionalProperties", False)
            props = out.get("properties")
            if isinstance(props, dict):
                out["required"] = list(props.keys())
        return out
    if isinstance(node, list):
        return [_enforce_strict_schema(item) for item in node]
    return node


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost for a completion based on known model rates."""
    model_lower = model.lower()
    for prefix, (in_rate, out_rate) in _MODEL_PRICING_PER_1M.items():
        if prefix in model_lower:
            cost = (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0
            return round(cost, 8)
    return 0.0


class LLM:
    """OpenAI-compatible LLM client with structured outputs, retries, repair, and JSONL logging."""

    def __init__(
        self,
        settings: Settings | None = None,
        log_path: Path | None = None,
        max_retries: int = 3,
        backoff_base_s: float = 0.5,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.log_path = log_path
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self._transport = transport

    def is_configured(self) -> bool:
        """Return True if a usable API key is configured."""
        key = self.settings.effective_api_key
        return bool(key) and key not in {"your_api_key_here", "your_groq_api_key_here"}

    def chat_json(
        self,
        system: str,
        user: str,
        schema: type[T],
        model: str | None = None,
    ) -> T:
        """Call chat completions with OpenAI structured outputs and validate against schema."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        return self._run_structured(
            messages=messages,
            schema=schema,
            model=model or self.settings.effective_llm_model,
            call_kind="chat_json",
        )

    def vision_json(
        self,
        system: str,
        user: str,
        images: list[bytes],
        schema: type[T],
        mime_type: str = "image/png",
        model: str | None = None,
    ) -> T:
        """Call vision-capable model with base64 images and validate against schema."""
        content: list[dict[str, Any]] = [{"type": "text", "text": user}]
        for img_bytes in images:
            encoded = base64.b64encode(img_bytes).decode("ascii")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
                }
            )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ]
        return self._run_structured(
            messages=messages,
            schema=schema,
            model=model or self.settings.vision_model,
            call_kind="vision_json",
        )

    def _run_structured(
        self,
        messages: list[dict[str, Any]],
        schema: type[T],
        model: str,
        call_kind: str,
    ) -> T:
        if not self.is_configured():
            raise LLMUnavailableError("OPENAI_API_KEY is not configured")

        raw_schema = _enforce_strict_schema(schema.model_json_schema())
        schema_hint = (
            "\n\nRespond ONLY with a valid JSON object matching this JSON schema:\n"
            f"{json.dumps(raw_schema, ensure_ascii=False)}"
        )
        enriched_messages = list(messages)
        if enriched_messages and enriched_messages[0].get("role") == "system":
            enriched_messages[0] = {
                "role": "system",
                "content": f"{enriched_messages[0]['content']}{schema_hint}",
            }

        response_format: dict[str, Any] = {
            "type": "json_schema",
            "json_schema": {
                "name": schema.__name__,
                "strict": True,
                "schema": raw_schema,
            },
        }

        raw_text = self._post_with_retries(
            messages=enriched_messages,
            model=model,
            response_format=response_format,
            call_kind=call_kind,
        )

        try:
            parsed = extract_json_payload(raw_text)
            return schema.model_validate(parsed)
        except (json.JSONDecodeError, ValidationError) as first_err:
            # One repair retry sending the validation error back
            repair_messages = list(messages) + [
                {"role": "assistant", "content": raw_text},
                {
                    "role": "user",
                    "content": (
                        "Your previous JSON output failed schema validation:\n"
                        f"{first_err}\n"
                        "Return ONLY valid JSON matching the required schema."
                    ),
                },
            ]
            repaired_text = self._post_with_retries(
                messages=repair_messages,
                model=model,
                response_format=response_format,
                call_kind=f"{call_kind}_repair",
            )
            try:
                repaired_parsed = extract_json_payload(repaired_text)
                return schema.model_validate(repaired_parsed)
            except (json.JSONDecodeError, ValidationError) as second_err:
                raise LLMUnavailableError(
                    f"Schema validation failed after repair retry: {second_err}"
                ) from second_err

    def _post_with_retries(
        self,
        messages: list[dict[str, Any]],
        model: str,
        response_format: dict[str, Any],
        call_kind: str,
    ) -> str:
        base_url = self.settings.effective_base_url
        url = f"{base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.settings.effective_api_key}",
            "Content-Type": "application/json",
        }

        last_exc: Exception | None = None
        current_format: dict[str, Any] | None = response_format

        for attempt in range(1, self.max_retries + 1):
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": 0,
            }
            if current_format is not None:
                payload["response_format"] = current_format

            t0 = time.perf_counter()
            try:
                with httpx.Client(
                    timeout=self.settings.llm_timeout_s,
                    transport=self._transport,
                ) as client:
                    response = client.post(url, headers=headers, json=payload)

                    # Fallback if provider rejects json_schema strict format
                    if response.status_code == 400 and current_format is not None:
                        if current_format.get("type") == "json_schema":
                            current_format = {"type": "json_object"}
                            payload["response_format"] = current_format
                            response = client.post(url, headers=headers, json=payload)
                        if response.status_code == 400:
                            current_format = None
                            payload.pop("response_format", None)
                            response = client.post(url, headers=headers, json=payload)

                    response.raise_for_status()
                    body = response.json()

                duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                raw_content = str(body["choices"][0]["message"]["content"])
                usage = body.get("usage") or {}
                prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
                completion_tokens = int(usage.get("completion_tokens", 0) or 0)
                total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens) or 0)
                self._append_call_log(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "call_kind": call_kind,
                        "model": model,
                        "attempt": attempt,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": total_tokens,
                        "estimated_cost_usd": estimate_cost_usd(model, prompt_tokens, completion_tokens),
                        "duration_ms": duration_ms,
                        "success": True,
                        "error": None,
                    }
                )
                return raw_content
            except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
                last_exc = exc
                duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self._append_call_log(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "call_kind": call_kind,
                        "model": model,
                        "attempt": attempt,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "estimated_cost_usd": 0.0,
                        "duration_ms": duration_ms,
                        "success": False,
                        "error": str(exc),
                    }
                )
                if attempt < self.max_retries and self.backoff_base_s > 0:
                    time.sleep(self.backoff_base_s * (2 ** (attempt - 1)))

        raise LLMUnavailableError(f"LLM request failed after {self.max_retries} attempts: {last_exc}") from last_exc

    def _append_call_log(self, entry: dict[str, Any]) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
