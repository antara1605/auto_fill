from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = Path(__file__).resolve().parents[1]


def _default_env_files() -> tuple[Path, ...]:
    return (PROJECT_ROOT / ".env", BACKEND_ROOT / ".env")


class Settings(BaseSettings):
    """Application settings loaded from .env and environment variables."""

    model_config = SettingsConfigDict(
        env_file=_default_env_files(),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    groq_api_key: str = ""
    groq_model: str = ""
    llm_model: str = "gpt-4o-mini"
    vision_model: str = "gpt-4o-mini"
    llm_timeout_s: float = 60.0

    autofill_data_dir: str = "data"
    soffice_path: str | None = None
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    @property
    def effective_api_key(self) -> str:
        return self.openai_api_key.strip() or self.groq_api_key.strip()

    @property
    def effective_base_url(self) -> str:
        url = self.openai_base_url.strip().rstrip("/")
        if self.groq_api_key.strip() and not self.openai_api_key.strip() and url == "https://api.openai.com/v1":
            return "https://api.groq.com/openai/v1"
        return url

    @property
    def effective_llm_model(self) -> str:
        if self.groq_model.strip() and self.llm_model == "gpt-4o-mini":
            return self.groq_model.strip()
        return self.llm_model

    @property
    def data_dir(self) -> Path:
        raw = Path(self.autofill_data_dir)
        return raw if raw.is_absolute() else (PROJECT_ROOT / raw).resolve()

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
