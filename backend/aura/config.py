"""Central configuration shared by every AURA experiment."""

import json
from typing import Final

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings loaded from environment variables and an optional local .env file."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    ollama_host: str = "http://localhost:11434"
    dev_model: str = "qwen2.5:1.5b"
    main_model: str = "qwen2.5:3b"
    database_url: str = "postgresql://user:password@localhost:5432/aura"
    test_database_url: str | None = None
    cors_origins: list[str] | str = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]
    )
    max_message_chars: int = Field(default=4000, ge=1)
    max_history_turns: int = Field(default=20, ge=0)

    @field_validator("cors_origins", mode="after")
    @classmethod
    def _parse_cors_origins(cls, value: list[str] | str) -> list[str]:
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith("["):
                parsed = json.loads(stripped)
                return [str(item).strip() for item in parsed if str(item).strip()]
            return [item.strip() for item in stripped.split(",") if item.strip()]
        return value


settings = Settings()

# This is the single generation configuration for every LLM call in AURA.
GENERATION_OPTIONS: Final[dict[str, int]] = {
    "temperature": 0,
    "seed": 42,
    "num_ctx": 4096,
    "num_predict": 384,
}
