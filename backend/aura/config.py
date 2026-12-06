"""Central configuration shared by every AURA experiment."""

from typing import Final

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings loaded from environment variables and an optional local .env file."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    ollama_host: str = "http://localhost:11434"
    dev_model: str = "qwen2.5:1.5b"
    main_model: str = "qwen2.5:3b"
    database_url: str = "postgresql://user:password@localhost:5432/aura"
    test_database_url: str | None = None


settings = Settings()

# This is the single generation configuration for every LLM call in AURA.
GENERATION_OPTIONS: Final[dict[str, int]] = {
    "temperature": 0,
    "seed": 42,
    "num_ctx": 4096,
    "num_predict": 384,
}
