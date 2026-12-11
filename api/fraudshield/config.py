from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://postgres:postgres@localhost:5434/fraudshield"
    redis_url: str = "redis://localhost:6380/0"
    cors_origins: str = "http://localhost:3003"
    model_path: Path = Path("models")
    summarizer: Literal["template", "openai"] = "template"
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    llm_api_key: str = ""
    llm_model: str = "gemini-2.0-flash"
    stream_name: str = "fs:transactions"
    decisions_stream: str = "fs:decisions"
    dead_letter_stream: str = "fs:transactions:dead"
    consumer_group: str = "scorers"
    max_deliveries: int = 3
    claim_idle_ms: int = 15_000

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]
