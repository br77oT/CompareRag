"""Centralised, env-overridable runtime configuration."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BENCHRAG_", env_file=".env", extra="ignore")

    qdrant_url: str = "http://localhost:6333"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b-instruct"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # SQLite file backing Dataset / Sweep / Trace / Result rows (PRD §Sweep model).
    db_path: str = "data/benchrag.db"

    chunk_target_tokens: int = 512
    retrieval_top_k: int = 5


settings = Settings()
