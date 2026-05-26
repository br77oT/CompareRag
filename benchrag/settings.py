"""Centralised, env-overridable runtime configuration.

All port and host defaults live here; bash scripts, ``docker-compose.yml``,
and ``web/vite.config.ts`` read the same ``BENCHRAG_*`` env vars so
``BENCHRAG_API_PORT=9000 scripts/start.sh`` flows through the whole stack.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BENCHRAG_", env_file=".env", extra="ignore")

    api_port: int = 8000
    web_port: int = 5173

    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_grpc_port: int = 6334

    ollama_host: str = "localhost"
    ollama_port: int = 11434

    ollama_model: str = "qwen2.5:7b-instruct"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # SQLite file backing Dataset / Sweep / Trace / Result rows (PRD §Sweep model).
    db_path: str = "data/benchrag.db"

    chunk_target_tokens: int = 512
    retrieval_top_k: int = 5

    @property
    def qdrant_url(self) -> str:
        return f"http://{self.qdrant_host}:{self.qdrant_port}"

    @property
    def ollama_url(self) -> str:
        return f"http://{self.ollama_host}:{self.ollama_port}"

    @property
    def web_origin(self) -> str:
        return f"http://localhost:{self.web_port}"


settings = Settings()
