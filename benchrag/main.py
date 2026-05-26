"""FastAPI entrypoint.

Run with: ``uv run uvicorn benchrag.main:app --reload`` (see scripts/start.sh).
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from benchrag.api.routes import api_router
from benchrag.settings import settings


def create_app() -> FastAPI:
    app = FastAPI(title="BenchRag", version="0.0.1")
    # Vite dev server origin comes from settings (BENCHRAG_WEB_PORT).
    # Tighten when we add auth / deploy.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[settings.web_origin],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True}

    app.include_router(api_router)
    return app


app = create_app()
