"""FastAPI entrypoint.

Run with: ``uv run uvicorn benchrag.main:app --reload`` (see scripts/start.sh).
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from benchrag.api.routes import api_router
from benchrag.settings import settings
from benchrag.store.db import connect
from benchrag.sweep.service import reap_running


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

    # Slice 13: on app boot, any sweep + cell still marked ``running``
    # belongs to a process that died mid-execution — reap them back to
    # ``queued`` so the next /run call picks up where it left off.
    # ``cancelling`` sweeps with nothing to finish go ``cancelled``.
    # Calling ``connect()`` here also runs migrations so the executor's
    # 0014 columns are guaranteed to exist before any request lands.
    reap_running(connect())

    return app


app = create_app()
