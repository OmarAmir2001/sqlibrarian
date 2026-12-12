# src/sqlibrarian/api/main.py
"""The SQLibrarian API.

    uv run uvicorn sqlibrarian.api.main:app --port 8000

Needs both databases (READER_DB_URL, APP_DB_URL, APPROVER_DB_URL), JWT_SECRET, and a
model server at MODEL_SERVER_URL (llama.cpp `llama-server` or vLLM, see README).

Routes (one router each, api/routes/):
    GET  /health                  is the API up, and can it reach both databases?
    POST /auth/login              username + password -> token
    POST /ask                     a question -> answer, the SQL that ran, the rows
    GET  /plans/pending           (TA) advisees' pending plans with the checker's flags
    POST /plans/{plan_id}/review  (TA) approve or reject: the only write
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from psycopg_pool import AsyncConnectionPool

from sqlibrarian.api.errors import add_error_handlers
from sqlibrarian.api.routes import ask, auth, health, plans
from sqlibrarian.core.config import get_settings
from sqlibrarian.core.log import configure_logging, get_logger
from sqlibrarian.providers.llm.openai_compatible import OpenAICompatibleModel
from sqlibrarian.repositories.query_log import QueryLogRepository
from sqlibrarian.repositories.records import RecordsRepository
from sqlibrarian.services.ask import AskService

log = get_logger(__name__)

# What the API cannot start without. Checked once, at startup, all together.
REQUIRED = ("READER_DB_URL", "APP_DB_URL", "APPROVER_DB_URL", "JWT_SECRET")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Runs once when the server starts (before `yield`) and once when it stops (after)."""
    s = get_settings()
    # 1. One pool per database role: each role can do only its own job (row-level security)
    reader = AsyncConnectionPool(s.require("READER_DB_URL"), open=False, min_size=1, max_size=10)
    app_db = AsyncConnectionPool(s.require("APP_DB_URL"), open=False, min_size=1, max_size=5)
    approver = AsyncConnectionPool(s.require("APPROVER_DB_URL"), open=False, min_size=1, max_size=3)
    for pool in (reader, app_db, approver):
        await pool.open()
    app.state.reader_pool, app.state.app_pool, app.state.approver_pool = reader, app_db, approver

    # 2. The model client (the tests put a fake in app.state.generator first)
    model = getattr(app.state, "generator", None) or OpenAICompatibleModel()
    app.state.ask_service = AskService(model, RecordsRepository(reader), QueryLogRepository(app_db))
    log.info("api.started", model_server=s.MODEL_SERVER_URL, prompt=s.SQL_PROMPT_VERSION)
    try:
        yield
    finally:
        await model.aclose()
        for pool in (reader, app_db, approver):
            await pool.close()
        log.info("api.stopped")


def create_app() -> FastAPI:
    # 1. Settings first: stop with every missing name at once, never a value (secrets)
    missing = get_settings().missing(*REQUIRED)
    if missing:
        raise SystemExit(
            "Configuration error. Add these to .env (see .env.example):\n  " + "\n  ".join(missing)
        )
    # 2. Logging, then the app itself
    configure_logging()
    app = FastAPI(
        title="SQLibrarian",
        description="Answers students' questions about their own records, in Arabic or English.",
        lifespan=lifespan,
    )
    # 3. One error shape for everything, then one router per feature
    add_error_handlers(app)
    for router in (health.router, auth.router, ask.router, plans.router):
        app.include_router(router)
    return app


app = create_app()
