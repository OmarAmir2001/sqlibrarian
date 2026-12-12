# src/sqlibrarian/repositories/query_log.py
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool


class QueryLogRepository:
    """app_db.query_log: one row per question. Never the rows a query returned."""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self.pool = pool

    async def add(
        self, *, user_id: int, question: str, language: str, sql: str | None,
        verdict: str | None, guard_reason: str | None, row_count: int, retried: bool,
        timings_ms: dict, model_version: str, outcome: str,
    ) -> None:  # fmt: skip
        async with self.pool.connection() as conn:
            await conn.execute(
                "INSERT INTO query_log (user_id, question, language, generated_sql, guard_verdict,"
                " guard_reason, row_count, retried, timings_ms, model_version, outcome)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (user_id, question, language, sql, verdict, guard_reason, row_count, retried,
                 Jsonb(timings_ms), model_version, outcome),
            )  # fmt: skip

    async def ping(self) -> None:
        async with self.pool.connection() as conn:
            await conn.execute("SELECT 1")
