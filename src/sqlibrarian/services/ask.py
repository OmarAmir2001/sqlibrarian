# src/sqlibrarian/services/ask.py
"""One question, start to finish (UC1/UC2):

    question -> build_messages -> model -> extract_sql -> guard -> run under RLS
             -> (one retry with the database error) -> bilingual answer -> query_log

The model only ever sees the schema text and the question. Rows never go back to the
model and are never logged: query_log stores the question, the SQL, the verdict, the
row count and the timings.
"""

import time
from dataclasses import dataclass, field
from functools import cached_property

from sqlibrarian.core.config import get_settings
from sqlibrarian.core.enums import AskOutcome
from sqlibrarian.core.errors import QueryError, UnavailableError
from sqlibrarian.core.log import get_logger
from sqlibrarian.prompts import build_messages, build_retry_messages, extract_sql
from sqlibrarian.providers.llm.base import SqlModel
from sqlibrarian.repositories.query_log import QueryLogRepository
from sqlibrarian.repositories.records import RecordsRepository
from sqlibrarian.services import guard
from sqlibrarian.services.composer import answer_language, compose
from sqlibrarian.services.identity import Identity

log = get_logger(__name__)


@dataclass
class AskResult:
    answer: str
    outcome: AskOutcome
    sql: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[list] = field(default_factory=list)
    timings_ms: dict[str, int] = field(default_factory=dict)
    retried: bool = False
    guard_reason: str = ""


class AskService:
    def __init__(
        self, model: SqlModel, records: RecordsRepository, query_log: QueryLogRepository
    ) -> None:
        self.model = model
        self.records = records
        self.query_log = query_log

    @cached_property
    def schema_text(self) -> str:
        return get_settings().paths.schema.read_text("utf-8")

    async def ask(self, question: str, identity: Identity) -> AskResult:
        timings: dict[str, int] = {}
        result = await self._answer(question, identity, timings)
        result.timings_ms = timings
        await self._log(question, identity, result)
        # Ids and counts only: never the question's rows
        log.info(
            "ask.done", user=identity.user_id, outcome=result.outcome, rows=len(result.rows),
            retried=result.retried, **{f"ms_{k}": v for k, v in timings.items()},
        )  # fmt: skip
        return result

    async def _answer(self, question: str, identity: Identity, timings: dict) -> AskResult:
        messages = build_messages(self.schema_text, question)
        retried = False
        for attempt in range(2):  # the first try and at most one retry
            # 1. The model writes one query
            try:
                with _timer(timings, "generate" if attempt == 0 else "generate_retry"):
                    sql = extract_sql(await self.model.complete(messages))
            except UnavailableError as e:
                log.warning("ask.model_error", error=str(e))
                return self._done(question, AskOutcome.MODEL_ERROR, retried=retried)
            # 2. The guard: one SELECT on allowed tables, or nothing runs
            with _timer(timings, "guard"):
                verdict = guard.check(sql)
            if not verdict.ok:
                return self._done(
                    question, AskOutcome.REJECTED, sql=sql or None, retried=retried,
                    guard_reason=verdict.reason,
                )  # fmt: skip
            # 3. Run the guard's version as this user; a database error gets one retry
            try:
                with _timer(timings, "run" if attempt == 0 else "run_retry"):
                    data = await self.records.run(verdict.sql, identity)
            except QueryError as e:
                if attempt == 0:
                    messages, retried = build_retry_messages(messages, verdict.sql, str(e)), True
                    continue
                return self._done(question, AskOutcome.DB_ERROR, sql=verdict.sql, retried=True)
            outcome = AskOutcome.ANSWERED if data.rows else AskOutcome.NO_ROWS
            return self._done(
                question, outcome, sql=verdict.sql, columns=data.columns, rows=data.rows,
                retried=retried,
            )  # fmt: skip
        raise AssertionError("unreachable")

    @staticmethod
    def _done(question: str, outcome: AskOutcome, **kw) -> AskResult:
        answer = compose(question, outcome, kw.get("columns", []), kw.get("rows", []))
        return AskResult(answer=answer, outcome=outcome, **kw)

    async def _log(self, question: str, identity: Identity, r: AskResult) -> None:
        verdict = None
        if r.outcome is AskOutcome.REJECTED:
            verdict = "rejected"
        elif r.sql:
            verdict = "allowed"
        await self.query_log.add(
            user_id=identity.user_id, question=question, language=answer_language(question),
            sql=r.sql, verdict=verdict, guard_reason=r.guard_reason or None,
            row_count=len(r.rows), retried=r.retried, timings_ms=r.timings_ms,
            model_version=get_settings().SERVED_MODEL_NAME, outcome=r.outcome,
        )  # fmt: skip


class _timer:
    def __init__(self, timings: dict, name: str) -> None:
        self.timings, self.name = timings, name

    def __enter__(self):
        self.start = time.perf_counter()

    def __exit__(self, *exc):
        self.timings[self.name] = round((time.perf_counter() - self.start) * 1000)
        return False
