# src/sqlibrarian/api/routes/ask.py
from fastapi import APIRouter

from sqlibrarian.api.dependencies import AskServiceDep, CurrentUser
from sqlibrarian.api.schemas.ask import AskRequest, AskResponse
from sqlibrarian.api.schemas.errors import documented

router = APIRouter(tags=["ask"], responses=documented(401, 422))


@router.post("/ask")
async def ask(body: AskRequest, identity: CurrentUser, service: AskServiceDep) -> AskResponse:
    """A question about the caller's own records: the answer, the SQL that ran, the rows.
    Row-level security in PostgreSQL decides which rows; the model never sees any."""
    result = await service.ask(body.question, identity)
    return AskResponse(
        answer=result.answer, sql=result.sql, columns=result.columns, rows=result.rows,
        outcome=result.outcome, timings_ms=result.timings_ms,
    )  # fmt: skip
