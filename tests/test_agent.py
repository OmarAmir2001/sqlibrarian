"""The agent without fine-tuning, with a scripted fake model: the loop, the tools, the
guard and the limits. The database tests run when records_db is up."""

import asyncio
import json

import psycopg
import pytest

from sqlibrarian.core.config import get_settings
from sqlibrarian.providers.llm.tool_calling import LLMReply, ToolCall
from sqlibrarian.services.agent_tools import SPECS, ToolError, parse, schema_blocks


class FakeLLM:
    """Plays the model: returns the next scripted reply, and remembers what it was sent."""

    def __init__(self, replies: list[LLMReply]) -> None:
        self.replies = replies
        self.sent: list[list[dict]] = []

    async def chat(self, messages, tools=None) -> LLMReply:
        self.sent.append(list(messages))
        return self.replies.pop(0)


def tool(name: str, **args) -> LLMReply:
    call = ToolCall(id=f"c{name}", name=name, arguments=json.dumps(args))
    return LLMReply(text="", tokens_in=100, tokens_out=10, tool_calls=[call])


def test_tool_specs_and_argument_checks():
    assert {s["function"]["name"] for s in SPECS} == {
        "describe_schema",
        "write_sql",
        "read_database",
    }
    with pytest.raises(ToolError, match="no tool"):
        parse(ToolCall("1", "drop_tables", "{}"))
    with pytest.raises(ToolError, match="Wrong arguments"):
        parse(ToolCall("1", "read_database", '{"sql": ""}'))
    blocks = schema_blocks(get_settings().paths.schema.read_text("utf-8"))
    assert "students" in blocks and blocks["students"].startswith("TABLE students")


def _db_up() -> bool:
    try:
        psycopg.connect(get_settings().READER_DB_URL or "", connect_timeout=2).close()
        return True
    except psycopg.Error:
        return False


@pytest.mark.skipif(not _db_up(), reason="records_db is not running")
def test_agent_writes_runs_and_answers_under_row_level_security():
    from psycopg_pool import AsyncConnectionPool

    from sqlibrarian.core.enums import Role
    from sqlibrarian.repositories.records import RecordsRepository
    from sqlibrarian.services.agent import AgentService
    from sqlibrarian.services.agent_tools import AgentTools
    from sqlibrarian.services.identity import Identity

    s = get_settings()
    with psycopg.connect(s.records_dsn) as conn:
        student, gpa = conn.execute(
            "SELECT student_id, cumulative_gpa FROM students WHERE cumulative_gpa IS NOT NULL"
            " ORDER BY student_id LIMIT 1"
        ).fetchone()
    agent_llm = FakeLLM([
        tool("write_sql", question="what's my gpa"),
        tool("read_database", sql="DELETE FROM students"),          # the guard refuses
        tool("read_database", sql="SELECT nope FROM students"),     # a database error
        tool("read_database", sql="SELECT cumulative_gpa FROM students"),
        LLMReply(text=f"Your GPA is {gpa}.", tokens_in=50, tokens_out=5),
    ])  # fmt: skip
    sql_llm = FakeLLM(
        [LLMReply(text="SELECT cumulative_gpa FROM students", tokens_in=2000, tokens_out=8)]
    )

    async def go():
        pool = AsyncConnectionPool(s.READER_DB_URL, open=False, min_size=1, max_size=1)
        await pool.open()
        try:
            tools = AgentTools(sql_llm, RecordsRepository(pool), s.paths.schema.read_text("utf-8"))
            agent = AgentService(agent_llm, tools)
            return await agent.answer(
                "what's my gpa", Identity(0, Role.STUDENT, student_id=student)
            )
        finally:
            await pool.close()

    r = asyncio.run(go())
    results = [t["result"] for t in r.trace]
    assert results[0] == {"sql": "SELECT cumulative_gpa FROM students"}
    assert "safety check" in results[1]["error"]
    assert "database error" in results[2]["error"]
    assert results[3]["rows"] == [[float(gpa)]]  # only this student's row: row-level security
    assert r.sql == "SELECT cumulative_gpa FROM students" and r.answer.startswith("Your GPA")
    assert r.steps == 5 and r.calls == 6 and r.rows_sent == 1 and r.stopped == ""
    assert r.tokens_in == 100 * 4 + 50 + 2000


@pytest.mark.skipif(not _db_up(), reason="records_db is not running")
def test_agent_stops_at_the_step_limit():
    from sqlibrarian.core.enums import Role
    from sqlibrarian.services.agent import AgentService
    from sqlibrarian.services.agent_tools import AgentTools
    from sqlibrarian.services.identity import Identity

    s = get_settings()
    endless = FakeLLM([tool("describe_schema") for _ in range(s.AGENT_MAX_STEPS + 2)])
    tools = AgentTools(endless, None, s.paths.schema.read_text("utf-8"))
    r = asyncio.run(
        AgentService(endless, tools).answer("hi", Identity(0, Role.STUDENT, student_id=1))
    )
    assert r.steps == s.AGENT_MAX_STEPS and r.stopped == "max_steps" and r.sql == ""
