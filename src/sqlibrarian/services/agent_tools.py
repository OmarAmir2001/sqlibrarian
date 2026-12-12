# src/sqlibrarian/services/agent_tools.py
"""The agent's three tools: a form for each one's arguments, and the code that runs it.

read_database goes through the same guard and the same row-level security as the real
API, as one student, read-only. Unlike our fine-tuned pipeline, the rows it returns are
sent to the outside model: rows_sent counts them (the privacy cost of this approach).
"""

import json
import re
from dataclasses import dataclass

from pydantic import BaseModel, Field, ValidationError

from sqlibrarian.core.config import get_settings
from sqlibrarian.core.enums import AgentTool
from sqlibrarian.core.errors import AppError, QueryError
from sqlibrarian.prompts import build_messages, extract_sql
from sqlibrarian.providers.llm.tool_calling import ToolCall, ToolCallingLLM
from sqlibrarian.repositories.records import RecordsRepository
from sqlibrarian.services import guard
from sqlibrarian.services.identity import Identity

# ===== The contracts: the docstring and the descriptions are what the model reads =====


class DescribeSchema(BaseModel):
    """Describe tables of the student-records database: what each column holds. No data."""

    tables: list[str] = Field(
        default=[], description="Table names, like enrollments. Empty: one line about every table."
    )


class WriteSql(BaseModel):
    """Turn a question about the student's record into one PostgreSQL SELECT for this database."""

    question: str = Field(
        min_length=2, max_length=500, description="The question, in the student's words"
    )
    hints: str = Field(
        default="", max_length=500,
        description="Optional: what to fix or use, e.g. 'use students.cumulative_gpa'",
    )  # fmt: skip


class ReadDatabase(BaseModel):
    """Run one SELECT on the student's records and see the columns and rows, or the error."""

    sql: str = Field(min_length=6, max_length=4000, description="One PostgreSQL SELECT")


FORMS: dict[AgentTool, type[BaseModel]] = {
    AgentTool.DESCRIBE_SCHEMA: DescribeSchema,
    AgentTool.WRITE_SQL: WriteSql,
    AgentTool.READ_DATABASE: ReadDatabase,
}


def spec(name: AgentTool, form: type[BaseModel]) -> dict:
    """The tool as the model sees it: a name, a description and a JSON schema from the form."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": form.__doc__,
            "parameters": form.model_json_schema(),
        },
    }


SPECS = [spec(name, form) for name, form in FORMS.items()]  # sent with every agent call


class ToolError(AppError):
    """The model called a tool the wrong way: the message goes back so it can fix the call."""

    code = "tool_error"


def parse(call: ToolCall) -> tuple[AgentTool, BaseModel]:
    """Check the model's arguments with the tool's form, like FastAPI checks a request body."""
    try:
        name = AgentTool(call.name)
    except ValueError:
        raise ToolError(
            f"There is no tool {call.name}. The tools are: {', '.join(FORMS)}."
        ) from None
    try:
        return name, FORMS[name].model_validate_json(call.arguments or "{}")
    except ValidationError as e:
        problems = "; ".join(
            f"{'.'.join(map(str, p['loc'])) or 'arguments'}: {p['msg']}" for p in e.errors()
        )
        raise ToolError(f"Wrong arguments for {call.name}: {problems}") from e


def schema_blocks(schema_text: str) -> dict[str, str]:
    """schema.txt -> {table: its block of lines}."""
    blocks = {}
    for block in re.split(r"\n\s*\n", schema_text):
        m = re.match(r"TABLE (\w+)", block.strip())
        if m:
            blocks[m.group(1)] = block.strip()
    return blocks


@dataclass
class ToolCost:
    """What the tools spent on top of the agent's own calls."""

    calls: int = 0  # model calls made inside write_sql
    tokens_in: int = 0
    tokens_out: int = 0
    rows_sent: int = 0  # database rows shown to the outside model
    last_good_sql: str = ""  # the last query read_database ran without error: the one scored


class AgentTools:
    def __init__(self, llm: ToolCallingLLM, records: RecordsRepository, schema_text: str) -> None:
        self.llm = llm
        self.records = records
        self.schema_text = schema_text
        self.blocks = schema_blocks(schema_text)

    async def run(self, call: ToolCall, identity: Identity, cost: ToolCost) -> dict:
        """Run one tool call. Problems come back as {"error": ...} for the model to read."""
        try:
            name, args = parse(call)
            if name is AgentTool.DESCRIBE_SCHEMA:
                return self._describe(args)
            if name is AgentTool.WRITE_SQL:
                return await self._write_sql(args, cost)
            return await self._read(args, identity, cost)
        except AppError as e:
            return {"error": e.message}

    def _describe(self, args: DescribeSchema) -> dict:
        if not args.tables:
            return {"tables": [b.splitlines()[0] for b in self.blocks.values()]}
        unknown = [t for t in args.tables if t not in self.blocks]
        if unknown:
            raise ToolError(f"No table {', '.join(unknown)}. Tables: {', '.join(self.blocks)}.")
        return {"schema": "\n\n".join(self.blocks[t] for t in args.tables)}

    async def _write_sql(self, args: WriteSql, cost: ToolCost) -> dict:
        # The same prompt our fine-tuned model reads (prompts/sql/v1): schema + question
        question = args.question + (f"\n(Hint: {args.hints})" if args.hints else "")
        reply = await self.llm.chat(build_messages(self.schema_text, question))
        cost.calls += 1
        cost.tokens_in += reply.tokens_in
        cost.tokens_out += reply.tokens_out
        sql = extract_sql(reply.text)
        return {"sql": sql} if sql else {"error": "no SELECT in the reply; try again with a hint"}

    async def _read(self, args: ReadDatabase, identity: Identity, cost: ToolCost) -> dict:
        verdict = guard.check(args.sql)
        if not verdict.ok:
            raise ToolError(f"refused by the safety check: {verdict.reason}")
        try:
            data = await self.records.run(verdict.sql, identity)
        except QueryError as e:
            raise ToolError(f"database error: {e.message}") from e
        cost.last_good_sql = args.sql
        shown = data.rows[: get_settings().AGENT_ROWS_TO_MODEL]
        cost.rows_sent += len(shown)
        return {"columns": data.columns, "rows": shown, "row_count": len(data.rows)}


def as_json(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False, default=str)
