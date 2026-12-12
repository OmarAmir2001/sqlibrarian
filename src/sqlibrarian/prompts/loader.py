# src/sqlibrarian/prompts/loader.py
"""The ONE place that builds what the model sees, and reads back what it wrote.

Training, evaluation, the baselines and the API all call build_messages() and
extract_sql(), so the model always gets exactly the same layout.

The words live in files, one folder per version: prompts/<name>/<version>/
    rules.md       the system message
    question.md    the user message; blanks: $schema, $examples, $question
    retry.md       the one retry after a database error; blank: $error (optional)
    few_shot.json  example pairs, only for the few-shot baseline (optional)
Which version runs is a setting (SQL_PROMPT_VERSION). A blank left unfilled is an
error, not a silent gap. Changing the words needs a new version folder: every trained
model learned one exact prompt (tests/test_prompt.py checks v1 never changes).
"""

import json
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from string import Template

from sqlibrarian.core.config import get_settings

PROMPTS_DIR = Path(__file__).parent


@dataclass(frozen=True)
class Prompt:
    """One version of one prompt."""

    name: str
    version: str
    rules: str
    question: Template
    retry: Template | None
    few_shot: tuple[tuple[str, str], ...]


def load_prompt(name: str, version: str) -> Prompt:
    """Read a prompt's files. A missing version stops with a clear message."""
    folder = PROMPTS_DIR / name / version
    if not folder.is_dir():
        raise FileNotFoundError(f"There is no prompt folder prompts/{name}/{version}")

    def read(file: str) -> str | None:
        path = folder / file
        return path.read_text(encoding="utf-8").strip() if path.exists() else None

    examples = json.loads(read("few_shot.json") or "[]")
    retry = read("retry.md")
    return Prompt(
        name=name,
        version=version,
        rules=read("rules.md") or "",
        question=Template(read("question.md") or "$question"),
        retry=Template(retry) if retry is not None else None,
        few_shot=tuple((e["question"], e["sql"]) for e in examples),
    )


@cache
def sql_prompt() -> Prompt:
    """The SQL prompt of the configured version, read once."""
    return load_prompt("sql", get_settings().SQL_PROMPT_VERSION)


def build_messages(
    schema_text: str,
    question: str,
    sql: str | None = None,
    examples: list[tuple[str, str]] | tuple[tuple[str, str], ...] | None = None,
) -> list[dict]:
    """Chat messages for one question. Leave sql=None for evaluation and the API (a
    training example adds the answer). `examples` = (question, sql) pairs shown after
    the schema, e.g. sql_prompt().few_shot for the few-shot baseline."""
    p = sql_prompt()
    shown = ""
    if examples:
        pairs = "\n\n".join(f"Question: {q}\nSQL: {s}" for q, s in examples)
        shown = f"Examples:\n{pairs}\n\n"
    user = p.question.substitute(schema=schema_text, examples=shown, question=question)
    messages = [{"role": "system", "content": p.rules}, {"role": "user", "content": user}]
    if sql is not None:
        messages.append({"role": "assistant", "content": sql.strip()})
    return messages


def build_retry_messages(messages: list[dict], sql: str, error: str) -> list[dict]:
    """The one retry (SDD): the first prompt, the model's query, and the database error.
    Only PostgreSQL's message goes back to the model, never any row."""
    template = sql_prompt().retry
    if template is None:
        raise FileNotFoundError("prompts/sql/<version>/retry.md is missing")
    retry = template.substitute(error=error)
    return [*messages, {"role": "assistant", "content": sql}, {"role": "user", "content": retry}]


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```(?:sql|postgresql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_START = re.compile(r"\b(SELECT|WITH)\b", re.IGNORECASE)


def extract_sql(text: str) -> str:
    """Pull the query out of a model reply: drop thinking blocks and code fences,
    start at the first SELECT or WITH, stop at the first semicolon.
    Returns "" when there is no query."""
    text = _THINK.sub("", text)
    if fence := _FENCE.search(text):
        text = fence.group(1)
    start = _START.search(text)
    if not start:
        return ""
    return text[start.start() :].split(";", 1)[0].strip()
