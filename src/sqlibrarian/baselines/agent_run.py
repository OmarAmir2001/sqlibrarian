# src/sqlibrarian/baselines/agent_run.py
"""The agent without fine-tuning (services/agent.py) on the dev or test questions, scored
exactly like the fine-tuned model (evaluation/score.py).

    uv run --extra baselines python -m sqlibrarian.baselines.agent_run --limit 5     # a trial
    uv run --extra baselines python -m sqlibrarian.baselines.agent_run               # all
    uv run python -m sqlibrarian.evaluation.score \
        data/eval/predictions/baseline-agent-gpt-oss-120b.jsonl

Each question is answered as one sample student (row-level security, read-only); the
scored SQL is the last query the agent ran without error. Groq's free tier: a per-day
limit stops the run, keeps what it wrote, and the same command continues tomorrow.
"""

import argparse
import asyncio
import re
from pathlib import Path

import psycopg
from psycopg_pool import AsyncConnectionPool

from sqlibrarian.baselines.common import (
    PredictionWriter,
    Timer,
    eval_set,
    guard_fields,
    load_questions,
)
from sqlibrarian.core.config import get_settings
from sqlibrarian.core.enums import Baseline, Role
from sqlibrarian.core.log import configure_logging, get_logger
from sqlibrarian.evaluation.db import sample_students
from sqlibrarian.providers.llm.tool_calling import DailyLimitError, ToolCallingLLM
from sqlibrarian.repositories.records import RecordsRepository
from sqlibrarian.services.agent import AgentService
from sqlibrarian.services.agent_tools import AgentTools
from sqlibrarian.services.identity import Identity

log = get_logger(__name__)


def run_name(model: str) -> str:
    return "baseline-agent-" + re.sub(r"[^a-z0-9.]+", "-", model.lower().split("/")[-1])


async def main_async(model: str, limit: int | None, questions: Path | None) -> None:
    s = get_settings()
    es = eval_set(questions=questions)
    with psycopg.connect(s.records_dsn) as conn, conn.cursor() as cur:
        student = sample_students(cur)[0]  # the same first sample student the scorer uses
    identity = Identity(user_id=0, role=Role.STUDENT, student_id=student)
    writer = PredictionWriter(run_name(model))
    llm = ToolCallingLLM(model)
    pool = AsyncConnectionPool(s.require("READER_DB_URL"), open=False, min_size=1, max_size=2)
    await pool.open()
    agent = AgentService(
        llm, AgentTools(llm, RecordsRepository(pool), es.schema_path.read_text("utf-8"))
    )
    try:
        for q in load_questions(es.questions_path, limit):
            if q["id"] in writer.done:
                continue
            with Timer() as t:
                r = await agent.answer(q["question"], identity)
            writer.write({
                "id": q["id"], "raw": r.answer, "sql": r.sql, "seconds": t.seconds,
                "calls": r.calls, "tokens_in": r.tokens_in, "tokens_out": r.tokens_out,
                "refused": not r.sql, "rows_sent_to_model": r.rows_sent, "steps": r.steps,
                "stopped": r.stopped, "trace": r.trace, **guard_fields(r.sql, es),
            })  # fmt: skip
            print(f"{q['id']}  {r.steps} steps, {r.tokens_in + r.tokens_out} tokens  {r.sql[:70]}")
            await asyncio.sleep(s.BASELINE_WAIT_SECONDS)  # under the per-minute limit
    except DailyLimitError:
        log.warning("agent_run.daily_limit", done=len(writer.done))
        print(f"\nGroq's daily limit is used up after {len(writer.done)} questions. "
              "Run the same command tomorrow: it continues where it stopped.")  # fmt: skip
    finally:
        await pool.close()
        if writer.done:
            writer.write_meta(
                Baseline.AGENT, model, es, student=student,
                max_steps=s.AGENT_MAX_STEPS, rows_to_model=s.AGENT_ROWS_TO_MODEL,
            )  # fmt: skip


def main() -> None:
    configure_logging()
    p = argparse.ArgumentParser(description="The agent without fine-tuning, on the eval questions.")
    p.add_argument("--model", default=get_settings().AGENT_MODEL)
    p.add_argument("--limit", type=int, help="first N questions only (a trial)")
    p.add_argument("--questions", type=Path, help="default: the dev questions")
    args = p.parse_args()
    asyncio.run(main_async(args.model, args.limit, args.questions))


if __name__ == "__main__":
    main()
