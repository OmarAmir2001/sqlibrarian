# src/sqlibrarian/baselines/common.py
"""Shared pieces of every baseline run: the questions, a resumable writer, the summary file,
and the same SQL guard the API uses.

Output is the format of evaluation/generate.py, so evaluation/score.py scores it unchanged:
    data/eval/predictions/<run>.jsonl       one line per question: id, raw, sql, seconds, plus
                                            calls, tokens_in, tokens_out, guard_ok, guard_reason,
                                            retried, refused, rows_sent_to_model
    data/eval/predictions/<run>.meta.json   run, approach, model, timing, limits checked

Resumable: a run stopped (e.g. by Groq's daily limit) skips the ids it already wrote when the
same command runs again, and the summary is rebuilt from every line in the file.
"""

import fcntl
import json
import statistics
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from sqlibrarian.core.config import get_settings
from sqlibrarian.core.enums import Baseline
from sqlibrarian.core.errors import ConflictError
from sqlibrarian.core.log import get_logger
from sqlibrarian.prompts import PROMPT_VERSION
from sqlibrarian.services.guard import check

log = get_logger(__name__)

ROW_DEFAULTS = {
    "calls": 0, "tokens_in": 0, "tokens_out": 0, "guard_ok": False, "guard_reason": "",
    "retried": False, "refused": False, "rows_sent_to_model": 0,
}  # fmt: skip


@dataclass(frozen=True)
class EvalSet:
    """What one run answers: our schema or the held-out (renamed) one."""

    heldout: bool
    schema_path: Path
    questions_path: Path
    allowed_tables: frozenset[str] | None  # None = the guard's own list (our names)

    @property
    def suffix(self) -> str:
        return "-heldout" if self.heldout else ""


def eval_set(heldout: bool = False, questions: Path | None = None) -> EvalSet:
    p = get_settings().paths
    if not heldout:
        return EvalSet(False, p.schema, questions or p.dev_questions, None)
    from sqlibrarian.training_data.schema_variants import parse_schema

    tables = frozenset(parse_schema(p.schema_heldout.read_text("utf-8")))
    return EvalSet(True, p.schema_heldout, questions or p.dev_questions_heldout, tables)


def load_questions(path: Path, limit: int | None = None) -> list[dict]:
    rows = [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]
    return rows[:limit] if limit else rows


def guard_fields(sql: str, es: EvalSet) -> dict:
    """The API's guard on the final SQL. The scored `sql` stays the extracted query, as in the
    fine-tuned eval, so the numbers compare; refusals are counted separately in the report."""
    if not sql:
        return {"guard_ok": False, "guard_reason": "no query"}
    result = check(sql, allowed_tables=es.allowed_tables)
    return {"guard_ok": result.ok, "guard_reason": result.reason}


class PredictionWriter:
    """Appends one line per question, flushed at once; skips ids the file already has.

    Only one run may write a file at a time: two runs would answer the same questions
    twice and share one daily allowance. A lock file stops the second run at once."""

    def __init__(self, run: str, out_dir: Path | None = None) -> None:
        self.run = run
        self.out_dir = out_dir or get_settings().paths.predictions
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.out_dir / f"{run}.jsonl"
        self.meta_path = self.out_dir / f"{run}.meta.json"
        self._lock = (self.out_dir / f"{run}.lock").open("w")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # released when the run ends
        except BlockingIOError:
            self._lock.close()
            raise ConflictError(
                f"another run is already writing {self.path.name}; wait for it to finish"
            ) from None
        lines = self.path.read_text("utf-8").splitlines() if self.path.exists() else []
        self.done = {json.loads(x)["id"] for x in lines if x.strip()}
        if self.done:
            log.info("baseline.resume", run=run, already_done=len(self.done))

    def close(self) -> None:
        """Release the lock (it is released anyway when the process ends)."""
        self._lock.close()

    def write(self, row: dict) -> None:
        full = {**ROW_DEFAULTS, **row}
        for key in ("id", "raw", "sql", "seconds"):
            if key not in full:
                raise ValueError(f"prediction row needs {key!r}")
        if full["id"] in self.done:
            return  # never two answers for one question
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(full, ensure_ascii=False) + "\n")
        self.done.add(full["id"])

    def write_meta(self, approach: Baseline, model: str, es: EvalSet, **extra) -> dict:
        """The summary, rebuilt from every line in the file (so resumed runs are complete)."""
        rows = [json.loads(x) for x in self.path.read_text("utf-8").splitlines() if x.strip()]
        seconds = sorted(r["seconds"] for r in rows)
        meta = {
            "run": self.run, "approach": str(approach), "model": model,
            "prompt_version": PROMPT_VERSION, "questions_file": str(es.questions_path),
            "schema_file": str(es.schema_path), "n_questions": len(rows),
            "mean_seconds": round(statistics.mean(seconds), 3) if seconds else 0,
            "p50_seconds": round(statistics.median(seconds), 3) if seconds else 0,
            "p95_seconds": round(seconds[int(0.95 * (len(seconds) - 1))], 3) if seconds else 0,
            "calls": sum(r["calls"] for r in rows),
            "tokens_in": sum(r["tokens_in"] for r in rows),
            "tokens_out": sum(r["tokens_out"] for r in rows),
            "date": date.today().isoformat(), **extra,
        }  # fmt: skip
        self.meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", "utf-8")
        log.info("baseline.meta", run=self.run, n=len(rows), p95=meta["p95_seconds"])
        return meta


class Timer:
    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.seconds = round(time.perf_counter() - self.start, 3)
