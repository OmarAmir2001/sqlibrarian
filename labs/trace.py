# labs/trace.py
"""One user's latest questions, read back from query_log: what was asked, the SQL the
model wrote, the guard's verdict, the outcome and where the time went. This is how we
find where an answer went wrong. query_log never holds the rows.

    uv run python -m labs.trace 252001        # a student's id (their username)
    uv run python -m labs.trace ta3 --last 5
"""

import argparse

import psycopg

from sqlibrarian.core.config import get_settings

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("username")
    p.add_argument("--last", type=int, default=10)
    args = p.parse_args()
    with psycopg.connect(get_settings().require("APP_DB_URL")) as db:
        rows = db.execute(
            "SELECT q.asked_at, q.question, q.generated_sql, q.guard_verdict, q.guard_reason,"
            " q.outcome, q.retried, q.row_count, q.timings_ms FROM query_log q"
            " JOIN users u USING (user_id) WHERE u.username = %s"
            " ORDER BY q.asked_at DESC LIMIT %s",
            (args.username, args.last),
        ).fetchall()
    if not rows:
        raise SystemExit(f"No questions from {args.username} yet.")
    for at, question, sql, verdict, reason, outcome, retried, n, timings in reversed(rows):
        print(f"\n{at:%Y-%m-%d %H:%M:%S}  {question}")
        print(f"  model →  {sql or '(no query)'}")
        print(f"  guard    {verdict or '-'}{f' ({reason})' if reason else ''}")
        print(f"  result   {outcome}, {n} rows{', after one retry' if retried else ''}")
        print(f"  time ms  {timings}")
