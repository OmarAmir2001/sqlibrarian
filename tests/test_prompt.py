import pytest

from sqlibrarian.prompts import build_messages, extract_sql, sql_prompt


def test_messages_without_sql_have_system_and_user_only():
    msgs = build_messages("TABLE t (a INT)", "What's my GPA?")
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == sql_prompt().rules
    assert "TABLE t (a INT)" in msgs[1]["content"]
    assert "What's my GPA?" in msgs[1]["content"]


def test_messages_with_sql_add_trimmed_assistant_answer():
    msgs = build_messages("TABLE t (a INT)", "q", sql="  SELECT 1  \n")
    assert msgs[-1] == {"role": "assistant", "content": "SELECT 1"}


def test_examples_go_between_schema_and_question():
    msgs = build_messages("TABLE t (a INT)", "my GPA?", examples=[("q1", "SELECT 1")])
    user = msgs[1]["content"]
    assert user.index("TABLE t") < user.index("Question: q1") < user.index("Question: my GPA?")
    assert "SQL: SELECT 1" in user


@pytest.mark.parametrize(
    ("reply", "sql"),
    [
        ("SELECT 1", "SELECT 1"),
        ("```sql\nSELECT a FROM t;\n```", "SELECT a FROM t"),
        ("Here is the query:\nSELECT a FROM t; DROP TABLE t", "SELECT a FROM t"),
        (
            "<think>maybe SELECT b</think>\nWITH x AS (SELECT 1) SELECT * FROM x",
            "WITH x AS (SELECT 1) SELECT * FROM x",
        ),
        ("I can't answer that.", ""),
    ],
)
def test_extract_sql(reply, sql):
    assert extract_sql(reply) == sql


def test_retry_messages_add_the_query_and_the_error():
    from sqlibrarian.prompts import build_retry_messages

    first = build_messages("TABLE t (a INT)", "my gpa?")
    retry = build_retry_messages(first, "SELECT nope FROM t", 'column "nope" does not exist')
    assert retry[: len(first)] == first
    assert retry[-2] == {"role": "assistant", "content": "SELECT nope FROM t"}
    assert 'column "nope" does not exist' in retry[-1]["content"]


def test_v1_prompt_is_byte_for_byte_what_the_models_were_trained_on():
    """Every SFT and GRPO run learned prompt v1 as the Python code built it before the
    words moved into prompts/sql/v1/ (2026-12-12). tests/data/prompt_v1_golden.json holds
    that code's exact output; the files must reproduce it to the last character."""
    import json
    from pathlib import Path

    from sqlibrarian.prompts import build_retry_messages

    golden = json.loads(
        (Path(__file__).parent / "data" / "prompt_v1_golden.json").read_text(encoding="utf-8")
    )["cases"]
    schema = (Path(__file__).parents[1] / "data/eval/schema.txt").read_text(encoding="utf-8")
    assert build_messages(schema, "What's my GPA?") == golden["plain"]
    assert build_messages(schema, "انا جبت كام في Data Structures؟") == golden["arabic"]
    training = build_messages(schema, "معدلي كام", "SELECT cumulative_gpa FROM students\n")
    assert training == golden["training"]
    few_shot = build_messages(schema, "my advisor?", examples=sql_prompt().few_shot)
    assert few_shot == golden["few_shot"]
    assert build_messages("TABLE x: costs $5 ${a}", "is $question here?") == golden["dollar"]
    first = build_messages(schema, "q")
    retry = build_retry_messages(first, "SELECT nope FROM students", 'column "nope" does not exist')
    assert retry == golden["retry"]
