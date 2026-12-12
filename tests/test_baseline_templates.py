"""B4: closest template, slot filling, refusals; and the real bank loads and is complete."""

from sqlibrarian.baselines.templates import TemplateAnswerer, load_bank
from sqlibrarian.core.enums import QuestionKind

CATALOG = [("CS 201", "Data Structures", "هياكل البيانات"), ("BS 101", "Calculus", "التفاضل")]
BANK = {
    "aliases": {"DS": "CS 201"},
    "templates": [
        {"name": "grade", "kind": "grade", "slots": ["course"],
         "sql": "SELECT e.total FROM enrollments e WHERE e.course_code = {course}",
         "examples": ["what did i get in {course}", "جبت كام في {course}"]},
        {"name": "gpa", "kind": "gpa", "slots": [],
         "sql": "SELECT cumulative_gpa FROM students",
         "examples": ["what is my cumulative gpa", "معدلي التراكمي كام"]},
        {"name": "failed", "kind": "failed", "slots": [],
         "sql": "SELECT c.{title} FROM courses c", "examples": ["which courses did i fail"]},
    ],
}  # fmt: skip


def test_picks_template_fills_slots_and_refuses():
    a = TemplateAnswerer(BANK, CATALOG)
    got = a.answer("what did i get in data structures")
    assert got.template == "grade" and "'CS 201'" in got.sql and not got.refused
    assert a.answer("جبت كام في DS").sql.endswith("'CS 201'")
    assert a.answer("what is my cumulative gpa please").sql == "SELECT cumulative_gpa FROM students"
    assert "title_ar" in a.answer("المواد اللي سقطت فيها which courses did i fail").sql
    no_course = a.answer("what did i get in astrology")
    assert no_course.sql == "" and no_course.refused == "no course found"
    assert a.answer("zzzz qqqq").refused.startswith("no template close enough")


def test_real_bank_covers_every_kind_with_enough_examples():
    bank = load_bank()
    kinds = {t["kind"] for t in bank["templates"]}
    assert kinds == {k.value for k in QuestionKind}
    assert all(len(t["examples"]) >= 6 for t in bank["templates"])
    assert all("student_id" not in t["sql"] for t in bank["templates"]), (
        "RLS filters, not templates"
    )
