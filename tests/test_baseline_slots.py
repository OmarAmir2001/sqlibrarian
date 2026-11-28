"""B4 slot filling: Arabic spelling, course names and codes, terms, levels."""

from sqlibrarian.baselines.slots import (
    CURRENT_TERM,
    LAST_TERM,
    NEXT_TERM,
    CourseMatcher,
    is_arabic,
    level_number,
    normalize,
    sql_literal,
    term_expression,
)

CATALOG = [
    ("CS 201", "Data Structures", "هياكل البيانات"),
    ("CS 301", "Programming Languages", "لغات البرمجة"),
    ("CS 411", "Parallel Programming", "البرمجة المتوازية"),
    ("BS 101", "Calculus 1", "تفاضل وتكامل 1"),
]
ALIASES = {"DS": "CS 201", "داتا ستركتشر": "CS 201"}


def test_normalize_unifies_arabic_spelling_and_digits():
    assert normalize("أنا جِبْت كام في الـمادة؟") == normalize("انا جبت كام في المادة")
    assert normalize("المستوى ٢") == "المستوي 2"
    assert normalize("مدرسة") == "مدرسه"
    assert is_arabic("الـ GPA بتاعي") and not is_arabic("my GPA")


def test_course_by_title_code_alias_and_longest_name():
    m = CourseMatcher(CATALOG, ALIASES)
    assert m.match("what did i get in data structres", 85).code == "CS 201"  # typo
    assert m.match("انا جبت كام في هياكل البيانات", 85).code == "CS 201"
    assert m.match("grade in cs201?", 85).code == "CS 201"
    assert m.match("ايه درجتي في الداتا ستركتشر", 85).code == "CS 201"
    assert m.match("my DS grade", 85).code == "CS 201"
    assert m.match("final in parallel programming", 85).code == "CS 411"
    assert m.match("what's my gpa", 85) is None


def test_terms_and_levels():
    assert term_expression("my gpa last term") == LAST_TERM
    assert term_expression("معدلي في الترم اللي فات") == LAST_TERM
    assert term_expression("courses this semester") == CURRENT_TERM
    assert term_expression("ينفع اسجل ايه الترم الجاي") == NEXT_TERM
    assert "season = 'fall' AND year = 2025" in term_expression("grades for fall 2025")
    assert "season = 'spring' AND year = 2026" in term_expression("معدل ربيع ٢٠٢٦")
    assert term_expression("my gpa") is None
    assert level_number("how many level 2 courses") == 2
    assert level_number("مقررات المستوى الثاني") == 2
    assert level_number("مواد سنة تالتة") == 3
    assert level_number("my courses") is None


def test_sql_literal_escapes_quotes():
    assert sql_literal("O'Neil") == "'O''Neil'"
