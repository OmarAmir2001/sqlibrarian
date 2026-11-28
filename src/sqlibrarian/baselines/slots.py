# src/sqlibrarian/baselines/slots.py
"""B4's slot filling: read a course, a term or a number out of a question.

Everything that goes into SQL is built from the course catalog or from fixed SQL text,
never from the question itself, so a question cannot inject SQL:
    course -> a quoted course_code from the catalog
    term   -> one of a few fixed SQL expressions on `terms`
    level / number -> an int
"""

import re
import unicodedata
from dataclasses import dataclass

from rapidfuzz import fuzz

_TASHKEEL = re.compile(r"[ً-ْٰـ]")  # short vowels, shadda, dagger alif, tatweel
_ARABIC_LETTER = re.compile(r"[؀-ۿ]")
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    """One spelling for matching: lower case, no tashkeel or tatweel, أ/إ/آ → ا, ة → ه,
    ى → ي, Arabic digits → 0-9, the Arabic question mark and comma → spaces."""
    t = unicodedata.normalize("NFKC", text).lower().translate(_DIGITS)
    t = _TASHKEEL.sub("", t)
    t = re.sub("[أإآ]", "ا", t).replace("ة", "ه").replace("ى", "ي")
    t = re.sub(r"[؟?!.,،؛;:\"'()]", " ", t)
    return _SPACES.sub(" ", t).strip()


def is_arabic(text: str) -> bool:
    """Arabic or mixed: the answer shows Arabic names (title_ar), as the house rule says."""
    return bool(_ARABIC_LETTER.search(text))


def sql_literal(value: str) -> str:
    """A safe SQL string literal (single quotes doubled)."""
    return "'" + value.replace("'", "''") + "'"


# ---------------------------------------------------------------- courses


@dataclass(frozen=True)
class CourseMatch:
    code: str
    score: float  # 0-100
    span: str  # the catalog name or alias that matched (normalised)


_CODE = re.compile(r"\b([a-z]{1,3})\s?-?\s?(\d{3})\b")


class CourseMatcher:
    """Finds the course a question names: by code ("CS 201", "cs201"), by English or Arabic
    title, or by a short form listed in the template bank ("DS", "داتا ستركتشر").
    Longer names win ties, so "Parallel Programming" beats "Programming"."""

    def __init__(self, courses: list[tuple[str, str, str]], aliases: dict[str, str] | None = None):
        self.codes = {code.lower().replace(" ", ""): code for code, _, _ in courses}
        self.names: list[tuple[str, str]] = []  # (normalised name, course_code)
        for code, title_en, title_ar in courses:
            self.names += [(normalize(title_en), code), (normalize(title_ar), code)]
        for alias, code in (aliases or {}).items():
            self.names.append((normalize(alias), code))
        self.names = [(n, c) for n, c in self.names if len(n) >= 2]

    def match(self, question: str, min_score: float) -> CourseMatch | None:
        q = normalize(question)
        for letters, digits in _CODE.findall(q):
            code = self.codes.get(letters + digits)
            if code:
                return CourseMatch(code, 100.0, f"{letters} {digits}")
        padded = f" {q} "
        best: CourseMatch | None = None
        for name, code in self.names:
            if len(name) <= 3:  # short forms ("ds", "os") only as whole words
                score = 100.0 if f" {name} " in padded else 0.0
            else:
                score = fuzz.partial_ratio(name, q)
            if score < min_score:
                continue
            if best is None or (score, len(name)) > (best.score, len(best.span)):
                best = CourseMatch(code, score, name)
        return best


# ---------------------------------------------------------------- terms

CURRENT_TERM = "(SELECT term_id FROM terms WHERE is_current)"
LAST_TERM = (
    "(SELECT MAX(term_id) FROM terms WHERE term_id < (SELECT term_id FROM terms WHERE is_current))"
)
NEXT_TERM = (
    "(SELECT MIN(term_id) FROM terms WHERE term_id > (SELECT term_id FROM terms WHERE is_current))"
)

_SEASONS = {
    "fall": ("fall", "autumn", "خريف", "الخريف"),
    "spring": ("spring", "ربيع", "الربيع"),
    "summer": ("summer", "صيف", "الصيف", "صيفي", "الصيفي"),
}
_TERM_PHRASES = [  # checked in order: "last"/"next" before "this", since "this" is a wider word
    (LAST_TERM, ("last term", "last semester", "previous term", "previous semester",
                 "الترم اللي فات", "الترم الي فات", "الفصل الماضي", "الفصل السابق",
                 "الترم الماضي", "الترم السابق", "الفصل اللي فات", "اخر ترم", "اخر فصل")),
    (NEXT_TERM, ("next term", "next semester", "coming term", "الترم الجاي", "الفصل القادم",
                 "الترم القادم", "الفصل الجاي", "الترم اللي جاي", "الفصل التالي")),
    (CURRENT_TERM, ("this term", "this semester", "current term", "current semester", "now",
                    "الترم ده", "الترم دا", "الفصل ده", "الفصل الحالي", "الترم الحالي",
                    "هذا الفصل", "هذا الترم", "دلوقتي", "حاليا", "الان")),
]  # fmt: skip
_YEAR = re.compile(r"\b(20\d\d)\b")


def term_expression(question: str) -> str | None:
    """A fixed SQL expression for the term a question names, or None.
    "fall 2025" → that term's id; "last term" → the term before the current one; ..."""
    q = f" {normalize(question)} "
    year = _YEAR.search(q)
    for season, words in _SEASONS.items():
        if year and any(f" {normalize(w)} " in q or normalize(w) in q for w in words):
            return f"(SELECT term_id FROM terms WHERE season = '{season}' AND year = {year[1]})"
    for expr, phrases in _TERM_PHRASES:
        if any(f" {normalize(p)} " in q for p in phrases):
            return expr
    return None


# ---------------------------------------------------------------- numbers and levels

_NUMBER_WORDS = {
    "one": 1, "first": 1, "two": 2, "second": 2, "three": 3, "third": 3, "four": 4, "fourth": 4,
    "الاول": 1, "اولي": 1, "واحد": 1, "الثاني": 2, "التاني": 2, "تانيه": 2, "ثانيه": 2, "اتنين": 2,
    "الثالث": 3, "التالت": 3, "تالته": 3, "ثالثه": 3, "تلاته": 3,
    "الرابع": 4, "رابعه": 4, "اربعه": 4,
}  # fmt: skip
_LEVEL_WORD = re.compile(r"(level|year|المستوي|مستوي|سنه|السنه|ليفل)\s+(\S+)")


def level_number(question: str) -> int | None:
    """Study-plan level 1-4 from "level 2", "second year", "المستوى الثاني", "سنة تانية"."""
    q = normalize(question)
    for _, word in _LEVEL_WORD.findall(q):
        value = int(word) if word.isdigit() else _NUMBER_WORDS.get(word)
        if value in (1, 2, 3, 4):
            return value
    return None
