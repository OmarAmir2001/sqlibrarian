# src/sqlibrarian/baselines/templates.py
"""B4: answer with hand-written SQL templates, no language model (docs/baselines_plan.md, 4).

For each question: find the closest template by its example questions (TF-IDF on character
3-5-grams, cosine similarity), fill its slots from the question (baselines/slots.py), and
return the SQL. Below `template_min_similarity`, or when a slot can't be filled, it refuses.

    uv run --extra baselines python -m sqlibrarian.baselines.templates check  # runs? near-copies?
    uv run --extra baselines python -m sqlibrarian.baselines.templates tune   # refusal threshold
    uv run --extra baselines python -m sqlibrarian.baselines.templates run    # predictions

`check` runs every template as the sample students and compares every example question
with the dev (and test) questions; `tune` sets the refusal threshold on the examples only.

Templates use our table names, so there is no held-out run: B4 is tied to one schema.
"""

import argparse
import re
from dataclasses import dataclass

import psycopg
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from sqlibrarian.baselines.common import (
    PredictionWriter,
    Timer,
    eval_set,
    guard_fields,
    load_questions,
)
from sqlibrarian.baselines.slots import (
    LAST_TERM,
    CourseMatcher,
    is_arabic,
    level_number,
    normalize,
    sql_literal,
    term_expression,
)
from sqlibrarian.core.config import get_settings
from sqlibrarian.core.enums import Baseline
from sqlibrarian.core.log import configure_logging, get_logger

log = get_logger(__name__)
RUN = "baseline-templates"
_PLACEHOLDER = re.compile(r"\{(course|term|level)\}")


@dataclass(frozen=True)
class Answer:
    sql: str  # "" when refused
    template: str  # closest template, even when refused
    similarity: float
    refused: str  # why it refused, "" otherwise


def _for_matching(text: str) -> str:
    """Example questions and real ones in the same form: placeholders become plain words."""
    return normalize(_PLACEHOLDER.sub(lambda m: m[1], text))


class TemplateAnswerer:
    def __init__(self, bank: dict, catalog: list[tuple[str, str, str]]) -> None:
        s = get_settings()
        self.templates = bank["templates"]
        self.min_similarity = s.TEMPLATE_MIN_SIMILARITY
        self.min_course_score = s.COURSE_MATCH_MIN_SCORE
        self.courses = CourseMatcher(catalog, bank.get("aliases") or {})
        self.example_owner: list[int] = []
        texts: list[str] = []
        for i, t in enumerate(self.templates):
            for ex in t["examples"]:
                texts.append(_for_matching(ex))
                self.example_owner.append(i)
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.example_vectors = self.vectorizer.fit_transform(texts)
        self.example_texts = texts

    def closest(self, question: str, skip_example: int | None = None) -> tuple[int, float]:
        """(template index, similarity of its closest example)."""
        course = self.courses.match(question, self.min_course_score)
        text = normalize(question)
        if course and course.span in text:
            text = text.replace(course.span, " course ")
        sims = cosine_similarity(self.vectorizer.transform([text]), self.example_vectors)[0]
        if skip_example is not None:
            sims[skip_example] = -1.0
        best = int(sims.argmax())
        return self.example_owner[best], float(sims[best])

    def fill(self, template: dict, question: str) -> tuple[str, str]:
        """(SQL, "") or ("", why a slot could not be filled)."""
        values = {"title": "title_ar" if is_arabic(question) else "title_en"}
        for slot in template["slots"]:
            if slot == "course":
                m = self.courses.match(question, self.min_course_score)
                if m is None:
                    return "", "no course found"
                values["course"] = sql_literal(m.code)
            elif slot == "term":
                expr = term_expression(question)
                if expr is None:
                    return "", "no term found"
                values["term"] = expr
            elif slot == "level":
                level = level_number(question)
                if level is None:
                    return "", "no level found"
                values["level"] = str(level)
        return template["sql"].format(**values), ""

    def answer(self, question: str) -> Answer:
        i, sim = self.closest(question)
        name = self.templates[i]["name"]
        if sim < self.min_similarity:
            return Answer("", name, sim, f"no template close enough ({sim:.2f})")
        sql, why = self.fill(self.templates[i], question)
        return Answer(sql, name, sim, why)


def load_bank() -> dict:
    return yaml.safe_load(get_settings().paths.template_bank.read_text("utf-8"))


def load_catalog() -> list[tuple[str, str, str]]:
    """Read once at start: the only time B4 talks to the database."""
    with psycopg.connect(get_settings().records_dsn) as conn:
        return conn.execute("SELECT course_code, title_en, title_ar FROM courses").fetchall()


def check(answerer: TemplateAnswerer) -> int:
    """Every template runs for the sample students (with sample slot values), and no example
    is a near-copy of a dev (or test) question. Returns the number of problems."""
    from sqlibrarian.evaluation.db import act_as_student, sample_students

    s = get_settings()
    problems = 0
    sample_values = {"course": sql_literal("CS 201"), "term": LAST_TERM, "level": "2"}
    with psycopg.connect(s.records_dsn) as conn, conn.cursor() as cur:
        students = sample_students(cur)
        for t in answerer.templates:
            for title in ("title_en", "title_ar"):
                sql = t["sql"].format(**sample_values, title=title)
                for sid in students:
                    act_as_student(cur, sid)
                    cur.execute("SAVEPOINT t")
                    try:
                        cur.execute(sql)
                        cur.fetchall()
                    except psycopg.Error as e:
                        problems += 1
                        print(
                            f"FAILS  {t['name']} ({title}, student {sid}): {e.diag.message_primary}"
                        )
                        break
                    finally:
                        cur.execute("ROLLBACK TO SAVEPOINT t")
        conn.rollback()
    scored = [p for p in (s.paths.dev_questions, s.paths.test_questions) if p.exists()]
    questions = [q for p in scored for q in load_questions(p)]
    q_vectors = answerer.vectorizer.transform([_for_matching(q["question"]) for q in questions])
    sims = cosine_similarity(answerer.example_vectors, q_vectors)
    print(f"\n{len(answerer.templates)} templates, {len(answerer.example_texts)} examples; "
          "the 10 closest to a dev/test question (TF-IDF cosine):")  # fmt: skip
    closest = sims.max(axis=1)
    too_close = int((closest >= s.DECONTAMINATION_THRESHOLD).sum())
    for i in closest.argsort()[::-1][:10]:
        j = int(sims[i].argmax())
        flag = "  <-- rephrase" if sims[i, j] >= s.DECONTAMINATION_THRESHOLD else ""
        q = questions[j]
        print(f"  {sims[i, j]:.2f}  {answerer.example_texts[i][:45]:45}  ~ "
              f"{q['id']} {q['question'][:45]}{flag}")  # fmt: skip
    print(f"examples at or above {s.DECONTAMINATION_THRESHOLD}: {too_close}")
    problems += too_close
    print(f"\n{problems} problem(s)")
    return problems


def tune(answerer: TemplateAnswerer) -> None:
    """Hold out each example in turn: does it still find its own template, and at what
    similarity? A threshold below most right matches refuses little that it could answer."""
    right, wrong = [], []
    for k, owner in enumerate(answerer.example_owner):
        i, sim = answerer.closest(answerer.example_texts[k], skip_example=k)
        (right if i == owner else wrong).append(sim)
    right.sort()
    n = len(right) + len(wrong)
    print(f"held-out examples: {len(right)}/{n} find their own template "
          f"({100 * len(right) / n:.0f}%)")  # fmt: skip
    for pct in (5, 10, 20):
        cut = right[int(len(right) * pct / 100)]
        print(f"  {pct:>2}% of right matches are below similarity {cut:.2f}")
    if wrong:
        print(f"  wrong matches: median similarity {sorted(wrong)[len(wrong) // 2]:.2f}")
    print(f"current template_min_similarity = {answerer.min_similarity}")


def run(answerer: TemplateAnswerer, limit: int | None) -> None:
    es = eval_set()
    writer = PredictionWriter(RUN)
    for q in load_questions(es.questions_path, limit):
        if q["id"] in writer.done:
            continue
        with Timer() as t:
            a = answerer.answer(q["question"])
        writer.write({
            "id": q["id"], "raw": f"[{a.template} {a.similarity:.2f}] {a.sql}", "sql": a.sql,
            "seconds": t.seconds, "refused": bool(a.refused), "refused_reason": a.refused,
            "template": a.template, "similarity": round(a.similarity, 3), **guard_fields(a.sql, es),
        })  # fmt: skip
    writer.write_meta(Baseline.TEMPLATES, "none (templates)", es,
                      templates=len(answerer.templates),
                      min_similarity=answerer.min_similarity)  # fmt: skip


def main() -> None:
    configure_logging()
    p = argparse.ArgumentParser(description="B4: SQL templates, no language model.")
    p.add_argument("command", choices=["check", "tune", "run"])
    p.add_argument("--limit", type=int, help="first N questions only")
    args = p.parse_args()
    answerer = TemplateAnswerer(load_bank(), load_catalog())
    if args.command == "check":
        raise SystemExit(1 if check(answerer) else 0)
    if args.command == "tune":
        tune(answerer)
    else:
        run(answerer, args.limit)


if __name__ == "__main__":
    main()
