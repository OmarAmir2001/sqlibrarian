# db/seed.py
"""Fill records_db with fake TAs, students, enrollments, plans, warnings and excuses.

Everything here is invented. The only real inputs are the course catalog and rules
(02_catalog.sql) and a few counts from the institute: the share of students per level,
and (from an anonymised 2026-11-10 snapshot) how many students are weak, warned or
dismissed. No real name, student code or record is used.

Academic warnings follow the registration_policy rows: a fall or spring term ending
with cumulative GPA below warning_gpa gives a warning; enough warnings in a row or in
total make a student at risk, then dismissed (no more courses). Excused terms are skipped.

The same seed always produces the same data, so results can be compared across runs.
Running it again wipes the people tables and refills them; the catalog stays.

Run (records_db up, RECORDS_DB_URL in .env):
    uv run python db/seed.py

It also writes data/eval/plan_flags_expected.jsonl: the plans broken on purpose,
which the P6 plan checker must find exactly.
"""

import json
import random
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import psycopg

from sqlibrarian.core.config import get_settings
from sqlibrarian.core.enums import (
    AcademicStanding,
    Difficulty,
    EnrollmentStatus,
    ExcuseType,
    ImprovementOutcome,
    PlanRule,
    PlanSemester,
    PlanStatus,
    PolicyRule,
    Program,
    TermType,
)
from sqlibrarian.core.log import configure_logging, get_logger

log = get_logger(__name__)

SEED = 42
N_STUDENTS = 500
N_TAS = 10
LEVEL_SHARE = {1: 0.15, 2: 0.37, 3: 0.27, 4: 0.21}  # from the institute's 2025-26 counts
IS_SHARE = 0.20  # the real share is ~3.5%; raised so IS courses have data
LAGGING_SHARE = 0.20  # students who started a year earlier than their level suggests
PLAN_SHARE = 0.60  # students with a plan for next term
BROKEN_SHARE = 0.15  # plans that break a rule on purpose

# Added 2026-11-13. These draw from their own random stream, so the student ids and
# names (used for logins and tests) stay what they were.
EXTRA_SEED = SEED + 1
STRUGGLING_SHARE = 0.20  # weak students who collect warnings (institute: 20% below GPA 1.5)
STRUGGLING_ABILITY = (-18, 5)  # mean and spread of their ability (others: 0 and 7)
EXCUSE_SHARE = 0.11  # institute: 22 of 200 students have an excuse
EXCUSE_WEIGHTS = {ExcuseType.TERM_EXCUSE: 11, ExcuseType.YEAR_EXCUSE: 1, ExcuseType.SUSPENSION: 12}
IMPROVEMENT_SHARE = 0.06  # students at risk given an improvement plan (institute: ~1%)
OFF_SEMESTER_SHARE = 0.25  # other-semester courses also run in a term (institute: 11 of 48)
# Passed hours needed for levels 2, 3 and 4. The institute uses about 27 / 60 / 96, but its
# students also take summer terms; this calendar has none, so the steps are lower.
LEVEL_HOURS = (24, 50, 76)
MIDTERM_RECORDED_SHARE = 0.7  # current-term courses whose midterm mark is already recorded

CURRENT_TERM = 7  # fall 2026
PLAN_TERM = 8  # spring 2027
ELECTIVE_HOURS = 21
PLAN_TIME = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)

# First guess at course difficulty (Omar to adjust). Everything else is medium.
HARD = {
    "BS 101", "BS 102", "BS 103", "BS 201", "BS 203",
    "CS 201", "CS 203", "CS 301", "CS 306", "CS 309", "CS 403", "CS 419",
    "IS 301", "IS 303",
}  # fmt: skip
EASY_PREFIXES = ("H ",)
EASY = {"CS 101", "IS 105", "IS 207", "CS 104", "CS 413", "CS 498", "CS 499", "IS 498", "IS 499"}
MEAN_TOTAL = {Difficulty.EASY: 75, Difficulty.MEDIUM: 68, Difficulty.HARD: 60}
SPREAD = 12

# Bylaws article 20: a course retaken after failing is capped at B+ (1st retake),
# C+ (2nd) and D+ (later). Value = highest total mark kept.
RETAKE_CAP = {1: 87.0, 2: 75.0}
RETAKE_CAP_LATER = 63.0

# --- Names ---------------------------------------------------------------------------
# (Arabic, English spellings). Several spellings of one name are common on official
# documents, so a student's English name uses one of them at random.

MUSLIM_MALE = [
    ("محمد", ["Mohamed", "Muhammad", "Mohammed"]), ("أحمد", ["Ahmed", "Ahmad"]),
    ("محمود", ["Mahmoud", "Mahmud"]), ("مصطفى", ["Mostafa", "Mustafa", "Moustafa"]),
    ("عمر", ["Omar", "Omer"]), ("يوسف", ["Youssef", "Yousef", "Yusuf"]),
    ("علي", ["Ali", "Aly"]), ("حسن", ["Hassan", "Hasan"]), ("حسين", ["Hussein", "Hossein"]),
    ("إبراهيم", ["Ibrahim", "Ebrahim"]), ("خالد", ["Khaled", "Khalid"]),
    ("عبدالرحمن", ["Abdelrahman", "Abdulrahman", "Abd El-Rahman"]),
    ("عبدالله", ["Abdallah", "Abdullah"]), ("كريم", ["Karim", "Kareem"]),
    ("طارق", ["Tarek", "Tareq"]), ("هشام", ["Hesham", "Hisham"]), ("وليد", ["Walid", "Waleed"]),
    ("ياسر", ["Yasser", "Yasir"]), ("عمرو", ["Amr"]), ("زياد", ["Ziad", "Zeyad"]),
    ("مازن", ["Mazen"]), ("سيف", ["Seif", "Saif"]), ("أنس", ["Anas"]), ("بلال", ["Belal", "Bilal"]),
    ("حمزة", ["Hamza"]), ("شريف", ["Sherif", "Shereef"]), ("عادل", ["Adel"]),
    ("سامح", ["Sameh"]), ("أشرف", ["Ashraf"]), ("جمال", ["Gamal", "Jamal"]),
    ("سعيد", ["Said", "Saeed"]), ("صلاح", ["Salah"]), ("رضا", ["Reda", "Rida"]),
]  # fmt: skip
CHRISTIAN_MALE = [
    ("مينا", ["Mina", "Meena"]), ("أبانوب", ["Abanoub", "Abanob"]),
    ("كيرلس", ["Kirollos", "Kerolos", "Kyrillos"]), ("بيشوي", ["Bishoy", "Beshoy"]),
    ("جرجس", ["Girgis", "Gerges"]), ("مرقس", ["Morcos", "Marcos"]), ("بيتر", ["Peter"]),
    ("مايكل", ["Michael"]), ("بولس", ["Boules", "Paulis"]), ("فادي", ["Fady", "Fadi"]),
    ("رامي", ["Ramy", "Rami"]), ("مجدي", ["Magdy", "Magdi"]), ("عماد", ["Emad", "Imad"]),
    ("سامي", ["Samy", "Sami"]), ("نادر", ["Nader"]), ("هاني", ["Hany", "Hani"]),
]  # fmt: skip
MUSLIM_FEMALE = [
    ("فاطمة", ["Fatma", "Fatima"]), ("مريم", ["Mariam", "Maryam"]), ("نور", ["Nour", "Noor"]),
    ("سارة", ["Sara", "Sarah"]), ("هبة", ["Heba"]), ("آية", ["Aya", "Ayah"]),
    ("منة", ["Menna", "Mennah"]), ("ياسمين", ["Yasmine", "Yasmin"]), ("رنا", ["Rana"]),
    ("سلمى", ["Salma"]), ("ندى", ["Nada"]), ("دينا", ["Dina"]), ("شيماء", ["Shaimaa", "Shimaa"]),
    ("إسراء", ["Esraa", "Israa"]), ("رحمة", ["Rahma"]), ("حبيبة", ["Habiba"]),
    ("جنى", ["Jana", "Gana"]), ("خديجة", ["Khadija", "Khadiga"]), ("ملك", ["Malak"]),
]  # fmt: skip
CHRISTIAN_FEMALE = [
    ("مارينا", ["Marina"]), ("ماريان", ["Marian", "Mariane"]), ("مريم", ["Mariam", "Maryam"]),
    ("كاترين", ["Catherine", "Katrin"]), ("ميرنا", ["Mirna", "Merna"]), ("دميانة", ["Demiana"]),
    ("مونيكا", ["Monica"]), ("كريستين", ["Christine"]), ("ساندرا", ["Sandra"]), ("نور", ["Nour"]),
]  # fmt: skip
MUSLIM_FAMILY = [
    ("عبدالعزيز", ["Abdelaziz"]), ("السيد", ["El-Sayed", "Elsayed"]), ("منصور", ["Mansour"]),
    ("عثمان", ["Osman", "Othman"]), ("سليمان", ["Soliman", "Suleiman"]), ("فرج", ["Farag"]),
    ("عبدالحميد", ["Abdelhamid"]), ("رمضان", ["Ramadan"]), ("النجار", ["El-Naggar", "Elnaggar"]),
    ("الشريف", ["El-Sherif"]), ("حسانين", ["Hassanein"]), ("زكي", ["Zaki", "Zaky"]),
    ("شحاتة", ["Shehata"]), ("عوض", ["Awad"]), ("الشافعي", ["El-Shafei"]), ("بدوي", ["Badawy"]),
]  # fmt: skip
CHRISTIAN_FAMILY = [
    ("نصيف", ["Nassif"]), ("بطرس", ["Botros", "Boutros"]), ("حنا", ["Hanna"]),
    ("ميخائيل", ["Mikhail"]), ("غالي", ["Ghaly", "Ghali"]), ("تادرس", ["Tadros"]),
    ("عزيز", ["Aziz"]), ("لبيب", ["Labib"]), ("شنودة", ["Shenouda"]), ("فهمي", ["Fahmy"]),
]  # fmt: skip
CHRISTIAN_SHARE = 0.15


def fake_name(rng: random.Random, female: bool) -> tuple[str, str]:
    """Four-part Egyptian name (first, father, grandfather, family) in Arabic and English."""
    christian = rng.random() < CHRISTIAN_SHARE
    if christian:
        firsts, males, family = (
            CHRISTIAN_FEMALE if female else CHRISTIAN_MALE,
            CHRISTIAN_MALE,
            CHRISTIAN_FAMILY,
        )
    else:
        firsts, males, family = MUSLIM_FEMALE if female else MUSLIM_MALE, MUSLIM_MALE, MUSLIM_FAMILY
    parts = [rng.choice(firsts), rng.choice(males), rng.choice(males), rng.choice(family)]
    return " ".join(p[0] for p in parts), " ".join(rng.choice(p[1]) for p in parts)


# --- Catalog -------------------------------------------------------------------------


@dataclass
class Course:
    code: str
    hours: int
    level: int
    semester: str
    program: str
    required: bool
    min_passed_hours: int
    prereqs: set[str] = field(default_factory=set)
    open_now: bool = False  # offered in the current term
    graduates_only: bool = False  # current term: only for students near graduation
    extra_terms: set[int] = field(default_factory=set)  # past terms it also ran off-semester

    @property
    def difficulty(self) -> Difficulty:
        if self.code in HARD:
            return Difficulty.HARD
        if self.code in EASY or self.code.startswith(EASY_PREFIXES):
            return Difficulty.EASY
        return Difficulty.MEDIUM


def load_catalog(cur: psycopg.Cursor) -> tuple[dict[str, Course], list, list, dict]:
    cur.execute(
        "SELECT course_code, credit_hours, level, semester, program, is_required,"
        " min_passed_hours FROM courses"
    )
    courses = {r[0]: Course(*r) for r in cur.fetchall()}
    cur.execute(
        "SELECT course_code, graduates_only FROM course_offerings WHERE term_id = %s",
        (CURRENT_TERM,),
    )
    for code, graduates_only in cur.fetchall():
        courses[code].open_now = True
        courses[code].graduates_only = graduates_only
    cur.execute("SELECT course_code, required_course_code FROM prerequisites")
    for code, req in cur.fetchall():
        courses[code].prereqs.add(req)
    cur.execute("SELECT min_total, letter_grade, points FROM grading_scale ORDER BY min_total DESC")
    scale = [(float(m), letter, float(p)) for m, letter, p in cur.fetchall()]
    cur.execute(
        "SELECT gpa_from, gpa_to, max_credit_hours FROM credit_rules WHERE term_type = %s",
        (TermType.REGULAR,),
    )
    rules = [(float(a), float(b), h) for a, b, h in cur.fetchall()]
    cur.execute("SELECT rule_key, value FROM registration_policy")
    policy = {PolicyRule(k): float(v) for k, v in cur.fetchall()}
    return courses, scale, rules, policy


def letter_for(total: float, scale: list) -> tuple[str, float]:
    for min_total, letter, points in scale:
        if total >= min_total:
            return letter, points
    raise ValueError(total)


def term_semester(term: int) -> PlanSemester:
    """Term ids alternate: odd = fall (fall 2023 = 1), even = spring."""
    return PlanSemester.FALL if term % 2 else PlanSemester.SPRING


def academic_year(k: int) -> tuple[str, tuple[int, int]]:
    """The k-th academic year from fall 2023: its label and its (fall, spring) term ids."""
    return f"{2023 + k}/{2024 + k}", (2 * k + 1, 2 * k + 2)


def credit_limit(gpa: float | None, rules: list) -> int:
    """Article 14. gpa None = first term of a new student."""
    if gpa is None:
        return 21
    return next(h for lo, hi, h in rules if lo <= gpa < hi)


# --- Students ------------------------------------------------------------------------


@dataclass
class Student:
    student_id: int
    name_ar: str
    name_en: str
    program: str
    level: int
    entry_term: int
    lagging: bool
    ability: float
    advisor: int
    attempts: dict[str, list[dict]] = field(default_factory=dict)  # course -> rows
    gpa: float | None = None
    excused_terms: set[int] = field(default_factory=set)
    excuses: list[tuple[str, ExcuseType]] = field(default_factory=list)  # (year, type)
    consecutive_warnings: int = 0
    cumulative_warnings: int = 0
    dismissed: bool = False
    improvement: list[list] = field(default_factory=list)  # [start, evaluation, outcome]

    def passed(self) -> set[str]:
        return {
            c
            for c, rows in self.attempts.items()
            if any(r["status"] == EnrollmentStatus.PASSED for r in rows)
        }

    def passed_hours(self, courses: dict[str, Course]) -> int:
        return sum(courses[c].hours for c in self.passed())

    def standing(self, policy: dict) -> AcademicStanding:
        if self.dismissed:
            return AcademicStanding.DISMISSED
        if any(p[2] == ImprovementOutcome.IN_PROGRESS for p in self.improvement):
            return AcademicStanding.ON_PROBATION
        if (
            self.consecutive_warnings >= policy[PolicyRule.AT_RISK_CONSECUTIVE_WARNINGS]
            or self.cumulative_warnings >= policy[PolicyRule.AT_RISK_CUMULATIVE_WARNINGS]
            or (self.gpa is not None and self.gpa < policy[PolicyRule.WARNING_GPA])
        ):
            return AcademicStanding.AT_RISK
        if self.improvement:
            return AcademicStanding.IMPROVEMENT_PLAN_PREVIOUS
        return AcademicStanding.GOOD_STANDING

    def end_term(self, term: int, policy: dict, rng: random.Random) -> None:
        """Warnings, improvement plans and dismissal after a finished fall/spring term."""
        low = self.gpa is not None and self.gpa < policy[PolicyRule.WARNING_GPA]
        if low:
            self.consecutive_warnings += 1
            self.cumulative_warnings += 1
        else:
            self.consecutive_warnings = 0
        for plan in self.improvement:
            if plan[1] == term:
                plan[2] = ImprovementOutcome.FAILED if low else ImprovementOutcome.SUCCESS
        if (
            self.consecutive_warnings >= policy[PolicyRule.DISMISSAL_CONSECUTIVE_WARNINGS]
            or self.cumulative_warnings >= policy[PolicyRule.DISMISSAL_CUMULATIVE_WARNINGS]
        ):
            self.dismissed = True
        elif (
            not self.improvement
            and self.standing(policy) == AcademicStanding.AT_RISK
            and rng.random() < IMPROVEMENT_SHARE
        ):
            self.improvement.append([term + 1, term + 1, ImprovementOutcome.IN_PROGRESS])

    def recompute_gpa(self, courses: dict[str, Course]) -> None:
        """Latest graded attempt of each course counts (article 20)."""
        points = hours = 0.0
        for code, rows in self.attempts.items():
            graded = [r for r in rows if r["status"] in EnrollmentStatus.graded()]
            if graded:
                points += graded[-1]["grade_points"] * courses[code].hours
                hours += courses[code].hours
        self.gpa = round(points / hours, 2) if hours else None


def choose_courses(
    s: Student,
    courses: dict[str, Course],
    rules: list,
    term: int,
    rng: random.Random,
    done: set[str],
    in_progress: frozenset[str] = frozenset(),
) -> list[str]:
    """Pick a believable load: retakes first, then the study plan in level order,
    electives from year 3, within the credit limit for the current GPA.
    `done` = courses that count as passed for prerequisites."""
    year = (term - s.entry_term) // 2 + 1
    limit = credit_limit(s.gpa if s.attempts else None, rules)
    target = rng.choice([12, 15, 18]) if s.lagging else rng.choice([18, 18, 18, 21])
    target = min(target, limit)
    hours_done = sum(courses[c].hours for c in done)
    elective_hours = sum(courses[c].hours for c in done if not courses[c].required)

    failed_before = {c for c, rows in s.attempts.items() if c not in done}
    candidates = []
    for c in courses.values():
        if c.program not in (s.program, Program.BOTH) or c.code in done or c.code in in_progress:
            continue
        if not c.prereqs <= done or c.min_passed_hours > hours_done:
            continue
        if c.level > year + 1:
            continue
        if not c.required and (year < 3 or c.code.endswith(("310", "405"))):
            continue  # electives from year 3; "selected topics" have no fixed content
        if term == CURRENT_TERM:  # this term: only what is offered (real list)
            if not c.open_now or (c.graduates_only and hours_done < c_grad_hours(courses)):
                continue
        elif c.semester != term_semester(term) and term not in c.extra_terms:
            continue  # other terms: its study-plan semester, plus some extra runs
        candidates.append(c)
    rng.shuffle(candidates)
    candidates.sort(key=lambda c: (c.code not in failed_before, c.level, not c.required))

    picked, hours = [], 0
    for c in candidates:
        if hours + c.hours > target:
            continue
        if not c.required:
            if elective_hours >= ELECTIVE_HOURS:
                continue
            elective_hours += c.hours
        picked.append(c.code)
        hours += c.hours
    return picked


def c_grad_hours(courses: dict[str, Course]) -> int:
    """Passed hours that count as "near graduation" for graduates-only courses: the same
    threshold as graduation project 1."""
    return max(c.min_passed_hours for c in courses.values())


def grade(s: Student, course: Course, scale: list, rng: random.Random, attempt_no: int) -> dict:
    """One finished course: marks split by the bylaws' weights (20 + 20 + 60)."""
    r = rng.random()
    if r < 0.02:
        return {"status": EnrollmentStatus.WITHDRAWN}
    if r < 0.025:
        return {"status": EnrollmentStatus.INCOMPLETE}
    total = rng.gauss(MEAN_TOTAL[course.difficulty] + s.ability, SPREAD)
    total = round(min(100.0, max(5.0, total)), 1)
    share = total / 100
    midterm = round(min(20.0, max(0.0, rng.gauss(20 * share, 2))), 1)
    coursework = round(min(20.0, max(0.0, rng.gauss(20 * share + 1, 2))), 1)
    final = round(min(60.0, max(0.0, total - midterm - coursework)), 1)
    total = round(midterm + coursework + final, 1)

    retakes = attempt_no - 1  # earlier attempts of this course
    failed_before = retakes > 0 and any(
        r["status"] == EnrollmentStatus.FAILED for r in s.attempts.get(course.code, [])
    )
    kept = total
    if failed_before:
        kept = min(total, RETAKE_CAP.get(retakes, RETAKE_CAP_LATER))
    letter, points = letter_for(kept, scale)
    return {
        "midterm": midterm, "coursework": coursework, "final": final, "total": kept,
        "letter_grade": letter, "grade_points": points,
        "status": EnrollmentStatus.PASSED if letter != "F" else EnrollmentStatus.FAILED,
    }  # fmt: skip


def this_term_marks(s: Student, course: Course, rng: random.Random) -> dict:
    """A course in progress: midterms are over by November, so most have that mark."""
    row: dict = {"status": EnrollmentStatus.IN_PROGRESS}
    if rng.random() < MIDTERM_RECORDED_SHARE:
        share = (MEAN_TOTAL[course.difficulty] + s.ability) / 100
        row["midterm"] = round(min(20.0, max(0.0, rng.gauss(20 * share, 2.5))), 1)
    return row


def add_extras(students: list[Student], rng: random.Random) -> None:
    """Struggling students and excuses, from the second random stream."""
    for s in students:
        if rng.random() < STRUGGLING_SHARE:
            s.ability = rng.gauss(*STRUGGLING_ABILITY)
        years = []
        for k in range(CURRENT_TERM // 2):
            label, (fall, spring) = academic_year(k)
            if fall > s.entry_term:  # never the student's first term
                years.append((label, fall, spring))
        if years and rng.random() < EXCUSE_SHARE:
            label, fall, spring = rng.choice(years)
            kind = rng.choices(list(EXCUSE_WEIGHTS), list(EXCUSE_WEIGHTS.values()))[0]
            s.excuses.append((label, kind))
            s.excused_terms |= {spring} if kind is ExcuseType.TERM_EXCUSE else {fall, spring}


def level_from_hours(s: Student, hours: int) -> int:
    """Year of study, held back when too few hours are passed (as in the institute's data,
    where weak and dismissed students stay at level 1)."""
    return min(s.level, 1 + sum(hours >= h for h in LEVEL_HOURS))


def make_students(rng: random.Random) -> list[Student]:
    students, used_ids = [], set()
    levels = [lvl for lvl, share in LEVEL_SHARE.items() for _ in range(round(share * N_STUDENTS))]
    for i, level in enumerate(levels):
        # Normal start: fall of (2026 - level + 1). Term ids: fall 2023 = 1, fall 2024 = 3, ...
        entry_term = CURRENT_TERM - 2 * (level - 1)
        lagging = level < 4 and rng.random() < LAGGING_SHARE
        if lagging:
            entry_term -= 2
        entry_year = 2023 + (entry_term - 1) // 2
        while True:  # 6-digit code, first two digits = entry year, like the institute's
            sid = int(f"{entry_year % 100}{rng.randint(0, 9999):04d}")
            if sid not in used_ids:
                used_ids.add(sid)
                break
        name_ar, name_en = fake_name(rng, female=rng.random() < 0.4)
        students.append(
            Student(
                student_id=sid, name_ar=name_ar, name_en=name_en,
                program=Program.IS if rng.random() < IS_SHARE else Program.CS,
                level=level, entry_term=entry_term, lagging=lagging,
                ability=rng.gauss(-4 if lagging else 0, 7),
                advisor=1 + i % N_TAS,
            )
        )  # fmt: skip
    return students


def simulate(
    s: Student, courses, scale, rules, policy, rng, extra_rng
) -> tuple[list[tuple], list[str]]:
    """Walk from the student's first term to now. Returns finished enrollment rows
    and the courses in progress this term (none once dismissed)."""
    rows = []
    for term in range(s.entry_term, CURRENT_TERM):
        if term in s.excused_terms:
            continue
        picked = choose_courses(s, courses, rules, term, rng, s.passed())
        for code in picked:
            attempt_no = len(s.attempts.get(code, [])) + 1
            g = grade(s, courses[code], scale, rng, attempt_no)
            s.attempts.setdefault(code, []).append(g)
            rows.append((s.student_id, code, term, g))
        s.recompute_gpa(courses)
        if picked:
            s.end_term(term, policy, extra_rng)
        if s.dismissed:
            return rows, []
    current = choose_courses(s, courses, rules, CURRENT_TERM, rng, s.passed())
    return rows, current


def make_plan(s, current, courses, rules, rng) -> tuple[list[str], str | None, str]:
    """Next-term plan. In-progress courses count as passed for prerequisites.
    Returns (courses, broken rule or None, details)."""
    done = s.passed() | set(current)
    picked = choose_courses(s, courses, rules, PLAN_TERM, rng, done)
    if not picked or rng.random() >= BROKEN_SHARE:
        return picked, None, ""
    limit = credit_limit(s.gpa, rules)
    hours = sum(courses[c].hours for c in picked)
    in_program = [c for c in courses.values() if c.program in (s.program, Program.BOTH)]
    kind = rng.choice(list(PlanRule))
    if kind is PlanRule.MISSING_PREREQUISITE:
        options = [
            c for c in in_program if c.code not in done | set(picked) and not c.prereqs <= done
        ]
        if options:
            c = rng.choice(options)
            missing = sorted(c.prereqs - done)
            return picked + [c.code], kind, f"{c.code} needs {', '.join(missing)}"
    if kind is PlanRule.ALREADY_PASSED and s.passed():
        c = rng.choice(sorted(s.passed()))
        return picked + [c], kind, f"{c} was already passed"
    # over the limit: add eligible-looking courses until hours exceed the GPA limit
    extra = [c for c in in_program if c.code not in done and c.code not in picked
             and c.prereqs <= done and c.min_passed_hours <= s.passed_hours(courses)]  # fmt: skip
    rng.shuffle(extra)
    for c in extra:
        if hours > limit:
            break
        picked.append(c.code)
        hours += c.hours
    if hours > limit:
        gpa = s.gpa if s.gpa is not None else "none yet (new student)"
        return (
            picked,
            PlanRule.OVER_CREDIT_LIMIT,
            f"{hours} credit hours, limit {limit} for GPA {gpa}",
        )
    return picked, None, ""


# --- Database ------------------------------------------------------------------------


def main() -> None:
    configure_logging()
    rng = random.Random(SEED)
    extra_rng = random.Random(EXTRA_SEED)
    expected = []
    with psycopg.connect(get_settings().records_dsn) as conn, conn.cursor() as cur:
        courses, scale, rules, policy = load_catalog(cur)
        for term in range(1, PLAN_TERM + 1):
            for c in courses.values():
                if term != CURRENT_TERM and c.semester != term_semester(term):
                    if extra_rng.random() < OFF_SEMESTER_SHARE:
                        c.extra_terms.add(term)
        cur.execute(
            "TRUNCATE plan_courses, plans, excuses, improvement_plans, enrollments, students, tas"
            " RESTART IDENTITY"
        )
        cur.execute("DELETE FROM course_offerings WHERE term_id <> %s", (CURRENT_TERM,))

        tas = []
        for ta_id in range(1, N_TAS + 1):
            name_ar, _ = fake_name(rng, female=rng.random() < 0.5)
            tas.append((ta_id, " ".join(name_ar.split()[:2] + name_ar.split()[-1:])))
        cur.executemany("INSERT INTO tas (ta_id, name) VALUES (%s, %s)", tas)

        students = make_students(rng)
        add_extras(students, extra_rng)
        enrollment_rows, plans, now_hours = [], [], {}
        for s in students:
            rows, current = simulate(s, courses, scale, rules, policy, rng, extra_rng)
            enrollment_rows += rows
            enrollment_rows += [
                (s.student_id, c, CURRENT_TERM, this_term_marks(s, courses[c], extra_rng))
                for c in current
            ]
            now_hours[s.student_id] = sum(courses[c].hours for c in current)
            if not s.dismissed and rng.random() < PLAN_SHARE:
                picked, rule, details = make_plan(s, current, courses, rules, rng)
                if picked:
                    plans.append((s, picked, rule, details))

        near = policy[PolicyRule.GRADUATION_HOURS] - credit_limit(4.0, rules)
        student_rows = []
        for s in students:
            hours = s.passed_hours(courses)
            student_rows.append((
                s.student_id, s.name_ar, s.name_en, s.program, level_from_hours(s, hours), s.gpa,
                hours, s.standing(policy), s.consecutive_warnings, s.cumulative_warnings,
                hours + now_hours[s.student_id] >= near, s.advisor,
            ))  # fmt: skip
        cur.executemany(
            "INSERT INTO students (student_id, name_ar, name_en, program, level, cumulative_gpa,"
            " completed_credit_hours, academic_standing, consecutive_warnings,"
            " cumulative_warnings, graduation_candidate, advisor_ta_id)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            student_rows,
        )
        cur.executemany(
            "INSERT INTO excuses (student_id, academic_year, excuse_type) VALUES (%s, %s, %s)",
            [(s.student_id, year, kind) for s in students for year, kind in s.excuses],
        )
        cur.executemany(
            "INSERT INTO improvement_plans (student_id, start_term_id, evaluation_term_id,"
            " outcome) VALUES (%s, %s, %s, %s)",
            [(s.student_id, *plan) for s in students for plan in s.improvement],
        )
        cols = ["midterm", "coursework", "final", "total", "letter_grade", "grade_points"]
        cur.executemany(
            "INSERT INTO enrollments (student_id, course_code, term_id, midterm, coursework,"
            " final, total, letter_grade, grade_points, status)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            [(sid, code, term, *(g.get(c) for c in cols), g["status"])
             for sid, code, term, g in enrollment_rows],
        )  # fmt: skip
        cur.executemany(  # past terms offered what somebody took
            "INSERT INTO course_offerings (term_id, course_code) VALUES (%s, %s)",
            sorted({(term, code) for _, code, term, _ in enrollment_rows if term != CURRENT_TERM}),
        )

        for s, picked, rule, details in plans:
            created = PLAN_TIME + timedelta(hours=rng.randint(0, 96))
            status = PlanStatus.PENDING
            if rule is None:
                status = rng.choices(list(PlanStatus), [6, 3, 1])[0]
            reviewed = (
                (s.advisor, created + timedelta(days=1))
                if status != PlanStatus.PENDING
                else (None, None)
            )
            cur.execute(
                "INSERT INTO plans (student_id, term_id, created_at, status, reviewed_by,"
                " reviewed_at) VALUES (%s, %s, %s, %s, %s, %s) RETURNING plan_id",
                (s.student_id, PLAN_TERM, created, status, *reviewed),
            )
            plan_id = cur.fetchone()[0]
            cur.executemany(
                "INSERT INTO plan_courses (plan_id, course_code) VALUES (%s, %s)",
                [(plan_id, c) for c in picked],
            )
            if rule:
                expected.append({"plan_id": plan_id, "student_id": s.student_id,
                                 "rule": rule, "details": details})  # fmt: skip

    out = get_settings().paths.plan_flags_expected
    out.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in expected), "utf-8")
    standings = {}
    for s in students:
        standings[s.standing(policy)] = standings.get(s.standing(policy), 0) + 1
    log.info(
        "seed.done", tas=len(tas), students=len(students), enrollments=len(enrollment_rows),
        plans=len(plans), broken_plans=len(expected), expected_flags=str(out),
        excuses=sum(len(s.excuses) for s in students),
        improvement_plans=sum(len(s.improvement) for s in students),
        standing={str(k): v for k, v in sorted(standings.items())},
    )  # fmt: skip


if __name__ == "__main__":
    main()
