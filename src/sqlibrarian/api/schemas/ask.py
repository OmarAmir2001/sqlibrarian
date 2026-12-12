# src/sqlibrarian/api/schemas/ask.py
from pydantic import BaseModel, Field, field_validator

from sqlibrarian.core.config import get_settings
from sqlibrarian.core.enums import AskOutcome


class AskRequest(BaseModel):
    question: str = Field(min_length=1, examples=["What's my GPA?", "انا جبت كام في Calculus؟"])

    @field_validator("question")
    @classmethod
    def not_too_long(cls, value: str) -> str:
        value = value.strip()
        limit = get_settings().QUESTION_MAX_CHARS
        if not value:
            raise ValueError("the question is empty")
        if len(value) > limit:
            raise ValueError(f"the question is longer than {limit} characters")
        return value


class AskResponse(BaseModel):
    answer: str  # the bilingual template sentence
    sql: str | None  # the query that ran (shown to the user), None if nothing ran
    columns: list[str] = []
    rows: list[list] = []
    outcome: AskOutcome
    timings_ms: dict[str, int] = {}
