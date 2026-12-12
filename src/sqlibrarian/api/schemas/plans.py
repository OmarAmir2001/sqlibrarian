# src/sqlibrarian/api/schemas/plans.py
from pydantic import BaseModel

from sqlibrarian.core.enums import Decision, PlanStatus


class ReviewRequest(BaseModel):
    decision: Decision


class ReviewResponse(BaseModel):
    plan_id: int
    status: PlanStatus


class PendingPlanOut(BaseModel):
    plan_id: int
    student_id: int
    student_name: str
    courses: list[str]
    flags: list[dict]  # from the nightly plan checker: {"rule": ..., "details": ...}
