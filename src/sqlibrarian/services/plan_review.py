# src/sqlibrarian/services/plan_review.py
"""TA review of study plans (UC3 view, UC4 write: the only write in the system).

The write is one fixed, parameterised UPDATE (the model never writes SQL here), run as
sqlib_approver, which may change only plans.status / reviewed_by / reviewed_at, and
only for the TA's own advisees (row-level security), and only as that TA
(WITH CHECK reviewed_by = app.ta_id). Every decision is written to audit_log.
"""

from dataclasses import dataclass

from sqlibrarian.core.enums import Decision, PlanStatus, Role
from sqlibrarian.core.errors import ConflictError, ForbiddenError, NotFoundError
from sqlibrarian.repositories.app_records import AuditRepository, PlanFlagRepository
from sqlibrarian.repositories.plans import PlanRepository
from sqlibrarian.services.identity import Identity

STATUS_FOR = {Decision.APPROVE: PlanStatus.APPROVED, Decision.REJECT: PlanStatus.REJECTED}


@dataclass(frozen=True)
class PendingPlan:
    plan_id: int
    student_id: int
    student_name: str
    courses: list[str]
    flags: list[dict]


class PlanReviewService:
    def __init__(
        self, plans: PlanRepository, flags: PlanFlagRepository, audit: AuditRepository
    ) -> None:
        self.plans = plans
        self.flags = flags
        self.audit = audit

    @staticmethod
    def _ta_id(identity: Identity) -> int:
        if identity.role is not Role.TA or identity.ta_id is None:
            raise ForbiddenError("only teaching assistants review plans")
        return identity.ta_id

    async def pending(self, identity: Identity) -> list[PendingPlan]:
        rows = await self.plans.pending(self._ta_id(identity))
        flags = await self.flags.for_plans([r.plan_id for r in rows])
        return [
            PendingPlan(
                r.plan_id, r.student_id, r.student_name, r.courses, flags.get(r.plan_id, [])
            )
            for r in rows
        ]

    async def review(self, identity: Identity, plan_id: int, decision: Decision) -> PlanStatus:
        ta_id = self._ta_id(identity)
        status = STATUS_FOR[decision]
        current = await self.plans.decide(ta_id, plan_id, status)
        if current == "":  # not this TA's advisee (row-level security) or no such plan
            raise NotFoundError("no such plan among your advisees")
        if current is not None:
            raise ConflictError(f"the plan was already {current}")
        await self.audit.add(identity.user_id, decision, f"plan:{plan_id}", {"ta_id": ta_id})
        return status
