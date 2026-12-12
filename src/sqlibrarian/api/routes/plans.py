# src/sqlibrarian/api/routes/plans.py
from dataclasses import asdict

from fastapi import APIRouter

from sqlibrarian.api.dependencies import CurrentUser, PlanReviewServiceDep
from sqlibrarian.api.schemas.errors import documented
from sqlibrarian.api.schemas.plans import PendingPlanOut, ReviewRequest, ReviewResponse

router = APIRouter(prefix="/plans", tags=["plans (TA)"], responses=documented(401, 403, 422))


@router.get("/pending")
async def pending(identity: CurrentUser, service: PlanReviewServiceDep) -> list[PendingPlanOut]:
    """The TA's advisees' pending plans, with the nightly checker's flags (UC3)."""
    return [PendingPlanOut(**asdict(p)) for p in await service.pending(identity)]


@router.post("/{plan_id}/review", responses=documented(404, 409))
async def review(
    plan_id: int, body: ReviewRequest, identity: CurrentUser, service: PlanReviewServiceDep
) -> ReviewResponse:
    """Approve or reject one pending plan of an advisee (UC4: the only write)."""
    status = await service.review(identity, plan_id, body.decision)
    return ReviewResponse(plan_id=plan_id, status=status)
