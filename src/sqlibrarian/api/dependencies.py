# src/sqlibrarian/api/dependencies.py
"""What each route gets handed: the logged-in user and the services, built per request
around the connection pools opened once at startup (api/main.py)."""

from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from sqlibrarian.core.errors import UnauthorizedError
from sqlibrarian.repositories.app_records import AuditRepository, PlanFlagRepository
from sqlibrarian.repositories.plans import PlanRepository
from sqlibrarian.repositories.users import UserRepository
from sqlibrarian.services.ask import AskService
from sqlibrarian.services.identity import AuthService, Identity, decode_token
from sqlibrarian.services.plan_review import PlanReviewService

_bearer = HTTPBearer(auto_error=False)


def current_identity(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> Identity:
    """The logged-in user, from the Bearer token, or UnauthorizedError (401)."""
    if credentials is None:
        raise UnauthorizedError("log in first")
    return decode_token(credentials.credentials)


def get_auth_service(request: Request) -> AuthService:
    return AuthService(UserRepository(request.app.state.app_pool))


def get_ask_service(request: Request) -> AskService:
    # One service for the whole app: the model client and the pools are shared
    return request.app.state.ask_service


def get_plan_review_service(request: Request) -> PlanReviewService:
    state = request.app.state
    return PlanReviewService(
        PlanRepository(state.reader_pool, state.approver_pool),
        PlanFlagRepository(state.app_pool),
        AuditRepository(state.app_pool),
    )


# Short names for "give me this object" in a route's parameters
CurrentUser = Annotated[Identity, Depends(current_identity)]
AuthServiceDep = Annotated[AuthService, Depends(get_auth_service)]
AskServiceDep = Annotated[AskService, Depends(get_ask_service)]
PlanReviewServiceDep = Annotated[PlanReviewService, Depends(get_plan_review_service)]
