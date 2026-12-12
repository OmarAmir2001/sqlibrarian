# src/sqlibrarian/api/routes/auth.py
from fastapi import APIRouter

from sqlibrarian.api.dependencies import AuthServiceDep
from sqlibrarian.api.schemas.auth import LoginRequest, TokenResponse
from sqlibrarian.api.schemas.errors import documented
from sqlibrarian.core.config import get_settings
from sqlibrarian.services.identity import create_token

router = APIRouter(prefix="/auth", tags=["auth"], responses=documented(401, 422))


@router.post("/login")
async def login(body: LoginRequest, auth: AuthServiceDep) -> TokenResponse:
    """Username and password in, a token out. The same 401 for an unknown user and a
    wrong password."""
    identity = await auth.login(body.username, body.password)
    return TokenResponse(
        access_token=create_token(identity),
        role=identity.role,
        expires_in_minutes=get_settings().JWT_TTL_MINUTES,
    )
