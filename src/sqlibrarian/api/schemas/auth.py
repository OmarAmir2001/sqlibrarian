# src/sqlibrarian/api/schemas/auth.py
from pydantic import BaseModel, Field

from sqlibrarian.core.enums import Role


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64, examples=["student252001"])
    password: str = Field(min_length=1, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: Role
    expires_in_minutes: int
