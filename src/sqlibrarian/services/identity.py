# src/sqlibrarian/services/identity.py
"""Login and the identity behind every request (JWT).

The token carries who the user is (student_id or ta_id); the records repository turns
that into row-level security settings. The model never sees it.
"""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import bcrypt
import jwt

from sqlibrarian.core.config import get_settings
from sqlibrarian.core.enums import Role
from sqlibrarian.core.errors import UnauthorizedError
from sqlibrarian.repositories.users import UserRepository

ALGORITHM = "HS256"


@dataclass(frozen=True)
class Identity:
    user_id: int
    role: Role
    student_id: int | None = None
    ta_id: int | None = None


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode(), password_hash.encode())
    except ValueError:  # not a bcrypt hash
        return False


def create_token(identity: Identity) -> str:
    s = get_settings()
    claims = {
        "sub": str(identity.user_id),
        "role": identity.role,
        "student_id": identity.student_id,
        "ta_id": identity.ta_id,
        "exp": datetime.now(UTC) + timedelta(minutes=s.JWT_TTL_MINUTES),
    }
    return jwt.encode(claims, s.require("JWT_SECRET"), algorithm=ALGORITHM)


def decode_token(token: str) -> Identity:
    """The identity in a token, or UnauthorizedError (bad signature, expired, garbled)."""
    try:
        claims = jwt.decode(token, get_settings().require("JWT_SECRET"), algorithms=[ALGORITHM])
    except jwt.PyJWTError as e:
        raise UnauthorizedError("invalid or expired token") from e
    return Identity(
        user_id=int(claims["sub"]),
        role=Role(claims["role"]),
        student_id=claims.get("student_id"),
        ta_id=claims.get("ta_id"),
    )


class AuthService:
    def __init__(self, users: UserRepository) -> None:
        self.users = users

    async def login(self, username: str, password: str) -> Identity:
        """The user, or UnauthorizedError: the same error for an unknown user and a wrong
        password, so nobody can find out which usernames exist."""
        user = await self.users.by_username(username)
        if user is None or not verify_password(password, user.password_hash):
            raise UnauthorizedError("wrong username or password")
        return Identity(user.user_id, Role(user.role), user.student_id, user.ta_id)
