# src/sqlibrarian/repositories/users.py
from dataclasses import dataclass

from psycopg_pool import AsyncConnectionPool


@dataclass(frozen=True)
class UserRow:
    user_id: int
    password_hash: str
    role: str
    student_id: int | None
    ta_id: int | None


class UserRepository:
    """app_db.users: who may log in, and as whom."""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self.pool = pool

    async def by_username(self, username: str) -> UserRow | None:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "SELECT user_id, password_hash, role, student_id, ta_id FROM users"
                " WHERE username = %s",
                (username,),
            )
            row = await cur.fetchone()
        return UserRow(*row) if row else None
