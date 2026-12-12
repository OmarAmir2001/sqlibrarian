# src/sqlibrarian/repositories/plans.py
"""Study plans in records_db, always with app.ta_id set: row-level security shows a TA
only their own advisees' plans, for reading (sqlib_reader) and for the one write
(sqlib_approver, which may change only status, reviewed_by and reviewed_at)."""

from dataclasses import dataclass

from psycopg_pool import AsyncConnectionPool

from sqlibrarian.core.enums import PlanStatus


@dataclass(frozen=True)
class PendingRow:
    plan_id: int
    student_id: int
    student_name: str
    courses: list[str]


class PlanRepository:
    def __init__(self, reader: AsyncConnectionPool, approver: AsyncConnectionPool) -> None:
        self.reader = reader
        self.approver = approver

    async def pending(self, ta_id: int) -> list[PendingRow]:
        async with self.reader.connection() as conn, conn.transaction():
            await conn.execute("SELECT set_config('app.ta_id', %s, true)", (str(ta_id),))
            cur = await conn.execute(
                "SELECT p.plan_id, p.student_id, s.name_en, array_agg(pc.course_code ORDER BY 1)"
                " FROM plans p JOIN students s USING (student_id)"
                " JOIN plan_courses pc USING (plan_id)"
                " WHERE p.status = %s GROUP BY p.plan_id, p.student_id, s.name_en"
                " ORDER BY p.plan_id",
                (PlanStatus.PENDING,),
            )
            rows = await cur.fetchall()
        return [PendingRow(r[0], r[1], r[2], list(r[3])) for r in rows]

    async def decide(self, ta_id: int, plan_id: int, status: PlanStatus) -> str | None:
        """The one write: a pending plan becomes approved or rejected, by this TA.
        Returns None when it changed; otherwise the status the TA can see ("" when the
        plan is not visible to them: not their advisee, or no such plan)."""
        async with self.approver.connection() as conn, conn.transaction():
            await conn.execute("SELECT set_config('app.ta_id', %s, true)", (str(ta_id),))
            cur = await conn.execute(
                "UPDATE plans SET status = %s, reviewed_by = %s, reviewed_at = now()"
                " WHERE plan_id = %s AND status = %s RETURNING plan_id",
                (status, ta_id, plan_id, PlanStatus.PENDING),
            )
            if await cur.fetchone() is not None:
                return None
            visible = await conn.execute("SELECT status FROM plans WHERE plan_id = %s", (plan_id,))
            row = await visible.fetchone()
        return row[0] if row else ""
