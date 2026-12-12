# src/sqlibrarian/repositories/app_records.py
"""app_db tables the plan review reads and writes: the checker's flags and the audit log."""

from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool


class PlanFlagRepository:
    def __init__(self, pool: AsyncConnectionPool) -> None:
        self.pool = pool

    async def for_plans(self, plan_ids: list[int]) -> dict[int, list[dict]]:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "SELECT plan_id, rule, details FROM plan_flags WHERE plan_id = ANY(%s)",
                (plan_ids,),
            )
            rows = await cur.fetchall()
        by_plan: dict[int, list[dict]] = {}
        for plan_id, rule, details in rows:
            by_plan.setdefault(plan_id, []).append({"rule": rule, "details": details})
        return by_plan


class AuditRepository:
    def __init__(self, pool: AsyncConnectionPool) -> None:
        self.pool = pool

    async def add(self, user_id: int, action: str, target: str, details: dict) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                "INSERT INTO audit_log (user_id, action, target, details) VALUES (%s, %s, %s, %s)",
                (user_id, action, target, Jsonb(details)),
            )
