# src/sqlibrarian/api/routes/health.py
from fastapi import APIRouter, Request

from sqlibrarian.api.schemas.health import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health")
async def health(request: Request) -> HealthResponse:
    """Is the API up, and can it reach both databases? Reports, never crashes."""
    service = request.app.state.ask_service
    checks = {}
    for name, ping in (("records_db", service.records.ping), ("app_db", service.query_log.ping)):
        try:
            await ping()
            checks[name] = "ok"
        except Exception as e:  # health must report, never crash
            checks[name] = f"down: {type(e).__name__}"
    status = "ok" if all(v == "ok" for v in checks.values()) else "degraded"
    return HealthResponse(status=status, **checks)
