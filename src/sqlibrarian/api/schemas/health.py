# src/sqlibrarian/api/schemas/health.py
from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    records_db: str  # "ok" or "down: <error type>"
    app_db: str
