# src/sqlibrarian/api/schemas/errors.py
from pydantic import BaseModel


class ErrorDetail(BaseModel):
    field: str
    problem: str


class ErrorBody(BaseModel):
    code: str  # stable, for code: unauthorized, forbidden, not_found, validation_error, ...
    message: str  # one safe sentence, for people
    details: list[ErrorDetail] = []


class ErrorResponse(BaseModel):
    """Every error the API returns has this one shape."""

    error: ErrorBody


def documented(*codes: int) -> dict:
    """For a router's `responses`, so /docs shows the real error shape for these codes."""
    return {code: {"model": ErrorResponse} for code in codes}
