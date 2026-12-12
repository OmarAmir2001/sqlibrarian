# src/sqlibrarian/api/errors.py
"""One error shape for every endpoint: {"error": {"code", "message", "details"}}."""

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from sqlibrarian.core.errors import (
    AppError,
    ConflictError,
    ForbiddenError,
    NotFoundError,
    UnauthorizedError,
    UnavailableError,
)
from sqlibrarian.core.log import get_logger

log = get_logger(__name__)

# Which HTTP status code each kind of app error becomes
STATUS_FOR = {
    UnauthorizedError: status.HTTP_401_UNAUTHORIZED,
    ForbiddenError: status.HTTP_403_FORBIDDEN,
    NotFoundError: status.HTTP_404_NOT_FOUND,
    ConflictError: status.HTTP_409_CONFLICT,
    UnavailableError: status.HTTP_503_SERVICE_UNAVAILABLE,
}


def error_response(
    status_code: int, code: str, message: str, details: list | None = None
) -> JSONResponse:
    """Build the one error shape every endpoint uses."""
    body = {"error": {"code": code, "message": message, "details": details or []}}
    headers = {"WWW-Authenticate": "Bearer"} if status_code == 401 else None
    return JSONResponse(status_code=status_code, content=body, headers=headers)


async def app_error_handler(request: Request, error: AppError) -> JSONResponse:
    status_code = next((s for kind, s in STATUS_FOR.items() if isinstance(error, kind)), 400)
    return error_response(status_code, error.code, error.message)


async def validation_error_handler(request: Request, error: RequestValidationError) -> JSONResponse:
    # Name the field and the problem, but never echo the value: it may be a password
    details = [
        {"field": ".".join(str(part) for part in problem["loc"][1:]), "problem": problem["msg"]}
        for problem in error.errors()
    ]
    return error_response(
        status.HTTP_422_UNPROCESSABLE_CONTENT, "validation_error",
        "Some fields are missing or invalid.", details,
    )  # fmt: skip


async def http_error_handler(request: Request, error: StarletteHTTPException) -> JSONResponse:
    # Errors FastAPI raises itself, like a URL that doesn't exist (404) or a wrong method (405)
    return error_response(error.status_code, "http_error", str(error.detail))


async def unexpected_error_handler(request: Request, error: Exception) -> JSONResponse:
    log.exception("api.unexpected_error", method=request.method, path=request.url.path)
    return error_response(
        status.HTTP_500_INTERNAL_SERVER_ERROR, "internal_error",
        "Something went wrong on our side. Please try again.",
    )  # fmt: skip


def add_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(AppError, app_error_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(StarletteHTTPException, http_error_handler)
    app.add_exception_handler(Exception, unexpected_error_handler)
