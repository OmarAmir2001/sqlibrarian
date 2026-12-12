# src/sqlibrarian/core/errors.py
"""Problems we expect and can explain to the caller in one safe sentence.

Services raise these; the API turns each one into the same error shape
(api/errors.py): {"error": {"code": ..., "message": ..., "details": [...]}}.
The message never contains a student's data, a query's rows or a secret.
"""


class AppError(Exception):
    """A problem we expect and can explain to the caller in one safe sentence."""

    code = "app_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class UnauthorizedError(AppError):
    """No login, a wrong password, or a token that is invalid or expired."""

    code = "unauthorized"


class ForbiddenError(AppError):
    """Logged in, but this role may not do this (a student reviewing plans)."""

    code = "forbidden"


class NotFoundError(AppError):
    """The thing asked for does not exist, or is not the caller's (same answer for both)."""

    code = "not_found"


class ConflictError(AppError):
    """The request clashes with the current state, like a plan that was already reviewed."""

    code = "conflict"


class UnavailableError(AppError):
    """Something we depend on is not answering: the model server or a database."""

    code = "unavailable"


class QueryError(AppError):
    """The database rejected a generated query. Its message may go back to the model once
    (the one retry); it is never shown with any row."""

    code = "query_failed"
