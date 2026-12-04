"""Exception handlers: every failure leaves the service as {"error": {code, message, details}}."""

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from rag_harness_service.core.exceptions import ServiceError
from rag_harness_service.core.text import UnstorableTextError
from rag_harness_service.schemas.common import ErrorBody, ErrorResponse

logger = logging.getLogger(__name__)

VALIDATION_ERROR_CODE = "VALIDATION_ERROR"
INTERNAL_ERROR_MESSAGE = "internal server error"


def error_response(
    status_code: int,
    code: str,
    message: str,
    *,
    details: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body = ErrorResponse(error=ErrorBody(code=code, message=message, details=details or {}))
    return JSONResponse(
        status_code=status_code, content=body.model_dump(mode="json"), headers=headers
    )


def _service_error_handler(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ServiceError)
    headers = {"WWW-Authenticate": "Bearer"} if exc.http_status == 401 else None
    return error_response(
        exc.http_status, exc.code, exc.message, details=exc.details, headers=headers
    )


def _validation_error_handler(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    # Only location, message and type: the raw input and ctx may echo caller data or hold
    # non-serialisable exception objects.
    problems = [
        {"loc": [str(part) for part in err["loc"]], "msg": err["msg"], "type": err["type"]}
        for err in exc.errors()
    ]
    return error_response(
        422, VALIDATION_ERROR_CODE, "request validation failed", details={"errors": problems}
    )


def _unstorable_text_handler(_: Request, exc: Exception) -> JSONResponse:
    """Backstop: request schemas reject NUL first, so this is only reached by a value no schema
    covers. It is still the caller's input that cannot be stored, never a server fault."""
    assert isinstance(exc, UnstorableTextError)
    return error_response(
        422, VALIDATION_ERROR_CODE, "request contains a character that cannot be stored (U+0000)"
    )


def _http_error_handler(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StarletteHTTPException)
    return error_response(
        exc.status_code,
        f"HTTP_{exc.status_code}",
        str(exc.detail),
        headers=dict(exc.headers) if exc.headers else None,
    )


def _unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    return error_response(500, "INTERNAL_ERROR", INTERNAL_ERROR_MESSAGE)


def install_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ServiceError, _service_error_handler)
    app.add_exception_handler(RequestValidationError, _validation_error_handler)
    app.add_exception_handler(UnstorableTextError, _unstorable_text_handler)
    app.add_exception_handler(StarletteHTTPException, _http_error_handler)
    app.add_exception_handler(Exception, _unhandled_error_handler)
