"""Classifies a model-call failure for the log line; control flow never reads message text."""

import logging
import re
from typing import Any

from rag_harness_service.core.exceptions import UpstreamModelError
from rag_harness_service.core.telemetry import count_gateway_error

CALL_ID_HEADER = "x-litellm-call-id"

KIND_UNREACHABLE = "unreachable"
KIND_TIMEOUT = "timeout"
KIND_REJECTED = "rejected"
KIND_THROTTLED = "throttled"
KIND_SERVER = "server"
KIND_MALFORMED = "malformed"
KIND_UNKNOWN = "unknown"
KINDS = frozenset(
    {
        KIND_UNREACHABLE,
        KIND_TIMEOUT,
        KIND_REJECTED,
        KIND_THROTTLED,
        KIND_SERVER,
        KIND_MALFORMED,
        KIND_UNKNOWN,
    }
)

_logger = logging.getLogger(__name__)

_SAFE_VALUE = re.compile(r"[^A-Za-z0-9._:/-]")
_MAX_VALUE_LENGTH = 128


def _clean(value: Any) -> str | None:
    """Values reach logs, so only a short, restricted charset passes."""
    if not isinstance(value, str | int) or isinstance(value, bool) or value == "":
        return None
    return _SAFE_VALUE.sub("_", str(value))[:_MAX_VALUE_LENGTH]


def _status_of(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status if isinstance(status, int) and not isinstance(status, bool) else None


def _gateway_error_type(body: Any) -> str | None:
    if isinstance(body, dict):
        error = body.get("error", body)
        if isinstance(error, dict):
            return _clean(error.get("type"))
    return None


def _call_id(exc: BaseException) -> str | None:
    try:
        headers = getattr(getattr(exc, "response", None), "headers", None)
        if headers is None:
            return None
        return _clean(headers.get(CALL_ID_HEADER))
    except Exception:  # a hand-built or odd headers object must not break error logging
        return None


def _kind_without_status(exc: BaseException) -> str:
    names = [cls.__name__.lower() for cls in type(exc).__mro__]
    if any("timeout" in name for name in names):
        return KIND_TIMEOUT
    if any("connect" in name for name in names) or isinstance(exc, ConnectionError):
        return KIND_UNREACHABLE
    return KIND_UNKNOWN


def _kind_for_status(status: int) -> str:
    if status == 429:
        return KIND_THROTTLED
    if status == 408:
        return KIND_TIMEOUT
    if status >= 500:
        return KIND_SERVER
    if 400 <= status < 500:
        return KIND_REJECTED
    return KIND_MALFORMED  # a 2xx or 3xx that still raised: the body or shape was wrong


def _explicit_kind(exc: BaseException) -> str | None:
    """A kind the raiser stated itself (the embedding tollgate raises kind=malformed in `details`).
    It wins over inference; an unrecognised value is ignored."""
    try:
        details = getattr(exc, "details", None)
        kind = details.get("kind") if isinstance(details, dict) else None
        if kind is None:
            kind = getattr(exc, "kind", None)
    except Exception:  # a hostile attribute must not break error logging
        return None
    return kind if isinstance(kind, str) and kind in KINDS else None


def describe_upstream_error(exc: BaseException) -> dict[str, Any]:
    """Returns {kind, status, gateway_error_type, call_id}; duck-typed, imports no SDK.

    An explicit `kind` carried on the exception wins. Otherwise classification uses the status
    class and exception class names only; the body contributes just its error `type` (budget and
    unknown-model messages differ by scope and are never parsed).
    """
    try:
        status = _status_of(exc)
    except Exception:  # a raising status_code property must not break the error path
        return {"kind": KIND_UNKNOWN, "status": None, "gateway_error_type": None, "call_id": None}
    kind = _explicit_kind(exc) or (
        _kind_without_status(exc) if status is None else _kind_for_status(status)
    )
    try:
        error_type = _gateway_error_type(getattr(exc, "body", None))
    except Exception:  # a raising body property or a body type with a broken mapping API
        error_type = None
    return {
        "kind": kind,
        "status": status,
        "gateway_error_type": error_type,
        "call_id": _call_id(exc),
    }


def upstream_failure(exc: BaseException, *, alias: str, what: str) -> UpstreamModelError:
    """The one place a failed model call becomes the service's 502 and one log line.

    The line carries the kind, status, Gateway error type and call id, never the exception text
    (an SDK message can carry a response body) and never a key. 401 and 403 are logged at ERROR as
    "rejected the service key": an operator event (revoked, wrong or out-of-scope key).
    """
    described = describe_upstream_error(exc)
    count_gateway_error(described["kind"], what)
    status = described["status"]
    if status in (401, 403):
        _logger.error(
            "Gateway rejected the service key: %s alias=%s status=%s type=%s call_id=%s",
            what,
            alias,
            status,
            described["gateway_error_type"],
            described["call_id"],
        )
    else:
        _logger.error(
            "%s failed: alias=%s kind=%s status=%s type=%s call_id=%s exc=%s",
            what,
            alias,
            described["kind"],
            status,
            described["gateway_error_type"],
            described["call_id"],
            type(exc).__name__,
        )
    # The traceback (which carries the exception TEXT, possibly a response body) only at DEBUG;
    # INFO and above never see it.
    _logger.debug("%s failure detail", what, exc_info=exc)
    return UpstreamModelError(
        f"{what} failed: {type(exc).__name__}",
        details={"alias": alias, "kind": described["kind"]},
    )
