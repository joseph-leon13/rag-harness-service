"""Server-sent-event framing for the streaming query endpoint."""

import dataclasses
import json
import logging
from collections.abc import AsyncIterator
from typing import Any, Final

from rag_harness_service.core.exceptions import ServiceError
from rag_harness_service.services.contracts import ErrorEvent, FinalEvent, StreamEvent

logger = logging.getLogger(__name__)

SSE_MEDIA_TYPE: Final = "text/event-stream"
SSE_HEADERS: Final = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


def _event_data(event: StreamEvent) -> dict[str, Any]:
    if isinstance(event, FinalEvent):
        return event.response.model_dump(mode="json")
    return {field.name: getattr(event, field.name) for field in dataclasses.fields(event)}


def encode_event(event: StreamEvent) -> str:
    """One frame: `event: <name>`, one `data:` line of JSON (never contains a raw newline)."""
    return f"event: {event.event}\ndata: {json.dumps(_event_data(event))}\n\n"


async def encode_stream(events: AsyncIterator[StreamEvent]) -> AsyncIterator[str]:
    """Frame events; a failure after the first byte can only be reported as an error event.

    CancelledError and GeneratorExit are BaseException and propagate (client disconnect).
    """
    try:
        async for event in events:
            yield encode_event(event)
    except ServiceError as exc:
        yield encode_event(ErrorEvent(code=exc.code, message=exc.message))
    except Exception:
        logger.exception("stream failed")
        yield encode_event(ErrorEvent(code="INTERNAL_ERROR", message="internal server error"))
    finally:
        aclose = getattr(events, "aclose", None)
        if aclose is not None:
            await aclose()
