"""Which real model answered each alias, read from the Gateway's own response headers.

The service only ever names an alias (`fast`, `smart`, `embed`), and the response body echoes the
alias back, so the body cannot say which model did the work. The Gateway reports it in headers:
`x-litellm-model-group` (the alias), `x-litellm-model-id` (the deployment id from the Gateway
config) and `x-litellm-model-name` (the provider model the config names). The scoped service
key cannot read the Gateway's model list, and a probe call could be routed to a different
deployment than the real calls, so the record is taken from every real response instead.

Every model call goes through the response hook, so `record_served_models()` sees all of them:
a benchmark run opens one record around its work and stores what it saw. An alias answered by two
deployments (a fallback, a load-balanced group) shows up as two entries, never silently as one.
"""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, NamedTuple

MODEL_GROUP_HEADER = "x-litellm-model-group"
MODEL_ID_HEADER = "x-litellm-model-id"
MODEL_NAME_HEADER = "x-litellm-model-name"
_SERVED_TEXT_RE = re.compile(r"^[!-~]{1,200}$")  # matches evals.schemas.ServedModel


class ServedModel(NamedTuple):
    alias: str
    model_id: str
    model_name: str


class ServedModelRecord:
    """The served models seen while a record was open. Responses arrive from the event loop and
    from worker threads (the sync client runs in `asyncio.to_thread`), so the only write is
    `list.append`, which is atomic; everything else is derived on read."""

    def __init__(self) -> None:
        self._responses: list[ServedModel | None] = []  # None: a response that named no model

    def add(self, served: ServedModel | None) -> None:
        self._responses.append(served)

    @property
    def unattributed(self) -> int:
        """Successful responses that did not name their model."""
        return sum(1 for served in list(self._responses) if served is None)

    def models(self) -> list[ServedModel]:
        return sorted({served for served in list(self._responses) if served is not None})

    def complete_models(self) -> list[ServedModel]:
        """The models for a result record; refuses an incomplete record instead of under-reporting.
        Raises ValueError when nothing was recorded, or when any successful response did not name
        its model (a Gateway that does not send the model headers)."""
        missing = self.unattributed
        if missing:
            raise ValueError(
                f"{missing} model response(s) did not name the model that served them "
                "(headers missing or not 1-200 printable ASCII characters without spaces)"
            )
        models = self.models()
        if not models:
            raise ValueError("no model response was recorded")
        return models


_record: ContextVar[ServedModelRecord | None] = ContextVar("served_model_record", default=None)


@contextmanager
def record_served_models() -> Iterator[ServedModelRecord]:
    """Collect the served model of every successful Gateway response in this context, including
    tasks and threads started inside it (they copy the context)."""
    record = ServedModelRecord()
    token = _record.set(record)
    try:
        yield record
    finally:
        _record.reset(token)


def _clean(value: Any) -> str | None:
    """The same rule as the run manifest (printable ASCII, no spaces, 1-200 characters), so a
    recorded value always validates there; anything else counts as not named."""
    if not isinstance(value, str) or not _SERVED_TEXT_RE.fullmatch(value):
        return None
    return value


def served_model_from_headers(headers: Any) -> ServedModel | None:
    alias = _clean(headers.get(MODEL_GROUP_HEADER))
    model_id = _clean(headers.get(MODEL_ID_HEADER))
    model_name = _clean(headers.get(MODEL_NAME_HEADER))
    if alias is None or model_id is None or model_name is None:
        return None
    return ServedModel(alias, model_id, model_name)


def note_response(status: int, headers: Any) -> None:
    """Called by the response hook for every Gateway response; a no-op outside a record."""
    record = _record.get()
    if record is None or status >= 400:
        return
    record.add(served_model_from_headers(headers))
