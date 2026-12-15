"""On Postgres, the database spans carry SQL with placeholders and never a bound value.

The same exporter-level check as tests/api/test_api_no_content_in_telemetry.py, with the app on the
live test database so the psycopg instrumentation is active. The document, question and answer
canaries are bound parameters of the vector, checkpoint and trace writes; none may be exported.
"""

from contextlib import asynccontextmanager

import pytest
from httpx import ASGITransport, AsyncClient

from rag_harness_service.container import create_app
from tests.api.apihelpers import ApiRig
from tests.api.test_api_no_content_in_logs import (
    ANSWER_CANARY,
    DOC,
    DOC_CANARY,
    QUESTION,
    QUESTION_CANARY,
)
from tests.api.test_api_no_content_in_telemetry import (
    exported_text,
    in_memory_telemetry,
    raw_spans,
)
from tests.fakes import FakeModelProvider, ScriptedChatModel, auth_header
from tests.pg.test_pg_app_lifecycle import postgres_settings
from tests.pgtest import PgUrls

pytestmark = pytest.mark.postgres


@asynccontextmanager
async def running_app(urls: PgUrls, telemetry):
    chat = ScriptedChatModel(responder=lambda messages: f"seven years {ANSWER_CANARY}")
    provider = FakeModelProvider(default_chat=chat)
    app = create_app(postgres_settings(urls), model_provider=provider, telemetry=telemetry)
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            yield ApiRig(app=app, client=client, models=provider, chat=chat)


async def test_no_bound_value_reaches_a_database_span(pg_clean: PgUrls) -> None:
    telemetry, spans, metrics = in_memory_telemetry()
    recorded = raw_spans(telemetry)  # before the scrubber: the instrumentation never captures them
    async with running_app(pg_clean, telemetry) as rig:
        await rig.seed(DOC)
        response = await rig.client.post(
            "/api/v1/rag/query", headers=auth_header(), json={"question": QUESTION}
        )
        assert response.status_code == 200

    database_spans = [
        span
        for span in spans.get_finished_spans()
        if (span.attributes or {}).get("db.system.name", (span.attributes or {}).get("db.system"))
    ]
    assert database_spans, "the psycopg instrumentation recorded nothing"
    text = exported_text(spans, metrics)
    for canary in (DOC_CANARY, QUESTION_CANARY, ANSWER_CANARY):
        assert canary not in text, canary
    assert not any("db.statement.parameters" in (s.attributes or {}) for s in recorded.spans)


async def test_a_database_error_quoting_a_value_is_not_exported(pg_clean: PgUrls) -> None:
    """psycopg records exceptions by default, and Postgres messages quote values."""
    import psycopg

    telemetry, spans, metrics = in_memory_telemetry()
    async with running_app(pg_clean, telemetry) as rig:
        database = rig.app.state.container.database
        with pytest.raises(psycopg.errors.InvalidTextRepresentation) as raised:
            async with database.pool.connection() as conn:
                await conn.execute("SELECT %s::integer", (DOC_CANARY,))
        assert DOC_CANARY in str(raised.value)  # the error really quotes the value

    assert any(
        span.status.status_code.name == "ERROR"
        and (span.attributes or {}).get("db.system.name", (span.attributes or {}).get("db.system"))
        for span in spans.get_finished_spans()
    ), "the failing statement was not traced"
    assert DOC_CANARY not in exported_text(spans, metrics)
