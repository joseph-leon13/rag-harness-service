"""The whole app on Postgres, through the real FastAPI lifespan against the live test database.

Covers what no single repository test can: lifespan ordering (open -> verify -> serve -> ordered
shutdown), startup refusals, durability across an app restart, and the full HTTP request path with
tenant isolation. The container is built eagerly by create_app; the lifespan opens the pools."""

import asyncio
import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import urlsplit

import psycopg
import pytest
from httpx import ASGITransport, AsyncClient

from rag_harness_service.container import create_app
from rag_harness_service.core.exceptions import ConfigurationError
from rag_harness_service.migrations.runner import latest_version
from rag_harness_service.repositories.base import INGEST_INTERRUPTED_ERROR
from rag_harness_service.repositories.postgres import startup
from tests.api.apihelpers import (
    HIGH_CONFIDENCE_DOC,
    HIGH_CONFIDENCE_QUESTION,
    ApiRig,
)
from tests.fakes import (
    FakeModelProvider,
    HashingEmbeddings,
    ScriptedChatModel,
    auth_header,
    make_settings,
)
from tests.pgtest import PgUrls

pytestmark = pytest.mark.postgres

OPERATOR = {"tenant_id": "tenant-a", "user_id": "root", "roles": ["platform_admin"]}
TENANT_A = {"tenant_id": "tenant-a", "user_id": "alice"}
TENANT_B = {"tenant_id": "tenant-b", "user_id": "bob"}


def postgres_settings(urls: PgUrls, **overrides: Any):
    return make_settings(
        storage_backend="postgres", checkpointer="postgres", database_url=urls.app, **overrides
    )


@asynccontextmanager
async def running_app(
    urls: PgUrls, *, models: FakeModelProvider | None = None, **overrides: Any
) -> AsyncIterator[ApiRig]:
    chat = ScriptedChatModel()
    provider = models or FakeModelProvider(default_chat=chat)
    app = create_app(postgres_settings(urls, **overrides), model_provider=provider)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield ApiRig(app=app, client=client, models=provider, chat=chat)


def admin_rows(urls: PgUrls, query: str, params: tuple = ()) -> list[tuple]:
    with psycopg.connect(urls.admin) as conn:
        return conn.execute(query, params).fetchall()


class BlockingEmbeddings(HashingEmbeddings):
    """embed_documents blocks (in the worker thread) until released: an ingest job in flight."""

    def __init__(self) -> None:
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.started.set()
        self.release.wait(timeout=30)
        return super().embed_documents(texts)


# --- request path and isolation ---------------------------------------------------------------


async def test_ingest_job_query_and_answer_run_end_to_end_on_postgres(pg_clean: PgUrls) -> None:
    async with running_app(pg_clean) as rig:
        upload = await rig.ingest(HIGH_CONFIDENCE_DOC, headers=auth_header(**TENANT_A))
        assert upload.status_code == 202
        job_url = f"/api/v1/rag/ingest/{upload.json()['job_id']}"
        job = await rig.client.get(job_url, headers=auth_header(**TENANT_A))
        answer = await rig.client.post(
            "/api/v1/rag/query",
            headers=auth_header(**TENANT_A),
            json={"question": HIGH_CONFIDENCE_QUESTION, "thread_id": "t1"},
        )

    doc_id = upload.json()["doc_id"]
    assert job.json()["status"] == "completed"
    assert job.json()["chunk_count"] >= 1
    body = answer.json()
    assert body["status"] == "answered"
    assert body["retrieved_doc_ids"] == [doc_id]
    assert body["citations"] == [doc_id] and body["citations_verified"] is True
    # everything below was written through the Postgres repositories, not process memory
    assert admin_rows(
        pg_clean, "SELECT count(*) FROM rag.documents WHERE doc_id = %s", (doc_id,)
    ) == [(1,)]
    assert admin_rows(pg_clean, "SELECT count(*) FROM rag.traces") == [(1,)]
    assert admin_rows(pg_clean, "SELECT count(*) FROM rag.episodes") == [(1,)]


async def test_another_tenant_sees_nothing_of_the_first_through_the_http_api(
    pg_clean: PgUrls,
) -> None:
    async with running_app(pg_clean) as rig:
        upload = await rig.ingest(HIGH_CONFIDENCE_DOC, headers=auth_header(**TENANT_A))
        doc_id, job_id = upload.json()["doc_id"], upload.json()["job_id"]
        owner_trace = await rig.client.post(
            "/api/v1/rag/query",
            headers=auth_header(**TENANT_A),
            json={"question": HIGH_CONFIDENCE_QUESTION, "thread_id": "shared"},
        )

        foreign_query = await rig.client.post(
            "/api/v1/rag/query",
            headers=auth_header(**TENANT_B),
            json={"question": HIGH_CONFIDENCE_QUESTION, "thread_id": "shared"},
        )
        foreign_job = await rig.client.get(
            f"/api/v1/rag/ingest/{job_id}", headers=auth_header(**TENANT_B)
        )
        foreign_get = await rig.client.get(
            f"/api/v1/rag/documents/{doc_id}", headers=auth_header(**TENANT_B)
        )
        foreign_delete = await rig.client.delete(
            f"/api/v1/rag/documents/{doc_id}", headers=auth_header(**TENANT_B)
        )
        foreign_checkpoints = await rig.client.get(
            "/api/v1/rag/threads/shared/checkpoints",
            headers=auth_header(**{**TENANT_B, "roles": ["admin"]}),
        )
        owner_get = await rig.client.get(
            f"/api/v1/rag/documents/{doc_id}", headers=auth_header(**TENANT_A)
        )

    assert owner_trace.json()["retrieved_doc_ids"] == [doc_id]
    assert foreign_query.status_code == 200
    assert foreign_query.json()["retrieved_doc_ids"] == []
    assert doc_id not in foreign_query.json()["citations"]
    assert foreign_job.status_code == 404
    assert foreign_get.status_code == 404
    assert foreign_delete.status_code == 404
    assert foreign_checkpoints.status_code == 200  # tenant-b's own thread of the same name
    assert foreign_checkpoints.json()["checkpoints"] != []
    assert owner_get.status_code == 200  # the foreign delete did nothing
    assert admin_rows(pg_clean, "SELECT count(*) FROM rag.documents") == [(1,)]


async def test_a_lower_clearance_reader_of_the_same_tenant_cannot_see_the_document(
    pg_clean: PgUrls,
) -> None:
    async with running_app(pg_clean) as rig:
        upload = await rig.ingest(
            HIGH_CONFIDENCE_DOC,
            headers=auth_header(**TENANT_A, clearance="confidential"),
            classification="confidential",
        )
        doc_id = upload.json()["doc_id"]
        low = await rig.client.get(
            f"/api/v1/rag/documents/{doc_id}", headers=auth_header(**TENANT_A, clearance="public")
        )
        query = await rig.client.post(
            "/api/v1/rag/query",
            headers=auth_header(**TENANT_A, clearance="public"),
            json={"question": HIGH_CONFIDENCE_QUESTION},
        )

    assert low.status_code == 404
    assert query.json()["retrieved_doc_ids"] == []


# --- durability across an app restart ---------------------------------------------------------


async def test_state_survives_an_app_restart_on_the_same_database(pg_clean: PgUrls) -> None:
    async with running_app(pg_clean) as first:
        upload = await first.ingest(HIGH_CONFIDENCE_DOC, headers=auth_header(**TENANT_A))
        job_id = upload.json()["job_id"]
        answer = await first.client.post(
            "/api/v1/rag/query",
            headers=auth_header(**TENANT_A),
            json={"question": HIGH_CONFIDENCE_QUESTION, "thread_id": "durable"},
        )
        trace_id = answer.json()["trace_id"]
        flag = await first.client.put(
            "/api/v1/flags/llm_judge", headers=auth_header(**OPERATOR), json={"enabled": True}
        )
        assert flag.status_code == 200 and flag.json()["flags"]["llm_judge"] is True
        before = await first.client.get("/api/v1/flags", headers=auth_header(**TENANT_A))
        assert before.json()["flags"]["llm_judge"] is True
        first_feedback = await first.client.post(
            "/api/v1/feedback",
            headers=auth_header(**TENANT_A),
            json={"trace_id": trace_id, "rating": "up"},
        )
        assert first_feedback.status_code == 201

    async with running_app(pg_clean) as second:  # a brand-new container, pools and graph
        job = await second.client.get(
            f"/api/v1/rag/ingest/{job_id}", headers=auth_header(**TENANT_A)
        )
        flags = await second.client.get("/api/v1/flags", headers=auth_header(**TENANT_A))
        checkpoints = await second.client.get(
            "/api/v1/rag/threads/durable/checkpoints", headers=auth_header(**TENANT_A)
        )
        feedback = await second.client.post(
            "/api/v1/feedback",
            headers=auth_header(**TENANT_A),
            json={"trace_id": trace_id, "rating": "down", "comment": "after restart"},
        )
        requery = await second.client.post(
            "/api/v1/rag/query",
            headers=auth_header(**TENANT_A),
            json={"question": HIGH_CONFIDENCE_QUESTION},
        )

    assert job.json()["status"] == "completed"
    assert flags.json()["flags"]["llm_judge"] is True  # flags persist, defaults do not win
    assert checkpoints.status_code == 200 and checkpoints.json()["checkpoints"] != []
    assert feedback.status_code == 201  # the old trace is still there to attach feedback to
    assert requery.json()["retrieved_doc_ids"] == [upload.json()["doc_id"]]
    assert admin_rows(pg_clean, "SELECT count(*) FROM rag.feedback") == [(2,)]


async def test_a_stale_running_job_is_failed_as_interrupted_when_the_app_starts(
    pg_clean: PgUrls,
) -> None:
    with psycopg.connect(pg_clean.admin, autocommit=True) as admin:
        for job_id, lease in (("stale-job", "1 hour"), ("live-job", "0 seconds")):
            admin.execute(
                "INSERT INTO rag.ingest_jobs (tenant_id, job_id, user_id, doc_id, source_name, "
                "classification, status, created_at, updated_at, lease_at) "
                "VALUES ('tenant-a', %s, 'alice', 'd', 's.txt', 'internal', 'running', now(), "
                "now(), now() - %s::interval)",
                (job_id, lease),
            )

    async with running_app(pg_clean) as rig:
        stale = await rig.client.get(
            "/api/v1/rag/ingest/stale-job", headers=auth_header(**TENANT_A)
        )
        live = await rig.client.get("/api/v1/rag/ingest/live-job", headers=auth_header(**TENANT_A))

    assert stale.json()["status"] == "failed"
    assert stale.json()["error"] == INGEST_INTERRUPTED_ERROR
    assert live.json()["status"] == "running"  # a fresh lease belongs to a live replica


# --- lifespan ordering ------------------------------------------------------------------------


def record_lifecycle(app, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Wrap the five lifecycle hooks so a test can read the order they ran in."""
    container = app.state.container
    events: list[str] = []

    def wrap(owner: Any, name: str, label: str) -> None:
        original = getattr(owner, name)

        async def recorded(*args: Any, **kwargs: Any) -> Any:
            if label == "ingestion.aclose":
                # at this instant the application pool must still answer queries
                events.append(f"db_open_during_ingestion_close={await container.database.ping()}")
            result = await original(*args, **kwargs)
            events.append(label)
            return result

        monkeypatch.setattr(owner, name, recorded)

    wrap(container.database, "open", "db.open")
    wrap(container.database, "close", "db.close")
    wrap(container.ingestion, "aclose", "ingestion.aclose")
    wrap(container.job_maintenance, "start", "maintenance.start")
    wrap(container.job_maintenance, "stop", "maintenance.stop")

    factory = container.checkpointer_factory
    original_open = factory.open

    @asynccontextmanager
    async def recording_open():
        async with original_open() as saver:
            events.append("checkpointer.open")
            try:
                yield saver
            finally:
                events.append("checkpointer.close")

    monkeypatch.setattr(factory, "open", recording_open)
    return events


async def test_lifespan_opens_then_closes_resources_in_the_load_bearing_order(
    pg_clean: PgUrls, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_app(postgres_settings(pg_clean), model_provider=FakeModelProvider())
    events = record_lifecycle(app, monkeypatch)

    async with app.router.lifespan_context(app):
        started = list(events)

    assert started == ["db.open", "checkpointer.open", "maintenance.start"]
    assert events[len(started) :] == [
        "db_open_during_ingestion_close=True",
        "ingestion.aclose",
        "maintenance.stop",
        "checkpointer.close",
        "db.close",
    ]


async def test_a_job_interrupted_by_shutdown_is_resumed_by_the_next_start(
    pg_clean: PgUrls,
) -> None:
    embeddings = BlockingEmbeddings()
    provider = FakeModelProvider(embeddings=embeddings)
    try:
        async with running_app(pg_clean, models=provider) as rig:
            upload = await rig.client.post(
                "/api/v1/rag/ingest",
                headers=auth_header(**TENANT_A),
                files={"file": ("slow.txt", HIGH_CONFIDENCE_DOC, "text/plain")},
                data={"classification": "internal"},
            )
            assert upload.status_code == 202
            job_id = upload.json()["job_id"]
            doc_id = upload.json()["doc_id"]
            for _ in range(200):  # wait until the job is really inside the embedding call
                if embeddings.started.is_set():
                    break
                await asyncio.sleep(0.01)
            assert embeddings.started.is_set()
    finally:
        embeddings.release.set()  # let the cancelled worker thread finish

    # Shutdown does not fail the job: it is still queued/running with no error, and its bytes
    # are stored, ready for the next start to resume.
    rows = admin_rows(
        pg_clean,
        "SELECT status, error FROM rag.ingest_jobs WHERE tenant_id = 'tenant-a' AND job_id = %s",
        (job_id,),
    )
    assert rows[0][0] in {"queued", "running"}
    assert rows[0][1] is None
    assert admin_rows(
        pg_clean,
        "SELECT count(*) FROM rag.ingest_uploads WHERE tenant_id = 'tenant-a' AND job_id = %s",
        (job_id,),
    ) == [(1,)]

    # Age the lease so the next start's maintenance pass sees the job as stale and claims it.
    with psycopg.connect(pg_clean.admin, autocommit=True) as admin:
        admin.execute(
            "UPDATE rag.ingest_jobs SET lease_at = now() - interval '1 hour' "
            "WHERE tenant_id = 'tenant-a' AND job_id = %s",
            (job_id,),
        )

    async with running_app(pg_clean) as second:  # a working embedder: the job can now finish
        container = second.container
        await container.job_maintenance.run_once()  # claim + resume the stale job
        await container.ingestion.wait_idle()
        foreign = await second.client.get(
            f"/api/v1/rag/ingest/{job_id}", headers=auth_header(**TENANT_B)
        )

    assert foreign.status_code == 404
    assert admin_rows(
        pg_clean,
        "SELECT status FROM rag.ingest_jobs WHERE tenant_id = 'tenant-a' AND job_id = %s",
        (job_id,),
    ) == [("completed",)]
    assert admin_rows(
        pg_clean, "SELECT count(*) FROM rag.documents WHERE doc_id = %s", (doc_id,)
    ) == [(1,)]
    assert admin_rows(
        pg_clean,
        "SELECT count(*) FROM rag.ingest_uploads WHERE tenant_id = 'tenant-a' AND job_id = %s",
        (job_id,),
    ) == [(0,)]


# --- startup refusals -------------------------------------------------------------------------


async def test_startup_refuses_to_run_as_the_schema_owner(pg_clean: PgUrls) -> None:
    app = create_app(
        make_settings(storage_backend="postgres", database_url=pg_clean.admin),
        model_provider=FakeModelProvider(),
    )

    with pytest.raises(ConfigurationError) as refused:
        async with app.router.lifespan_context(app):
            pytest.fail("the lifespan must not start as the table owner")

    assert "owner" in refused.value.message and "row-level security" in refused.value.message
    password = urlsplit(pg_clean.admin).password
    assert password and password not in refused.value.message  # never echo credentials
    assert await app.state.container.database.ping() is False  # the pool was closed again


async def test_startup_refuses_when_the_schema_is_behind(
    pg_clean: PgUrls, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(startup, "latest_version", lambda: latest_version() + 1)
    app = create_app(postgres_settings(pg_clean), model_provider=FakeModelProvider())

    with pytest.raises(ConfigurationError, match="rag-migrate"):
        async with app.router.lifespan_context(app):
            pytest.fail("the lifespan must not start on an outdated schema")

    assert await app.state.container.database.ping() is False


async def test_a_schema_ahead_of_the_build_only_warns(
    pg_clean: PgUrls, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(startup, "latest_version", lambda: latest_version() - 1)

    with caplog.at_level(logging.WARNING, logger=startup.logger.name):
        async with running_app(pg_clean) as rig:
            ready = await rig.client.get("/api/v1/ready")

    assert ready.status_code == 200
    assert "ahead of this build" in caplog.text


async def test_the_real_app_role_passes_verification(pg_db) -> None:
    # The negative role cases are decided in tests/data/test_data_verify_database.py (the test
    # owner role has no CREATEROLE, so a superuser/BYPASSRLS/member role cannot be created here).
    await startup.verify_database(pg_db)


async def test_the_real_catalog_row_has_the_new_keys_and_a_clean_app_role(pg_db) -> None:
    async with pg_db.global_tx() as cur:
        await cur.execute(startup._CATALOG_SQL)
        row = await cur.fetchone()

    assert row["bypass_role_memberships"] == []
    assert row["owns_or_inherits_owner"] is False
    assert startup.role_problems(row) == []


# --- Postgres used by the checkpointer alone, and readiness of BOTH pools ------------------------

NOT_READY = {
    "error": {"code": "SERVICE_UNAVAILABLE", "message": "service is not ready", "details": {}}
}


def checkpointer_only_settings(urls: PgUrls, *, url: str | None = None):
    return make_settings(
        storage_backend="memory",
        checkpointer="postgres",
        database_url=url or urls.app,
        allow_ephemeral_storage=True,
    )


async def test_checkpointer_only_postgres_refuses_to_run_as_the_schema_owner(
    pg_clean: PgUrls,
) -> None:
    app = create_app(
        checkpointer_only_settings(pg_clean, url=pg_clean.admin), model_provider=FakeModelProvider()
    )
    assert app.state.container.database is None  # no application pool: the old code skipped verify

    with pytest.raises(ConfigurationError) as refused:
        async with app.router.lifespan_context(app):
            pytest.fail("the lifespan must not start the checkpointer as the table owner")

    assert "owner" in refused.value.message and "row-level security" in refused.value.message
    password = urlsplit(pg_clean.admin).password
    assert password and password not in refused.value.message


async def test_checkpointer_only_postgres_refuses_a_schema_that_is_behind(
    pg_clean: PgUrls, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(startup, "latest_version", lambda: latest_version() + 1)
    app = create_app(checkpointer_only_settings(pg_clean), model_provider=FakeModelProvider())

    with pytest.raises(ConfigurationError, match="rag-migrate"):
        async with app.router.lifespan_context(app):
            pytest.fail("the lifespan must not start on an outdated schema")


async def test_checkpointer_only_postgres_runs_the_role_decision_on_its_own_connection(
    pg_clean: PgUrls, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []
    monkeypatch.setattr(
        startup, "role_problems", lambda catalog: seen.append(catalog["role_name"]) or []
    )
    app = create_app(checkpointer_only_settings(pg_clean), model_provider=FakeModelProvider())

    async with app.router.lifespan_context(app):
        pass

    assert seen == [urlsplit(pg_clean.app).username]  # verified as the checkpointer's own role


async def test_checkpointer_only_postgres_is_ready_and_503_when_its_pool_is_closed(
    pg_clean: PgUrls,
) -> None:
    app = create_app(checkpointer_only_settings(pg_clean), model_provider=FakeModelProvider())
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
            healthy = await client.get("/api/v1/ready")
            await app.state.container.checkpointer_factory._pool.close()
            broken = await client.get("/api/v1/ready")
            health = await client.get("/api/v1/health")

    assert (healthy.status_code, healthy.json()) == (200, {"status": "ready"})
    assert (broken.status_code, broken.json()) == (503, NOT_READY)
    assert health.status_code == 200


async def test_full_postgres_ready_needs_both_pools_and_leaks_nothing(pg_clean: PgUrls) -> None:
    async with running_app(pg_clean) as rig:
        both = await rig.client.get("/api/v1/ready")
        await rig.container.checkpointer_factory._pool.close()
        checkpointer_down = await rig.client.get("/api/v1/ready")

    assert (both.status_code, both.json()) == (200, {"status": "ready"})
    assert (checkpointer_down.status_code, checkpointer_down.json()) == (503, NOT_READY)
    for leaked in ("rag-checkpoints", "Pool", "closed", "langgraph"):
        assert leaked not in checkpointer_down.text


async def test_full_postgres_ready_is_still_503_when_only_the_app_pool_is_closed(
    pg_clean: PgUrls,
) -> None:
    async with running_app(pg_clean) as rig:
        await rig.container.database.close()
        app_down = await rig.client.get("/api/v1/ready")

    assert (app_down.status_code, app_down.json()) == (503, NOT_READY)
