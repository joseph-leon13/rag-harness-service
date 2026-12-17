"""NUL (U+0000) over HTTP, on BOTH backends (memory, and Postgres with the Postgres checkpointer).

Postgres `text` columns and the `jsonb` checkpoint cannot hold U+0000, so a request carrying one
used to run the model call and then 500 when the checkpoint was written. The contract here:

- a user-supplied string that cannot be stored is a 422 (never a 500), on every route;
- an uploaded file or PDF containing NUL is still ingested (the NUL is stripped);
- model output containing NUL is sanitised before the trace and checkpoint are written.
"""

import io
import re
from typing import Any

import pytest
from pypdf import PdfReader

from rag_harness_service.core.text import UnstorableTextError
from tests.api.apihelpers import (
    HIGH_CONFIDENCE_DOC,
    HIGH_CONFIDENCE_QUESTION,
    LOW_CONFIDENCE_DOC,
    LOW_CONFIDENCE_QUESTION,
    ApiRig,
)
from tests.api.conftest import RigFactory
from tests.fakes import ScriptedChatModel, auth_header, cite_retrieved_responder, pdf_with_text
from tests.pgtest import PgUrls

API = "/api/v1"
ADMIN = {"roles": ["admin", "platform_admin"]}  # the flag route needs the platform role
NUL = "\x00"
BAD = "bad\x00text"


@pytest.fixture(params=["memory", pytest.param("postgres", marks=pytest.mark.postgres)])
def pg_target(request: pytest.FixtureRequest) -> PgUrls | None:
    # sync fixture: getfixturevalue here never re-enters the event loop
    return None if request.param == "memory" else request.getfixturevalue("pg_clean")


def nul_answer(messages: list) -> str:
    """A model that emits NUL inside its answer (the citation stays intact)."""
    return cite_retrieved_responder(messages) + " tail\x00end"


@pytest.fixture
async def nul_rig(make_rig: RigFactory, pg_target: PgUrls | None) -> ApiRig:
    overrides: dict[str, Any] = {"raise_app_exceptions": False}
    if pg_target is not None:
        overrides.update(
            storage_backend="postgres", checkpointer="postgres", database_url=pg_target.app
        )
    return await make_rig(chat=ScriptedChatModel(responder=nul_answer), **overrides)


def post(rig: ApiRig, url: str, body: dict[str, Any], **who: Any):
    return rig.client.post(f"{API}{url}", headers=auth_header(**who), json=body)


def assert_rejected(response, field: str | None = None, *, status: int = 422) -> None:
    """422, never echoing the value. With `field`, the rejection must come from the REQUEST SCHEMA
    (a validation error located at that field), not from the repository backstop."""
    assert response.status_code == status, response.text
    assert response.status_code != 500
    assert NUL not in response.text and "\\u0000" not in response.text  # never echoed
    if field is not None:
        error = response.json()["error"]
        assert error["code"] == "VALIDATION_ERROR"
        assert any(field in problem["loc"] for problem in error["details"]["errors"]), error


# --- query / stream / resume / rewind ----------------------------------------------------------


async def test_query_with_nul_in_any_field_is_422_and_runs_no_model_call(nul_rig: ApiRig) -> None:
    for field, body in (
        ("question", {"question": "what\x00is it"}),
        ("model_alias", {"question": "ok", "model_alias": "smart\x00"}),
        ("skill", {"question": "ok", "skill": "sk\x00ill"}),
        ("thread_id", {"question": "ok", "thread_id": "t\x00"}),
    ):
        assert_rejected(await post(nul_rig, "/rag/query", body), field)

    assert nul_rig.chat.calls == []


async def test_stream_with_nul_is_422_before_any_event_byte(nul_rig: ApiRig) -> None:
    response = await post(nul_rig, "/rag/query/stream", {"question": "what\x00is it"})

    assert_rejected(response, "question")
    assert response.headers["content-type"].startswith("application/json")


async def test_resume_with_a_nul_edit_is_422_and_the_thread_still_awaits_approval(
    nul_rig: ApiRig,
) -> None:
    await nul_rig.seed(LOW_CONFIDENCE_DOC)
    first = await post(
        nul_rig, "/rag/query", {"question": LOW_CONFIDENCE_QUESTION, "thread_id": "h"}
    )
    assert first.json()["status"] == "awaiting_approval"

    bad = await post(
        nul_rig, "/rag/threads/h/resume", {"approved": True, "edited_question": "edit\x00ed"}
    )
    good = await post(nul_rig, "/rag/threads/h/resume", {"approved": False})

    assert_rejected(bad, "edited_question")
    assert (good.status_code, good.json()["status"]) == (200, "declined")


async def test_rewind_with_nul_in_the_fork_question_or_checkpoint_id_is_422(
    nul_rig: ApiRig,
) -> None:
    await nul_rig.seed(HIGH_CONFIDENCE_DOC)
    await post(nul_rig, "/rag/query", {"question": HIGH_CONFIDENCE_QUESTION, "thread_id": "r"})
    checkpoints = (
        await nul_rig.client.get(f"{API}/rag/threads/r/checkpoints", headers=auth_header())
    ).json()["checkpoints"]
    checkpoint_id = checkpoints[-1]["checkpoint_id"]

    fork = await post(
        nul_rig, "/rag/threads/r/rewind", {"checkpoint_id": checkpoint_id, "question": "n\x00ew"}
    )
    replay = await post(nul_rig, "/rag/threads/r/rewind", {"checkpoint_id": "cp\x00id"})

    assert_rejected(fork, "question")
    assert_rejected(replay, "checkpoint_id")
    after = (
        await nul_rig.client.get(f"{API}/rag/threads/r/checkpoints", headers=auth_header())
    ).json()["checkpoints"]
    assert len(after) == len(checkpoints)  # nothing was forked


async def test_nul_in_a_path_parameter_is_422_on_every_path_route(nul_rig: ApiRig) -> None:
    headers = auth_header(**ADMIN)
    for method, url, body in (
        ("POST", "/rag/threads/a%00b/resume", {"approved": True}),
        ("POST", "/rag/threads/a%00b/rewind", {"checkpoint_id": "x"}),
        ("GET", "/rag/threads/a%00b/checkpoints", None),
        ("GET", "/rag/ingest/a%00b", None),
        ("GET", "/rag/documents/a%00b", None),
        ("PATCH", "/rag/documents/a%00b", {"classification": "public"}),
        ("DELETE", "/rag/documents/a%00b", None),
        ("PUT", "/flags/a%00b", {"enabled": True}),
        ("POST", "/feedback/candidates/a%00b/review", {"decision": "reject"}),
    ):
        response = await nul_rig.client.request(method, f"{API}{url}", headers=headers, json=body)
        assert response.status_code == 422, (method, url, response.status_code, response.text)


# --- model output ------------------------------------------------------------------------------


async def test_a_model_answer_with_nul_is_sanitised_before_trace_checkpoint_and_response(
    nul_rig: ApiRig,
) -> None:
    doc_id = await nul_rig.seed(HIGH_CONFIDENCE_DOC)

    response = await post(
        nul_rig, "/rag/query", {"question": HIGH_CONFIDENCE_QUESTION, "thread_id": "m"}
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "answered" and body["citations"] == [doc_id]
    assert NUL not in body["answer"] and body["answer"].endswith("tail" + "end")
    trace = await nul_rig.container.traces.get("tenant-a", body["trace_id"])
    assert trace is not None and NUL not in trace.answer
    again = await post(
        nul_rig, "/rag/query", {"question": HIGH_CONFIDENCE_QUESTION + " again", "thread_id": "m"}
    )
    assert again.status_code == 200  # the stored history replays into the next prompt
    replayed = " ".join(str(message.content) for message in nul_rig.chat.calls[-1])
    assert "tailend" in replayed and NUL not in replayed  # the checkpointed AI message is clean


async def test_a_streamed_answer_with_nul_has_no_nul_in_any_frame_and_is_checkpointed(
    nul_rig: ApiRig,
) -> None:
    await nul_rig.seed(HIGH_CONFIDENCE_DOC)

    response = await post(
        nul_rig, "/rag/query/stream", {"question": HIGH_CONFIDENCE_QUESTION, "thread_id": "s"}
    )

    assert response.status_code == 200
    assert NUL not in response.text and "\\u0000" not in response.text
    assert "event: final" in response.text and "event: error" not in response.text


# --- feedback, review, eval --------------------------------------------------------------------


async def test_feedback_with_nul_is_422_and_stores_nothing(nul_rig: ApiRig) -> None:
    await nul_rig.seed(HIGH_CONFIDENCE_DOC)
    answered = await post(
        nul_rig, "/rag/query", {"question": HIGH_CONFIDENCE_QUESTION, "thread_id": "f"}
    )
    trace_id = answered.json()["trace_id"]

    for field, changes in (
        ("comment", {"comment": "bad\x00"}),
        ("corrected_answer", {"corrected_answer": "bad\x00"}),
        ("trace_id", {"trace_id": "t\x00"}),
    ):
        body = {"trace_id": trace_id, "rating": "down", **changes}
        assert_rejected(await post(nul_rig, "/feedback", body), field)

    assert await nul_rig.container.feedback.list_for_tenant("tenant-a") == []
    good = await post(
        nul_rig, "/feedback", {"trace_id": trace_id, "rating": "down", "comment": "ok"}
    )
    assert good.status_code == 201


async def test_eval_run_with_nul_in_any_sample_field_is_422(nul_rig: ApiRig) -> None:
    for field, sample in (
        ("question", {"question": "q\x00"}),
        ("reference_answer", {"question": "q", "reference_answer": "r\x00"}),
        ("relevant_doc_ids", {"question": "q", "relevant_doc_ids": ["a\x00"]}),
    ):
        body = {"samples": [sample], "mode": "retrieval_only"}
        assert_rejected(await post(nul_rig, "/evals/run", body, **ADMIN), field)
    judge = {"samples": [{"question": "q"}], "use_llm_judge": True, "judge_alias": "j\x00"}
    assert_rejected(await post(nul_rig, "/evals/run", judge, **ADMIN), "judge_alias")


async def test_identity_claims_with_nul_are_401_not_500(nul_rig: ApiRig) -> None:
    headers = auth_header(user_id="al\x00ice")

    response = await nul_rig.client.post(
        f"{API}/rag/query", headers=headers, json={"question": "hello there"}
    )

    assert response.status_code == 401


# --- ingest ------------------------------------------------------------------------------------


async def test_ingest_rejects_nul_in_the_doc_id_and_the_filename_with_422(nul_rig: ApiRig) -> None:
    by_doc_id = await nul_rig.ingest(b"hello world text", doc_id="a\x00b")
    # httpx percent-encodes control characters in a filename, so send the raw multipart bytes
    boundary = "nulboundary"
    raw = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="classification"\r\n\r\ninternal\r\n'
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="a\x00b.txt"\r\n'
        "Content-Type: text/plain\r\n\r\nhello world text\r\n"
        f"--{boundary}--\r\n"
    ).encode("latin-1")
    by_filename = await nul_rig.client.post(
        f"{API}/rag/ingest",
        headers={**auth_header(), "Content-Type": f"multipart/form-data; boundary={boundary}"},
        content=raw,
    )

    assert_rejected(by_doc_id, "doc_id")
    assert_rejected(
        by_filename
    )  # the service's own check (a multipart filename is no schema field)
    await nul_rig.container.ingestion.wait_idle()
    assert await nul_rig.container.vectors.count("tenant-a") == 0


async def test_a_text_file_with_nul_bytes_is_ingested_with_the_nul_stripped(
    nul_rig: ApiRig,
) -> None:
    content = b"the retention\x00 policy keeps\x00 invoices for seven years"

    upload = await nul_rig.ingest(content)
    job = await nul_rig.client.get(
        f"{API}/rag/ingest/{upload.json()['job_id']}", headers=auth_header()
    )

    assert upload.status_code == 202 and job.json()["status"] == "completed", job.text
    assert job.json()["error"] is None and job.json()["chunk_count"] >= 1
    answered = await post(
        nul_rig, "/rag/query", {"question": HIGH_CONFIDENCE_QUESTION, "thread_id": "i"}
    )
    prompt = " ".join(str(m.content) for m in nul_rig.chat.calls[-1])
    assert answered.status_code == 200 and NUL not in prompt
    assert "the retention policy keeps invoices for seven years" in prompt


@pytest.mark.parametrize("name", ["data.csv", "notes.md", "data.json"])
async def test_every_text_format_with_embedded_nul_completes(nul_rig: ApiRig, name: str) -> None:
    bodies = {
        "data.csv": b"a,b\n1\x00,two\x00\n",
        "notes.md": b"# title\x00\nsome\x00 body text here",
        "data.json": b'{"key": "va\\u0000lue", "other": "plain text"}',
    }

    upload = await nul_rig.ingest(bodies[name], filename=name)
    job = await nul_rig.client.get(
        f"{API}/rag/ingest/{upload.json()['job_id']}", headers=auth_header()
    )

    assert job.json()["status"] == "completed", job.text


async def test_a_pdf_whose_extracted_text_contains_nul_is_ingested(nul_rig: ApiRig) -> None:
    pdf = pdf_with_text(b"BT /F1 12 Tf 72 700 Td (alpha\\000beta gamma delta) Tj ET")
    assert NUL in PdfReader(io.BytesIO(pdf)).pages[0].extract_text()  # the fixture is real

    upload = await nul_rig.ingest(pdf, filename="doc.pdf")
    job = await nul_rig.client.get(
        f"{API}/rag/ingest/{upload.json()['job_id']}", headers=auth_header()
    )

    assert job.json()["status"] == "completed", job.text
    assert job.json()["error"] is None


# --- backstop ----------------------------------------------------------------------------------


async def test_an_unstorable_text_error_that_escapes_a_service_is_a_422_not_a_500(
    nul_rig: ApiRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def explode(*args: Any, **kwargs: Any) -> Any:
        raise UnstorableTextError("DocumentService.get: argument doc_id contains NUL")

    monkeypatch.setattr(nul_rig.container.documents, "get", explode)

    response = await nul_rig.client.get(f"{API}/rag/documents/fine", headers=auth_header())

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"
    assert not re.search(r"doc_id|DocumentService", response.text)
