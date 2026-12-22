# API

Interactive docs (`/docs`) are served only when `ENVIRONMENT=development`.

All routes are under `/api/v1`. Everything except `GET /health` and `GET /ready` requires a
bearer token. The
interactive docs routes exist only in development and are unauthenticated there. Errors always use the envelope `{"error": {"code", "message", "details"}}`; unexpected
failures are a `500` with no stack trace.

| Route | Purpose |
|---|---|
| `GET /health` | Liveness and environment. No auth (so it discloses the environment). |
| `GET /ready` | Readiness: pings the database pool(s). No auth. `200`, or a bare `503` with no detail. |
| `POST /rag/query` | Answer a question. Returns `status` (`answered`, `awaiting_approval`, `declined`). |
| `POST /rag/query/stream` | Same, as server-sent events: `token`* then one `interrupt`, `final` or `error`. |
| `POST /rag/threads/{id}/resume` | Approve, decline or edit a question awaiting low-confidence review. |
| `POST /rag/threads/{id}/rewind` | Replay a checkpoint, or fork it with a new question. |
| `GET /rag/threads/{id}/checkpoints` | Checkpoint history, newest first. |
| `POST /rag/ingest` | Multipart upload (`file`, `classification`, optional `doc_id`, `department`, `region`, repeated `tags`). `202` with a job id. Attributes are validated like the token claims; malformed is `422`. |
| `GET /rag/ingest/{job_id}` | Job status: `queued`, `running`, `failed`, `completed`. |
| `GET /rag/documents/{doc_id}` | A document the caller may read. `404` if absent or unreadable. |
| `PATCH /rag/documents/{doc_id}` | Reclassify. Owner or admin; lowering needs admin. Clearance still applies. |
| `DELETE /rag/documents/{doc_id}` | Delete (`204`). Owner or admin. |
| `POST /feedback` | Rate an answer; a corrected answer becomes a `pending_review` candidate. |
| `GET /feedback/candidates` | Admin or auditor. Pending eval candidates in the caller's tenant whose thread sources the caller may read now. |
| `POST /feedback/candidates/{id}/review` | Admin. Approve (adds an eval example) or reject; once only. |
| `POST /evals/run` | Admin. Retrieval metrics and an optional LLM judge. |
| `GET /flags` | Current feature flags (needs `flags.read`: any role, including `platform_admin`). |
| `PUT /flags/{name}` | `platform_admin` only. Toggle an allowlisted flag. |

Write rule: a caller may only write what it can read (classification, department, region, tags
within its own scope). Widening an existing document (a lower classification, a dropped or changed
department or region, a removed gate tag) needs the admin's `document.widen` action. The default
`doc_id` derives from tenant, user and the bytes. An explicit `doc_id` that already exists replaces
the document if the caller can read it and is its owner or an admin; another reader gets `403`, and
a caller who cannot read it gets `409`.

Threads are bound to the (tenant, user) pair: the internal key is
`tenant:sha256(user_id)[:16]:thread_id`. Another tenant's thread, or another user's thread in the
same tenant, is a `404`, exactly like a thread that does not exist, and the same external
`thread_id` used by two users is two separate threads. Responses always carry the external id.

Chunks are re-retrieved on every turn; what carries over is the message history, the summary, and
the stored retrieved set on resume and replay. Query, stream, resume and rewind on a thread whose
source documents the caller can no longer read (deleted, reclassified up, re-scoped, or the
caller's clearance or attributes lowered) answer `409 THREAD_STALE` with one fixed body; start a
new thread. Retrieval diagnostics in responses carry no permission-violation counts and no
per-stage dropped counts (those stay in the internal log).

The review queue authorizes from the thread's cumulative source documents against the reviewer's
current visibility; the trace's `max_classification` is informational only.

The stream validates the request (alias, skill, thread state) before the first byte, so those
failures are real `4xx` responses, not in-band events. A failure after the stream has started is
an `error` event.
