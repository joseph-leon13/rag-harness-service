# rag-harness-service

A multi-tenant retrieval-augmented question-answering service: FastAPI in front, a LangGraph
harness behind it, and an alias-based model gateway that runs on commercial AWS Bedrock and on
AWS GovCloud Bedrock (FIPS endpoints). Phase 1 is the corrected foundation: everything is
in-memory behind repository interfaces so Phase 2 can swap in Postgres without touching callers.

Verified against **langgraph 1.2.25** (the version `uv.lock` resolves; check with
`uv run python -c "import importlib.metadata as m; print(m.version('langgraph'))"`).
The pin is `langgraph>=1.2.25,<1.3`. The service relies on `interrupt()`, the
`__interrupt__` key in `ainvoke` output, `astream(stream_mode=["updates", "messages"])` in the
default (v1) tuple format, and `aupdate_state(..., as_node=...)`. The canary test
`tests/harness/test_harness_langgraph_contract.py` fails loudly if an upgrade changes any of it.

## Run it

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env            # then set JWT_SECRET; empty values mean "use the default"
uv run uvicorn rag_harness_service.main:app --reload
```

Importing `rag_harness_service.main` builds the app, so a bad configuration (for example a weak
`JWT_SECRET` outside `ENVIRONMENT=development`) stops the process at startup. Interactive API
docs (`/docs`, `/redoc`, `/openapi.json`) are served only when `ENVIRONMENT=development`; they
are unauthenticated, so they return `404` in staging and production.

Tests and formatting:

```bash
uv run pytest
uv run ruff format
uv run ruff check
```

All tests use fake chat models and deterministic hashing embeddings: no network, no AWS.

## Authentication and a token-mint example

Identity comes only from a verified bearer JWT (HS256 in development; the `IdentityProvider`
interface leaves room for OIDC/JWKS). The service never reads tenant or clearance from request
headers; those come from the token claims: `sub` (user), `tenant_id`, `clearance` (the maximum
classification: `public < internal < confidential < restricted`), `roles` (list) and `exp`.
A missing or invalid token is `401` with `WWW-Authenticate: Bearer`.

Mint a development token (refuses outside `ENVIRONMENT=development`; reads `JWT_SECRET` from the
environment or `.env`; there is no fallback secret):

```bash
export JWT_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
TOKEN=$(uv run python scripts/mint_dev_token.py --tenant tenant-a --user alice \
  --clearance internal --roles admin)

curl -s localhost:8000/api/v1/health
curl -s -X POST localhost:8000/api/v1/rag/ingest -H "Authorization: Bearer $TOKEN" \
  -F file=@notes.txt -F classification=internal
curl -s -X POST localhost:8000/api/v1/rag/query -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' -d '{"question": "What is the retention policy?"}'
```

The `admin` role (configurable with `ADMIN_ROLE`) is required for `PUT /flags/{name}` and
`POST /evals/run`.

## API

All routes are under `/api/v1`. Everything except `GET /health` requires a bearer token. The
interactive docs routes described above exist only in development and are unauthenticated
there. Errors always use the envelope `{"error": {"code", "message", "details"}}`; unexpected
failures are a `500` with no stack trace.

| Route | Purpose |
|---|---|
| `GET /health` | Liveness, environment, partition. No auth (so it discloses both). |
| `POST /rag/query` | Answer a question. Returns `status` (`answered`, `awaiting_approval`, `declined`). |
| `POST /rag/query/stream` | Same, as server-sent events: `token`* then one `interrupt`, `final` or `error`. |
| `POST /rag/threads/{id}/resume` | Approve, decline or edit a question awaiting low-confidence review. |
| `POST /rag/threads/{id}/rewind` | Replay a checkpoint, or fork it with a new question. |
| `GET /rag/threads/{id}/checkpoints` | Checkpoint history, newest first. |
| `POST /rag/ingest` | Multipart upload (`file`, `classification`, optional `doc_id`). `202` with a job id. |
| `GET /rag/ingest/{job_id}` | Job status: `queued`, `running`, `failed`, `completed`. |
| `POST /feedback` | Rate an answer; a corrected answer becomes a `pending_review` candidate. |
| `POST /evals/run` | Admin. Retrieval metrics and an optional LLM judge. |
| `GET /flags` | Current feature flags. |
| `PUT /flags/{name}` | Admin. Toggle an allowlisted flag. |

Threads are bound to the (tenant, user) pair: the internal key is
`tenant:sha256(user_id)[:16]:thread_id`. Another tenant's thread, or another user's thread in the
same tenant, is a `404`, exactly like a thread that does not exist, and the same external
`thread_id` used by two users is two separate threads. Responses always carry the external id.

The stream validates the request (alias, skill, thread state) before the first byte, so those
failures are real `4xx` responses, not in-band events. A failure after the stream has started is
an `error` event.

## Configuration

Settings come from environment variables and `.env`. Names are case-insensitive. No credential
has a default. Outside `ENVIRONMENT=development`, `JWT_SECRET` must be a non-default secret of
at least 32 characters.

| Variable | Default | Meaning |
|---|---|---|
| `ENVIRONMENT` | `development` | `development`, `staging` or `production`. |
| `LOG_LEVEL` | `INFO` | Python logging level. |
| `JWT_SECRET` | none | HS256 signing secret. Unset in development means every token is rejected. |
| `JWT_AUDIENCE` / `JWT_ISSUER` | none | Checked when set. |
| `JWT_LEEWAY_SECONDS` | `30` | Clock-skew allowance (0-300). |
| `ADMIN_ROLE` | `admin` | Role name required for admin endpoints. |
| `AWS_PARTITION` | `aws` | `aws` or `aws-us-gov`. GovCloud forces FIPS and a `us-gov-*` region. |
| `AWS_REGION` | by partition | `us-east-1` or `us-gov-west-1` when unset. |
| `GATEWAY_BACKEND` | `bedrock_direct` | `bedrock_direct` or `litellm`. |
| `BEDROCK_ENDPOINT_URL` | none | Explicit endpoint override. In GovCloud supply a FIPS URL. |
| `BEDROCK_USE_FIPS` | by partition | Unset means true in `aws-us-gov`. `false` is refused there. |
| `LITELLM_BASE_URL` / `LITELLM_API_KEY` | none | Required base URL when `GATEWAY_BACKEND=litellm`. |
| `MODEL_CATALOG_PATH` | none | YAML catalog overriding the built-in alias to model-id table. |
| `MODEL_CATALOG_OVERRIDES` | `{}` | JSON, alias to model id, for the active partition. |
| `CHAT_ALIAS_FAST` | `fast` | Alias for compaction. |
| `CHAT_ALIAS_SYNTHESIS` | `smart` | Default alias for answers. |
| `EMBEDDING_ALIAS` | `embed` | Alias for embeddings. |
| `EVAL_JUDGE_ALIAS` | none | Chat alias for the LLM judge; use a stronger model than the one being judged. |
| `MODEL_TIMEOUT_SECONDS` | `60` | Read timeout per model call. |
| `MODEL_MAX_ATTEMPTS` | `3` | Total attempts per model call. |
| `RETRIEVAL_TOP_K` | `5` | Chunks retrieved per question. |
| `ENABLE_HITL_LOW_CONFIDENCE` | `true` | Deploy-time killswitch for the approval step. |
| `HITL_MIN_CONFIDENCE` | `0.35` | Cosine threshold below which a human reviews. **Calibrate it** (below). |
| `COMPACTION_TRIGGER_PAIRS` / `COMPACTION_KEEP_PAIRS` | `8` / `4` | History compaction; never splits a human/AI pair. |
| `MAX_UPLOAD_BYTES` | `20971520` | Larger uploads are `413`. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Chunking, in characters. |
| `EMBED_BATCH_SIZE` / `EMBED_CONCURRENCY` | `32` / `4` | Embedding batches and parallelism. |
| `ENABLE_REDUCTO` / `REDUCTO_API_KEY` | `false` / none | Reducto is a stub; blocked on GovCloud. |
| `EVAL_MAX_SAMPLES` | `50` | Cap per `/evals/run` request. |
| `BREAKER_FAILURE_THRESHOLD` / `BREAKER_RESET_SECONDS` | `5` / `30` | Circuit breaker per model alias. |
| `CHECKPOINTER` | `memory` | `postgres` is Phase 2 and is refused today. |
| `POSTGRES_DSN` | none | Phase 2. |

`.env.example` lists every variable with an empty value. `Settings` sets `env_ignore_empty=True`,
so an unedited copy loads and every empty variable falls back to its default (a test covers it).

## HITL threshold calibration warning

`HITL_MIN_CONFIDENCE` is a cosine-similarity threshold on the top retrieved chunk. **Score
distributions differ between embedding models and between versions of the same model.** A value
tuned for one model is meaningless for another: too high and nearly every question is paused for
review, too low and genuinely unsupported answers are never reviewed. The default `0.35` was
chosen for the test embeddings, not for any production model. Before relying on the approval
step, measure the score distribution of known-good and known-bad questions on your embedding
model and set the threshold from that. Re-measure whenever the embedding model or its version
changes. `ENABLE_HITL_LOW_CONFIDENCE=false` or the `hitl_low_confidence` flag turns the step off.

## Security notes

- Retrieval filters by tenant and by the caller's readable classifications **before** ranking.
- Retrieved text is redacted (card numbers pass a Luhn check; email and SSN) and wrapped in an
  explicit untrusted-data block in the prompt. Every `[doc_id]` the model cites is checked
  against the retrieved ids; the response reports `citations_verified` and the unknown ones.
  A `[1]`-style reference counts as unknown. That is conservative and deliberate.
- Re-ingesting an existing (tenant, `doc_id`) is guarded, both as a fast pre-check at submit and
  atomically under the repository lock: a caller who cannot read the existing document gets `409`
  (`doc_id is not available`, nothing about its classification); a caller who can read it may not
  lower its classification unless they hold the admin role (`403 DECLASSIFICATION_FORBIDDEN`).
  The default `doc_id` is a content hash, so uploading identical bytes under a lower label is
  caught by the same rule.
- Feedback is verified against the caller's own traces. A corrected answer is stored as
  `pending_review` and is never written to the eval set in Phase 1.
- Eval runs force HITL off and use a fresh `eval-<uuid>` thread per sample.
- GovCloud FIPS comes from botocore endpoint resolution (`use_fips_endpoint`), not a
  hard-coded URL. If botocore's ruleset has no FIPS endpoint for a region, the offline client
  test fails loudly; that is intended.
- When the Postgres checkpointer arrives, set `LANGGRAPH_STRICT_MSGPACK=true`. Graph state is
  kept to JSON-primitive types so strict mode is safe.

## License

MIT. See [LICENSE](LICENSE).

## Known gaps

Persistence and platform:

- Persistence is in-memory. Postgres/pgvector repositories and checkpointer are Phase 2.
- Per-thread locks and ingestion tasks are in-process and are lost on restart; an ingest job
  that was running at shutdown is marked failed, not resumed.
- Feature flags are global to the process, not per tenant, and are not shared across replicas.
- The Reducto parser is a stub. Episodic memory is recorded but not injected into prompts. The
  tools registry (per-tool required clearance) exists but is not wired into the graph.
- No OIDC/JWKS identity provider yet; only HS256. No rate limiting.
- FIPS through the LiteLLM proxy is the proxy's own configuration; this service cannot enforce it.

Authorization gaps (known, not fixed):

- Resume, replay and query on an existing thread reuse the checkpointed retrieved chunks and
  messages without re-checking the thread owner's CURRENT clearance. A user whose clearance was
  lowered after retrieval can still resume their own awaiting thread.
- Documents have no owner. Any user whose clearance covers an existing document may replace it
  with the same or a higher classification (see the ingest policy above), including a colleague
  who did not upload it.
- The `409 doc_id is not available` on re-ingest tells a caller that a document with that id
  exists in their tenant at a classification they cannot read. With the default content-hash
  `doc_id` it also confirms that identical bytes were uploaded at a higher classification. A
  user with high clearance can also occupy a `doc_id` so lower-clearance users cannot use it.
- Chunks keep the classification they had at ingest. Checkpointed text survives a document
  delete, reclassification or clearance downgrade, and rewinding restores messages that
  compaction removed from the head state.
- Any admin-role token can toggle global flags for EVERY tenant.
- Feedback `comment` and `corrected_answer` are not PII-redacted.
- Card redaction is a heuristic. It redacts any run of adjacent digit groups (13 to 19 digits)
  that passes the Luhn check, taking the union of overlapping candidates, so it can over-redact
  long lists of short numbers by chance and it cannot catch obfuscated or spelled-out numbers.
  It is not a substitute for not sending card data to the service.
- `GET /health` discloses environment and partition without a token. The default `ENVIRONMENT`
  is `development`; set it explicitly in every deployment.

Model gateway and configuration:

- Changing the embedding alias leaves old vectors of another dimension; in-memory search silently
  skips them, so queries answer "insufficient context" until documents are re-ingested.
- Aliases are not validated at startup: a bad `EMBEDDING_ALIAS` or `CHAT_ALIAS_*` surfaces as a
  `422` on requests, and a bad `CHAT_ALIAS_FAST` silently disables compaction.
- Model catalog, YAML and env overrides accept any model id string with no partition check.
  `BEDROCK_ENDPOINT_URL` has no https/FIPS validation, and `GATEWAY_BACKEND=litellm` is allowed
  on `aws-us-gov`.
- The Bedrock model ids in the catalog are **unverified**. Run `aws bedrock
  list-foundation-models` and `aws bedrock list-inference-profiles` in both partitions and
  correct them with `MODEL_CATALOG_PATH` or `MODEL_CATALOG_OVERRIDES`.

Ingestion and operations:

- Ingest has no queue cap or per-tenant limit and shares the default thread executor with
  query-time embedding, so a burst of uploads can slow queries.
- The `MAX_UPLOAD_BYTES` cap applies after Starlette has spooled the request body. Cap request
  size at the proxy as well.
- Real Starlette client-disconnect cleanup of streams is only tested at the service-generator
  level, not through a live server.
- Unknown routes and methods use the error envelope with codes like `HTTP_404`.
