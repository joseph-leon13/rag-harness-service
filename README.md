# rag-harness-service

A multi-tenant retrieval-augmented question-answering service: FastAPI in front, a LangGraph
harness behind it, and an alias-based model gateway that runs on commercial AWS Bedrock and on
AWS GovCloud Bedrock (FIPS endpoints). Storage sits behind repository interfaces: the default is
in-memory (tests and quick local runs); `STORAGE_BACKEND=postgres` selects durable Postgres +
pgvector repositories, and `CHECKPOINTER=postgres` (a separate setting, default `memory`) selects
the LangGraph Postgres checkpointer. Set both for durability (see "Run with Docker").

## What this is

A portfolio project: **permission-aware retrieval built carefully, and measured honestly.** It is
not a product or a hosted service. The question it answers is how to let people ask questions of
documents they are allowed to see, and nothing else, without a hidden document ever influencing a
score, a citation, a count or an error message.

What is built today, and what is planned:

| Area | Status |
|---|---|
| Multi-tenant isolation (Postgres row-level security, per-transaction tenant setting) | Built |
| Clearance levels and per-document ownership | Built |
| LangGraph harness with human review of low-confidence answers, streaming, rewind | Built |
| Schema managed by Alembic, with drift gates ([ADR 0001](docs/adr/0001-alembic-and-sqlalchemy-core.md)) | Built |
| One model gateway (LiteLLM) with a free local-model profile | Planned |
| OpenTelemetry traces and metrics, durable uploads with retry | Planned |
| Published BEIR results, hybrid (BM25 + dense) retrieval | Planned |
| Role and attribute based access (RBAC and ABAC) compiled to one SQL predicate | Planned |

### Architecture

```mermaid
flowchart LR
    C[Client] -->|bearer token| API[FastAPI /api/v1]
    API --> H[LangGraph harness]
    H --> R[Retrieval]
    H --> M[Model gateway]
    R --> DB[(Postgres + pgvector)]
    API --> DB
    M --> B[Model provider]
    DB -.- RLS[Row-level security<br/>tenant + clearance]
```

### One question, end to end

```mermaid
sequenceDiagram
    participant U as User
    participant A as API
    participant G as Harness
    participant D as Postgres
    participant L as Model
    U->>A: POST /rag/query (token)
    A->>A: identity: tenant, user, clearance
    A->>G: question + identity
    G->>D: vector search inside the tenant transaction
    D-->>G: only rows this user may read
    G->>L: question + retrieved passages
    L-->>G: draft answer
    G->>G: check citations, score confidence
    alt confidence below threshold
        G-->>U: awaiting_approval (a reviewer resumes it)
    else
        G-->>U: answered, with citations
    end
```

### Why hidden documents stay hidden

Every database access runs inside one transaction helper that sets the tenant for row-level
security, so the database itself refuses rows from another tenant even if application code is
wrong. Clearance and ownership are applied in the same query, before ranking, so a document the
caller cannot read never reaches a score, a count or a citation. Another tenant's thread or
document returns the same `404` as one that does not exist.

### Where this is going

```mermaid
flowchart LR
    S[Service] -->|alias only, scoped key| GW[LiteLLM gateway]
    GW --> LO[Local models<br/>development]
    GW --> BR[Cloud models<br/>published results]
    S -.->|OTLP| OT[OpenTelemetry collector]
    GW -.-> OT
```

The service will name models by alias only; the gateway decides which model answers. Development
runs on free local models; published numbers come from the cloud models, and every result records
which model produced it. Nothing in this section is built yet.

### Results

No retrieval results are published yet. A table of BEIR scores (dense only, then hybrid, then with
and without permission filtering) will go here, including what did not help. Until it exists, no
quality claim is made.

Verified against **langgraph 1.2.25** (the version `uv.lock` resolves; check with
`uv run python -c "import importlib.metadata as m; print(m.version('langgraph'))"`).
Every runtime and dev dependency is pinned to an exact version in `pyproject.toml`
(`langgraph==1.2.25`) and locked in `uv.lock`; only the `uv_build` build backend is a range. The service relies on `interrupt()`, the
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

## Run with Docker

Prerequisites: Docker with Compose v2.24 or newer (`env_file` with `required: false`), and `uv`.
Everything runs under the fixed Compose project name `rag-harness`; the volume is
`rag-harness-pgdata` and the network `rag-harness-backend`.

```bash
uv run python scripts/make_dev_secrets.py   # secrets/* (kept if present) and .env.test
cp -n compose.env.example compose.env       # optional, non-secret app settings
docker compose --profile dev build
docker compose --profile dev up -d          # db -> migrate (one-shot) -> app
docker compose --profile dev ps -a          # migrate: Exited (0); app: healthy
curl -fsS 127.0.0.1:58000/api/v1/health
curl -fsS 127.0.0.1:58000/api/v1/ready
```

Profiles: `test` starts only the database (what the Postgres tests use); `dev` starts the
database, the `migrate` one-shot and the app. Published ports are bound to `127.0.0.1` only:
Postgres on `55432`, the app on `58000`. Put a TLS-terminating proxy in front for anything else.

**Migrations are an explicit step.** `rag-migrate` (the `migrate` service; `rag-migrate --check`
exits 1 if anything is pending) applies the Alembic revisions in
`src/rag_harness_service/migrations/versions/` and then the LangGraph checkpointer tables as the
owner role, under an advisory lock, one transaction per revision. Revisions are hand-written,
frozen and forward-only (a downgrade raises); a committed catalog snapshot
(`tests/fixtures/schema/schema_0002.json`) pins what revisions `0001` and `0002` must build. It
refuses a database it cannot classify: tables without a revision record or a revision this build
does not know. A database left by the earlier numbered-SQL runner (ledger `rag.schema_migrations`)
is adopted once, in place, and the report line says so: the ledger must hold exactly the known
rows with their names and checksums and the schema must have exactly the expected relations and
sweep function; then the matching revision is stamped and the old ledger dropped, under the same
lock, with no change to the schema or the data (a crash between the two steps heals on the next
run, and `--check` only reports the pending adoption). Any other legacy ledger (an edited file, an
unknown, missing or reordered row, an extra object) is refused with the reason, untouched. Adoption
trusts the ledger plus relation and function names: it does not re-check columns, indexes, grants
or policies, so a database edited by hand after the old runner built it would be stamped as
migrated. The full catalog comparison against the golden snapshot runs in the tests only. The app
never migrates: it verifies the recorded revision (`rag.alembic_version`) at startup, refuses to
start when behind (run `rag-migrate`) and warns when ahead. This keeps DDL-capable credentials
out of every app replica. Repositories use psycopg directly; SQLAlchemy Core and Alembic own the
schema and migrations only (see `docs/adr/0001-alembic-and-sqlalchemy-core.md`).

**Authoring a migration.** Revisions are hand-written: do not use `alembic revision --autogenerate`
output as is, because it cannot express row-level security, policies, functions or grants, and it
renders third-party column types that the revision import rules reject. Start from
`alembic revision --rev-id 000N -m slug` against a database at head (needs `MIGRATION_DATABASE_URL`
and the owner password; the raw CLI runs read-only), write the DDL by hand with explicit constraint
and index names, add the matching table to `migrations/schema.py`, and run the drift tests: they
compare the declared schema with the migrated database, pin the RLS policy on every tenant table, and
fail on a revision-id gap, a second head, or DDL outside `migrations/`. Never edit a merged revision;
add a new one. When a revision is released, append its file hash to the frozen list in
`tests/data/test_data_migration_revisions.py`. A new grant or function body needs a human review: no
test covers it automatically. Run `uv run lint-imports` for the module boundaries.

**Roles.** `rag_owner` owns the schema and is used only by `rag-migrate`. `rag_app` (member of
`rag_runtime`) is what the app connects as: not a superuser, no `BYPASSRLS`, not a member of an
owner role. That matters because table owners and superusers bypass row-level security, which is
what isolates tenants in the `rag` tables; the app refuses to start under such a role. The
`langgraph` checkpoint tables are **not** under row-level security (the library creates them):
`rag_app` can read and write all of them, and isolation there is only the
`tenant:sha256(user):thread` key that every access goes through. `postgres`
(superuser) exists only to bootstrap the empty volume (`docker/postgres/initdb/`).

**Secrets.** Passwords and the JWT secret are Compose secret files under `secrets/`, mounted at
`/run/secrets` and read through `RAG_SECRETS_DIR`; they never appear in `docker inspect` or an
image layer. The app mounts only `database_password` and `jwt_secret`; `migrate` mounts only the
owner password. File-sourced Compose secrets are bind mounts that ignore `mode`, `uid` and `gid`,
so `make_dev_secrets.py` writes the files 0644 inside a 0700 `secrets/` directory: the
directory protects them on the host, and the postgres (uid 999) and app (uid 10001) containers
can read them. Passwords are baked into the volume at first initialization, so the script never
overwrites an existing file. Only non-secret settings go through `compose.env`. The image runs as
UID 10001 with a root-owned, read-only virtualenv, a read-only root filesystem, a tmpfs `/tmp`,
all capabilities dropped and `no-new-privileges`.

**Durability and replicas.** Ingest jobs are durable rows with a lease that a heartbeat renews
(`INGEST_HEARTBEAT_SECONDS`). At startup and periodically a sweep marks jobs whose lease is at
least `INGEST_JOB_LEASE_SECONDS` stale as failed (`INGEST_INTERRUPTED`); the client resubmits,
which is idempotent for the default content-hash `doc_id`. Interrupted jobs are not resumed.
Per-thread locks are per process, so **run exactly one app replica** (or use sticky routing by
thread) until a cross-replica design exists. If you scale out, keep the connection budget:
`replicas * (DB_POOL_MAX_SIZE + CHECKPOINT_POOL_MAX_SIZE) + 10 <= max_connections` (100 in the
Compose database).

**Teardown (this project only).**

```bash
docker compose --profile dev --profile test down      # keeps the rag-harness-pgdata volume
docker compose --profile dev --profile test down -v   # ALSO deletes rag-harness-pgdata
```

Never run `docker volume prune` or `docker system prune` on a shared host: they remove
resources that belong to other projects.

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

The `admin` role (configurable with `ADMIN_ROLE`) is required for `PUT /flags/{name}`,
`POST /evals/run`, and the eval-candidate review routes (`GET /feedback/candidates`,
`POST /feedback/candidates/{id}/review`), which stay within the admin's own tenant. An admin may
also replace, delete or reclassify documents owned by someone else, but never beyond their own
clearance.

## API

All routes are under `/api/v1`. Everything except `GET /health` and `GET /ready` requires a
bearer token. The
interactive docs routes described above exist only in development and are unauthenticated
there. Errors always use the envelope `{"error": {"code", "message", "details"}}`; unexpected
failures are a `500` with no stack trace.

| Route | Purpose |
|---|---|
| `GET /health` | Liveness, environment, partition. No auth (so it discloses both). |
| `GET /ready` | Readiness: pings the database pool(s). No auth. `200`, or a bare `503` with no detail. |
| `POST /rag/query` | Answer a question. Returns `status` (`answered`, `awaiting_approval`, `declined`). |
| `POST /rag/query/stream` | Same, as server-sent events: `token`* then one `interrupt`, `final` or `error`. |
| `POST /rag/threads/{id}/resume` | Approve, decline or edit a question awaiting low-confidence review. |
| `POST /rag/threads/{id}/rewind` | Replay a checkpoint, or fork it with a new question. |
| `GET /rag/threads/{id}/checkpoints` | Checkpoint history, newest first. |
| `POST /rag/ingest` | Multipart upload (`file`, `classification`, optional `doc_id`). `202` with a job id. |
| `GET /rag/ingest/{job_id}` | Job status: `queued`, `running`, `failed`, `completed`. |
| `GET /rag/documents/{doc_id}` | A document the caller may read. `404` if absent or unreadable. |
| `PATCH /rag/documents/{doc_id}` | Reclassify. Owner or admin; lowering needs admin. Clearance still applies. |
| `DELETE /rag/documents/{doc_id}` | Delete (`204`). Owner or admin. |
| `POST /feedback` | Rate an answer; a corrected answer becomes a `pending_review` candidate. |
| `GET /feedback/candidates` | Admin. Pending eval candidates in the admin's tenant that they may read. |
| `POST /feedback/candidates/{id}/review` | Admin. Approve (adds an eval example) or reject; once only. |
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
| `STORAGE_BACKEND` / `CHECKPOINTER` | `memory` / `memory` | `memory` or `postgres`. Production refuses memory unless `ALLOW_EPHEMERAL_STORAGE=true`. |
| `ALLOW_EPHEMERAL_STORAGE` | `false` | Allow memory backends in production (data lost on restart). |
| `DATABASE_URL` | none | `postgresql://user@host:port/db`; required for the postgres backends. No password in the URL outside development. |
| `DATABASE_PASSWORD` | none | Env or the `database_password` secret file. |
| `RAG_SECRETS_DIR` | none | Process variable (not a setting): directory of secret files. The image sets `/run/secrets`. |
| `DB_POOL_MIN_SIZE` / `DB_POOL_MAX_SIZE` | `1` / `10` | Application pool. |
| `CHECKPOINT_POOL_MIN_SIZE` / `CHECKPOINT_POOL_MAX_SIZE` | `1` / `10` | Checkpointer pool (its own connections). |
| `DB_POOL_TIMEOUT_SECONDS` | `10` | Wait for a pooled connection. |
| `DB_STATEMENT_TIMEOUT_MS` | `30000` | Per-statement timeout on app connections. |
| `INGEST_MAX_ACTIVE_JOBS_PER_TENANT` | `4` | More active jobs for a tenant are `429`. |
| `INGEST_MAX_CONCURRENT_JOBS` | `2` | Concurrent ingest jobs per process. |
| `INGEST_JOB_LEASE_SECONDS` / `INGEST_HEARTBEAT_SECONDS` | `300` / `30` | Job lease and heartbeat; the lease must be at least 3x the heartbeat. |
| `MIGRATION_DATABASE_URL` / `MIGRATION_DATABASE_PASSWORD` | none | `rag-migrate` only: owner connection (password also via the `migration_database_password` secret file). |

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
- Documents have an owner (the first uploader). Replace, delete and reclassify are allowed for
  the owner or an admin; anyone else gets `403 DOCUMENT_OWNER_REQUIRED`. Reads stay governed by
  classification, which lives only on the document row so a reclassification applies to search
  immediately.
- Feedback is verified against the caller's own traces. A corrected answer is stored as
  `pending_review` and reaches the eval set only when an admin approves it (the review is a
  single compare-and-set, so it can be resolved once); the approval and the eval example are one
  transaction.
- Eval runs force HITL off and use a fresh `eval-<uuid>` thread per sample.
- GovCloud FIPS comes from botocore endpoint resolution (`use_fips_endpoint`), not a
  hard-coded URL. If botocore's ruleset has no FIPS endpoint for a region, the offline client
  test fails loudly; that is intended.
- The Postgres checkpointer uses a strict msgpack serializer, and the image also sets
  `LANGGRAPH_STRICT_MSGPACK=true`. Graph state is kept to safe types so strict mode is safe.

## License

MIT. See [LICENSE](LICENSE).

## Known gaps

Persistence and platform:

- The default backend is in-memory (lost on restart); use `STORAGE_BACKEND=postgres` and
  `CHECKPOINTER=postgres` for durability.
- Vector search is exact (filter, then rank) with no ANN index: correct at expected tenant
  sizes, but a scale path (HNSW/IVFFlat with partial indexes or partitioning) is future work,
  because approximate indexes filter after the index scan.
- Per-thread locks are per process: run one app replica (or use sticky routing) until a
  cross-replica lease/fencing design exists.
- An interrupted ingest job is marked failed (`INGEST_INTERRUPTED`) and must be resubmitted; it
  is not resumed, because that would need the raw upload stored durably.
- Checkpointed text is not scrubbed when a document is deleted or reclassified (the
  checkpointer's blob format is library-internal).
- Feature flags are durable and shared across replicas but remain global, not per tenant, and
  there is no separate platform-admin role.
- The eval dataset is written (with a human review step) but no eval run reads it yet.
- The Reducto parser is a stub. Episodic memory is recorded but not injected into prompts. The
  tools registry (per-tool required clearance) exists but is not wired into the graph.
- No OIDC/JWKS identity provider yet; only HS256. No rate limiting.
- FIPS through the LiteLLM proxy is the proxy's own configuration; this service cannot enforce it.

Authorization gaps (known, not fixed):

- Resume, replay and query on an existing thread reuse the checkpointed retrieved chunks and
  messages without re-checking the thread owner's CURRENT clearance. A user whose clearance was
  lowered after retrieval can still resume their own awaiting thread.
- The `409 doc_id is not available` on re-ingest tells a caller that a document with that id
  exists in their tenant at a classification they cannot read. With the default content-hash
  `doc_id` it also confirms that identical bytes were uploaded at a higher classification. A
  user with high clearance can also occupy a `doc_id` so lower-clearance users cannot use it.
- Checkpointed text survives a document delete, reclassification or clearance downgrade, and
  rewinding restores messages that compaction removed from the head state.
- Any admin-role token can toggle global flags for EVERY tenant.
- Card redaction is a heuristic. It redacts any run of adjacent digit groups (13 to 19 digits)
  that passes the Luhn check, taking the union of overlapping candidates, so it can over-redact
  long lists of short numbers by chance and it cannot catch obfuscated or spelled-out numbers.
  It is not a substitute for not sending card data to the service.
- `GET /health` discloses environment and partition without a token. The default `ENVIRONMENT`
  is `development`; set it explicitly in every deployment.
- Eval-candidate review checks only the classification of the retrieved chunks of the trace's own
  turn (`trace.max_classification`). An answer that drew on an earlier, higher-classified turn of
  the same thread, or on a document reclassified upward later, can still be shown to a reviewer
  with lower clearance. A thread-cumulative classification is future work.
- Checkpoints persist with no retention policy, including the up-to-50 `eval-<uuid>` threads each
  eval run creates.
- Row-level security is ENABLED, not FORCED. It protects tenants only while the startup role check
  holds, which is why the app refuses to start as an owner, superuser or BYPASSRLS role.
- If the `vector` extension is missing, startup reports "could not connect within Ns" (the
  pool's configure step fails) rather than the precise reason. A deployment that uses Postgres
  only for the checkpointer (`CHECKPOINTER=postgres`, `STORAGE_BACKEND=memory`) still needs the
  `rag` schema migrated and the `vector` extension, because startup runs the same role and
  schema verification.
- Text that cannot be stored is only partly covered. NUL (U+0000) is rejected or stripped at every
  edge and by a guard on every repository method. Lone UTF-16 surrogates (for example the JSON
  escape `\ud800` in an uploaded `.json` file, a JWT `sub`, or an unknown JSON key) are not
  handled: Postgres rejects them where the in-memory backend accepts them, so such input can fail
  a job or return a `500`.
- The NUL guard wraps only plain public coroutine methods defined on a repository class
  (async generators, sync methods and classmethods are skipped), and its source-scan gate uses the
  same rule. The LangGraph checkpointer is outside the guard: graph-state strings are safe only
  because each source is sanitized separately, so a new state field filled from a new external
  source must be sanitized by its author.
- Migration `0002` drops the old two-argument stale-job sweep function. An older app build running
  against a newer schema fails its sweep every tick (`UndefinedFunction`), so stuck jobs would
  fill the per-tenant cap and tenants would get `429`. Deploy the new image before, or together
  with, the migration.
- The stale-job sweep is the one cross-tenant write the app role can make. Its lease floor
  (30 seconds) is about the heartbeat interval, so a job that is heartbeated every 30 seconds can
  occasionally be old enough to be swept by a compromised app role; row-level security protects
  against a forgotten tenant predicate, not against a compromised app role.
- The `global_tx` source-scan gate matches the function name, not a direct
  `db.pool.connection()` call. Row-level security still fails closed for such a call.
- `GET /feedback/candidates` loads every pending candidate in the tenant and filters in Python:
  fine at expected sizes, unbounded in principle.
- The database bootstrap script passes role passwords as `psql -v` arguments, visible to `ps`
  inside the container during first initialization only.

Model gateway and configuration:

- Changing the embedding alias leaves old vectors from another model or dimension; search only
  compares same-model, same-dimension vectors, so queries answer "insufficient context" (now
  flagged with the `retrieval_stale_embeddings` execution mode) until documents are re-ingested.
- Model catalog, YAML and env overrides accept any model id string with no partition check.
  `BEDROCK_ENDPOINT_URL` has no https/FIPS validation, and `GATEWAY_BACKEND=litellm` is allowed
  on `aws-us-gov`.
- The Bedrock model ids in the catalog are **unverified**. Run `aws bedrock
  list-foundation-models` and `aws bedrock list-inference-profiles` in both partitions and
  correct them with `MODEL_CATALOG_PATH` or `MODEL_CATALOG_OVERRIDES`.

Ingestion and operations:

- Ingest is capped per tenant (`429`) and per process, but still shares the default thread
  executor with query-time embedding, so a burst of uploads can slow queries.
- The `MAX_UPLOAD_BYTES` cap applies after Starlette has spooled the request body. Cap request
  size at the proxy as well.
- Real Starlette client-disconnect cleanup of streams is only tested at the service-generator
  level, not through a live server.
- Unknown routes and methods use the error envelope with codes like `HTTP_404`.
