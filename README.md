# rag-harness-service

[![CI](https://github.com/joseph-leon13/rag-harness-service/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/joseph-leon13/rag-harness-service/actions/workflows/ci.yml)

A multi-tenant retrieval-augmented question-answering service: FastAPI in front, a LangGraph
harness behind it, and a single model path: every chat and embedding call goes through a LiteLLM
Gateway by alias ([ADR 0002](docs/adr/0002-litellm-gateway-is-the-only-model-path.md)). The Gateway
holds the model ids and the provider credentials; the service holds a scoped key. Storage sits
behind repository interfaces: the default is in-memory (tests and quick local runs);
`STORAGE_BACKEND=postgres` selects durable Postgres + pgvector repositories, and
`CHECKPOINTER=postgres` (a separate setting, default `memory`) selects the LangGraph Postgres
checkpointer. Set both for durability (see "Run with Docker").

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
| One model gateway (LiteLLM), alias-only, scoped key, with a free local-model profile ([ADR 0002](docs/adr/0002-litellm-gateway-is-the-only-model-path.md)) | Built; run end to end against local models, two checklist items open (see the ADR) |
| Durable uploads: resume after a crash, retry of transient failures | Built |
| OpenTelemetry traces and metrics, with a collector, trace viewer and metrics store in Compose | Built |
| Hybrid (BM25 + dense) retrieval, measured before and after on SciFact (see "Results") | Built, on by default |
| Published BEIR results across more datasets, with cloud models | Planned |
| Role and attribute based access (RBAC and ABAC) compiled to one SQL predicate | Built and measured ([ADR 0004](docs/adr/0004-one-compiled-visibility-predicate.md)) |

### Architecture

```mermaid
flowchart LR
    C[Client] -->|bearer token| API[FastAPI /api/v1]
    API --> H[LangGraph harness]
    H --> R[Retrieval]
    H --> M[LiteLLM Gateway<br/>aliases, scoped key]
    R --> DB[(Postgres + pgvector)]
    API --> DB
    M --> B[Local or cloud models]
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
caller cannot read never reaches a score, a count or a citation. Another tenant's thread, job or
document returns the same `404` as one that does not exist. Inside a tenant, a document the caller
may not read, another user's thread and a review candidate whose sources the caller may not read
are byte-identical to a missing one too (status, headers and body; a test enumerates every
id-bearing operation). The exception is job status: any user of a tenant who holds a job id can
read it (see "Authorization gaps"). The design, how it is tested and the alternatives declined are in
[ADR 0004](docs/adr/0004-one-compiled-visibility-predicate.md).

### Where this is going

```mermaid
flowchart LR
    S[Service] -.->|OTLP| OT[OpenTelemetry collector]
    GW[LiteLLM Gateway] -.-> OT
```

The Gateway and the alias-only model path are built (see "Model gateway" below) and have run end
to end against free local models; published numbers are meant to come from cloud models, and every
benchmark result must record which model produced it. The service and the Gateway emit
OpenTelemetry traces and metrics to a collector in Compose, viewed in Jaeger and Prometheus (see
"Telemetry").

### Results

Retrieval before and after hybrid search, measured with `rag-eval` on the service's own retrieval
(memory backend, embedding alias `embed` served by `openai/bge-m3`). These are development figures
from a local model, not published benchmark results.

| Dataset (test split) | Queries | Dense only | Keyword only (BM25) | Hybrid (RRF) | Hybrid minus dense, 95% CI |
| --- | --- | --- | --- | --- | --- |
| SciFact, nDCG@10 | 300 | 0.644 | 0.665 | **0.715** | +0.071 [+0.042, +0.101] |
| SciFact, Recall@10 | 300 | 0.771 | 0.788 | **0.837** | +0.066 [+0.035, +0.102] |
| Synthetic multi-tenant, nDCG@10 | 24 of 54 | 0.920 | 0.985 | **0.985** | +0.065 [+0.008, +0.129] |

Hidden-document leaks and permission violations were zero in every run. Adding the permission filter
later changed none of the 1,062 per-query results and caused no measurable slowdown on Postgres
([details and limits](benchmarks/baselines/README.md#before-and-after-permission-filtering-2026-12-21)).

- **The decision was registered first.** `benchmarks/decision_rules.yaml` (adopt if nDCG@10 rises
  by at least 0.01 with a confidence interval above zero, no dataset drops by more than 0.02, and
  zero leaks; thresholds still provisional) was committed before any hybrid run. SciFact is the
  registered dataset; the rules returned **ADOPT**.
- **The keyword leg behaves like standard BM25.** Keyword-only SciFact scores 0.665, in line with
  the published BEIR BM25 figure (0.665) and inside the pre-registered band [0.615, 0.715]. The
  exact match is partly coincidence: BEIR scored whole documents in Elasticsearch, while this
  scores chunks with the service's own analyzer.
- **Tuning used the train split only.** rrf_k was chosen from {10, 20, 40, 60, 100} on SciFact
  train (best 10) and frozen in `benchmarks/configs/hybrid_rrf.yaml` before the single test run.

What did not help, or is not settled:

- **Some queries got worse.** On SciFact, hybrid lowered nDCG@10 on 37 of 300 queries and raised
  it on 75 (188 unchanged). On 15 of the 37, dense-only had the right answer at rank 1; the worst
  fell from 1.0 to 0.39. Fusion can lift a keyword match above the right answer.
- **Tuning moved little.** Train nDCG@10 ranged from 0.731 to 0.742 across rrf_k; the best value
  is the smallest in the grid, and the grid was not extended below 10. candidate_k had no effect,
  because each leg already fetches 200 candidates.
- **The synthetic set is near its ceiling.** Keyword-only already matches hybrid there, and 24
  answerable questions give a wide interval; it is not part of the registered decision.
- **One dataset is not a general claim.** SciFact rewards exact scientific terms, where keyword
  search is strong. Other domains (FiQA, NFCorpus) are not measured yet.

- **These runs used the in-memory backend.** The Postgres keyword search is a separate
  implementation; its contract tests check its scores against the same reference within 1e-9
  relative, and an eval test checks its metrics against the memory backend within 1e-9, both on
  small fixtures. These figures were not produced on Postgres. The dense baseline predates the
  chunking change; default chunking is byte-identical (a golden test pins it), so the comparison is
  like for like.

Hybrid is **on by default** with the measured fusion (rrf_k 10, 200 candidates per leg).
`RETRIEVAL_LEXICAL_ENABLED=false` restores dense-only retrieval exactly. The frozen runs are in
`benchmarks/baselines/`.

Verified against **langgraph 1.2.25** (the version `uv.lock` resolves; check with
`uv run python -c "import importlib.metadata as m; print(m.version('langgraph'))"`).
Every runtime and dev dependency is pinned to an exact version in `pyproject.toml`
(`langgraph==1.2.25`) and locked in `uv.lock`; only the `uv_build` build backend is a range. The service relies on `interrupt()`, the
`__interrupt__` key in `ainvoke` output, `astream(stream_mode=["updates", "messages"])` in the
default (v1) tuple format, and `aupdate_state(..., as_node=...)`. The canary test
`tests/harness/test_harness_langgraph_contract.py` fails loudly if an upgrade changes any of it.

## Run it

### Try it without any accounts

With Docker (Compose v2.24.4 or newer) and [uv](https://docs.astral.sh/uv/); no API key or GPU:

```bash
uv run python scripts/demo.py          # build, start, ingest, ask as two users
uv run python scripts/demo.py --down   # remove the demo's containers and volumes
```

**The models are fake.** A deterministic stand-in behind the real Gateway quotes whatever passages
were retrieved, so this shows the plumbing and the permissions, not answer quality. One user gets
the restricted documents in the answer and citations; for the other they leave no trace, and
fetching one returns the same `404` as a missing document. The demo is a separate Compose project
(`rag-harness-demo`, app on `127.0.0.1:58100`) that shares only the `secrets/` directory with your
normal stack.

### Run the app yourself

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env            # then set JWT_SECRET, GATEWAY_BASE_URL and GATEWAY_API_KEY
uv run uvicorn rag_harness_service.main:app --reload
```

Importing `rag_harness_service.main` builds the app, so a bad configuration (for example a weak
`JWT_SECRET` outside `ENVIRONMENT=development`) stops the process at startup. So does a missing
`GATEWAY_BASE_URL` or `GATEWAY_API_KEY`, in every environment, and a Gateway that fails
verification (see "Model gateway"): the app needs a running Gateway. Start one with the Compose
`gateway` profile below (it listens on `127.0.0.1:54000`; the scoped key is the content of
`secrets/gateway_api_key`), or use `docker compose --profile dev up` to run everything. Interactive API
docs (`/docs`, `/redoc`, `/openapi.json`) are served only when `ENVIRONMENT=development`; they
are unauthenticated, so they return `404` in staging and production.

Tests and formatting:

```bash
uv run pytest
uv run ruff format
uv run ruff check
```

The default test run uses fake chat models and deterministic hashing embeddings: no network, no
model provider, no Gateway (the marker-gated live Gateway smoke tests are skipped; see "Testing the
gateway").

### Continuous integration

`.github/workflows/ci.yml` runs three jobs on push to `main` and on pull requests: `lint`
(`ruff format --check`, `ruff check`, `lint-imports`), `unit` (`pytest -m "not postgres"`), and
`postgres`. The postgres job starts a service container from the same pinned pgvector image as
`docker-compose.yml`, bootstraps the throwaway roles and `rag_test` database, then runs the
Postgres-marked tests; the migration step is done by the tests themselves.

## Run with Docker

Prerequisites: Docker with Compose v2.24 or newer (`env_file` with `required: false`), and `uv`.

**You bring the models.** Every model call goes through the Gateway, so nothing answers until the
Gateway has an upstream. The default config expects OpenAI-compatible servers you run (a chat model
and an embedding model; see `gateway.env.example`). To use a cloud provider instead, adapt
`docker/litellm/config.bedrock.example.yaml` with your own credentials; that example is untested.
To try the stack without any of that, see "Try it without any accounts" above.
Everything runs under the fixed Compose project name `rag-harness`; the volumes are
`rag-harness-pgdata` and `rag-harness-gwdata`, and the networks `rag-harness-backend`,
`rag-harness-gatewayfront` and `rag-harness-gatewaydb`.

```bash
uv run python scripts/make_dev_secrets.py   # secrets/* (kept if present) and .env.test
cp -n gateway.env.example gateway.env       # where the Gateway finds the local model servers
cp -n compose.env.example compose.env       # optional, non-secret app settings
docker compose --profile dev build
docker compose --profile dev up -d          # db -> migrate; gateway-db -> gateway -> gateway-bootstrap; then app
docker compose --profile dev ps -a          # migrate, gateway-bootstrap: Exited (0); the rest: healthy
curl -fsS 127.0.0.1:58000/api/v1/health
curl -fsS 127.0.0.1:58000/api/v1/ready
```

Profiles:

- `test` starts only the database (what the Postgres tests use).
- `gateway` starts the Gateway alone: `gateway-db`, `gateway` and `gateway-bootstrap`, which is
  what the smoke tests use. Run this way, the Gateway logs that it cannot reach the collector; its
  requests are not affected.
- `observability` starts the telemetry stack: `otel-collector`, `jaeger` and `prometheus`.
- `dev` starts everything.

Published ports are bound to `127.0.0.1` only:

| Service | Port |
| --- | --- |
| Postgres | `55432` |
| App | `58000` |
| Gateway | `54000` |
| Jaeger UI | `56686` |
| Prometheus | `59090` |

Put a TLS-terminating proxy in front for anything else. The Gateway and the collector are reached
over plain `http` on private Compose networks, so those hops are not encrypted.

**Migrations are an explicit step.** `rag-migrate` (the `migrate` service; `rag-migrate --check`
exits 1 if anything is pending) applies the Alembic revisions in
`src/rag_harness_service/migrations/versions/` and then the LangGraph checkpointer tables as the
owner role, under an advisory lock, one transaction per revision. Revisions are hand-written,
frozen and forward-only (a downgrade raises); a committed catalog snapshot
(`tests/fixtures/schema/schema_0006.json`) pins what the revisions up to `0006` must build. It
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
image layer. The app mounts only `database_password`, `jwt_secret` and the scoped `gateway_api_key`; `migrate`
mounts only the owner password. File-sourced Compose secrets are bind mounts that ignore `mode`, `uid` and `gid`,
so `make_dev_secrets.py` writes the files 0644 inside a 0700 `secrets/` directory: the
directory protects them on the host, and the postgres (uid 999) and app (uid 10001) containers
can read them. Passwords are baked into the volume at first initialization, and the Gateway salt
key must not change once the Gateway has used it, so the script never overwrites an existing file.
It also creates the Gateway keys and two fixed placeholder upstream keys (not secrets: the
Gateway requires some key string for an OpenAI-compatible server). Only non-secret settings go
through `compose.env` and `gateway.env`. The image runs as
UID 10001 with a root-owned, read-only virtualenv, a read-only root filesystem, a tmpfs `/tmp`,
all capabilities dropped and `no-new-privileges`.

**Model gateway.** Compose runs a LiteLLM Gateway (`gateway`, image pinned by tag and digest) with
its own Postgres (`gateway-db`) and a one-shot `gateway-bootstrap` that registers the scoped keys of
`docker/litellm/keys.yaml`. The `gateway` and `gateway-db` services share the internal
`gatewaydb` network, so the Gateway cannot reach the tenant database and the app cannot reach
`gateway-db`; the app and the Gateway share `gatewayfront`. Only `gateway` and `gateway-bootstrap`
mount the master key; the app holds a key limited to the aliases `fast`, `smart` and `embed`,
three routes and a budget. The Gateway runs with a read-only root, all capabilities dropped and
`no-new-privileges`. Provider credentials would exist only in `gateway`.

The Gateway is configured by `docker/litellm/config.yaml`, the only place model ids live. Its
default is the **local profile**: all three aliases point at OpenAI-compatible servers on the host,
with the base URLs in `gateway.env` (copy `gateway.env.example`). The served model names (a Qwen
chat model, `Qwen3.8-27B-NVFP4`, and `bge-m3`) were checked against real servers; the checklist in
ADR 0002 records what was run. `pytest -m upstream` repeats the real-model checks once the models
are up. A cloud configuration exists only as an untested, unmounted example
(`docker/litellm/config.bedrock.example.yaml`).

*Which model answered.* The response body names only the alias, and the service key cannot read
the Gateway's model list. Every Gateway response does carry `x-litellm-model-group`,
`x-litellm-model-id` and `x-litellm-model-name` (e.g. `embed`, `embed-local-1`, `openai/bge-m3`).
The client records these from every real response inside `record_served_models()`. A benchmark
run manifest requires the resulting `served_models` list, so a result cannot be stored without
naming its models, and an alias answered by two deployments shows up as two entries.

*Reachability.* Inside the Gateway container `127.0.0.1` is the container itself. The example URLs
use `host.docker.internal`, which Compose maps to the host gateway address. That reaches a server
published on the host's bridge address or on `0.0.0.0`, but **not one published only on the
host's `127.0.0.1`** (the usual loopback-only port mapping); the symptom is upstream errors on the
first call. For models on another machine, `gateway.env.example` shows the tested setup: an SSH
tunnel bound to the host's Docker bridge address.

*Rebuild after changing `src/`.* `gateway-bootstrap` runs from the app image, so its code is baked
in at build time: run `docker compose build app` (one image serves `migrate`, `gateway-bootstrap`
and `app`) before bringing the stack up, or it runs the previous version of itself.

At startup the app verifies the Gateway and refuses to start unless readiness reports a healthy
Gateway with a connected database and a version, and the key's model list contains every
configured alias. Failed model calls are classified (`server`, `throttled`, `timeout`,
`rejected`, `malformed`, `unknown`, `unreachable`) and answered as `502 UPSTREAM_MODEL_ERROR`;
the kind is in the log. Each call carries the request's trace id in `x-litellm-trace-id`. Design
and residuals: [ADR 0002](docs/adr/0002-litellm-gateway-is-the-only-model-path.md).

**Durability and replicas.** Ingest jobs are durable rows with a lease that a heartbeat renews
(`INGEST_HEARTBEAT_SECONDS`). The raw upload is stored in Postgres (`rag.ingest_uploads`, under
the same tenant RLS) before the service replies 202, and deleted when the job completes or fails.
A job whose lease is at least `INGEST_JOB_LEASE_SECONDS` stale (the process died, or shut down
mid-job: shutdown no longer fails jobs) is claimed by the next start or another replica and
resumed from the stored bytes, at most `INGEST_MAX_RECOVERIES` times, `INGEST_RECOVERY_BATCH` per
pass. The resumed job runs with the submitter's clearance, roles and attributes as of submit time,
bounded by the submitting token's expiry: a resume past it is refused (`INGEST_AUTHORITY_EXPIRED`)
and its stored bytes are dropped. Only a job without stored bytes, or one that has used its recoveries, is marked failed
(`INGEST_INTERRUPTED`, once 1.5 times the lease has passed, so a job that turns stale while a pass
is resuming others is claimed next time rather than failed); the client then resubmits, which is
idempotent for the default `doc_id` (a hash of tenant, user and the bytes).

**Retry.** Within one run, a transient failure re-runs the whole job, up to
`INGEST_RETRY_MAX_ATTEMPTS` attempts with exponential backoff and jitter
(`INGEST_RETRY_BASE_SECONDS` doubling, capped at `INGEST_RETRY_MAX_SECONDS`). Transient means a
model call that timed out, could not connect, was throttled, got a 5xx or hit an open breaker, or a
database blip (a lost connection, a serialization failure or deadlock, an admin shutdown, a
statement timeout, no free pool connection; decided by SQLSTATE class). Anything else, such as an
unsupported file, a rejected request or a constraint violation, fails at once. The job stays
`running` while it waits, so its lease is kept; there is no separate `retrying` status, and the
attempt count appears only in the log and in a failed job's error (`after N attempts`). A resumed
job starts a fresh attempt budget, so one upload gets at most
`(INGEST_MAX_RECOVERIES + 1) * INGEST_RETRY_MAX_ATTEMPTS` attempts. While the embedding breaker
is open, a retry first waits until the breaker lets a probe through, then backs off, so a 30 s
breaker does not use up the 5 s and 10 s retries (that wait comes on top of the backoff cap). Job status writes retry database blips the same
way. A `completed` write that cannot be made does not fail the job: it is left for recovery, which
re-runs it (the store step replaces the same chunks). Only if that keeps failing past
`INGEST_MAX_RECOVERIES` does the sweep mark it `failed` (`INGEST_INTERRUPTED`); its stored chunks
stay, so check the document list before submitting it again.
Per-thread locks are per process, so **run exactly one app replica** (or use sticky routing by
thread) until a cross-replica design exists. If you scale out, keep the connection budget:
`replicas * (DB_POOL_MAX_SIZE + CHECKPOINT_POOL_MAX_SIZE) + 10 <= max_connections` (100 in the
Compose database).

**Teardown (this project only).**

```bash
docker compose --profile dev --profile test down      # keeps the rag-harness-pgdata and -gwdata volumes
docker compose --profile dev --profile test down -v   # ALSO deletes both (Gateway keys and spend too)
```

Never run `docker volume prune` or `docker system prune` on a shared host: they remove
resources that belong to other projects.

## Authentication and a token-mint example

Identity comes only from a verified bearer JWT (HS256 in development; the `IdentityProvider`
interface leaves room for OIDC/JWKS). The service never reads tenant or clearance from request
headers; those come from the token claims: `sub` (user), `tenant_id`, `clearance` (the maximum
classification: `public < internal < confidential < restricted`), `roles` (list) and `exp`.
Optional attribute claims: `department` and `region` (a string or a list of strings) and `tags`
(a list). Each value must match `^[a-z0-9][a-z0-9._-]{0,63}$`, at most 32 per claim; anything
malformed is `401`. Documents and ingest jobs carry the same three attributes; visibility is
enforced the same way on both backends by the policy (`AUTHZ_POLICY`), and an attribute-free
document is visible exactly as before. The ingest form sets them (see "API").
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

Roles gate actions; they never change which documents a caller may read (that is clearance).
Every operation needs one action, granted by the roles in the token (policy `AUTHZ_POLICY`,
built-in `builtin:default`):

| Role | May |
| --- | --- |
| `reader` | Query, stream, resume, rewind, list checkpoints, read documents, submit feedback, read flags. |
| `editor` | Everything `reader` can, plus ingest, job status, and reclassify or delete documents (ownership still applies). |
| `auditor` | Everything `reader` can, plus listing the review queue (read-only governance); deciding needs `admin`. |
| `admin` (the claim name is `ADMIN_ROLE`) | Everything `editor` can, plus `POST /evals/run`, the review routes (`GET /feedback/candidates`, `POST /feedback/candidates/{id}/review`), and replacing, deleting or reclassifying other users' documents, never beyond the admin's own clearance, and `document.widen` (below). All within the admin's own tenant. |
| `platform_admin` | Operator role: read and toggle feature flags (`PUT /flags/{name}`) and nothing else. |

A token with no recognised role is treated as `editor` (the behaviour before roles existed). A
refused action is `403` with code `FORBIDDEN` and message `action not permitted`. Tenant admins
can no longer toggle flags.

## API

All routes are under `/api/v1`. Everything except `GET /health` and `GET /ready` requires a
bearer token. The
interactive docs routes described above exist only in development and are unauthenticated
there. Errors always use the envelope `{"error": {"code", "message", "details"}}`; unexpected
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
| `ADMIN_ROLE` | `admin` | Token role claim that grants the policy's `admin` role. |
| `AUTHZ_POLICY` | `builtin:default` | Authorization policy: a built-in name or a path to a policy YAML (roles, their actions, visibility rules). An invalid policy stops startup. |
| `GATEWAY_BASE_URL` | none | OpenAI-compatible base of the Gateway, e.g. `http://gateway:4000/v1` (set with `GATEWAY_API_KEY`; plain http only for loopback or a single-label host name). Required to start the service. |
| `GATEWAY_API_KEY` | none | Scoped virtual key (env or the `gateway_api_key` secret file). |
| removed names | refused | `AWS_PARTITION`, `GATEWAY_BACKEND`, `BEDROCK_ENDPOINT_URL`, `BEDROCK_USE_FIPS`, `LITELLM_BASE_URL`/`LITELLM_API_KEY`, `MODEL_CATALOG_*` and `ENABLE_REDUCTO`/`REDUCTO_API_KEY` stop startup when set and non-empty, so a stale `.env` cannot look as if it still works. The FIPS and partition ones point at [ADR 0003](docs/adr/0003-fips-and-govcloud-not-configured-here.md). `AWS_REGION` is ignored. |
| `LANGSMITH_TRACING`, `LANGCHAIN_TRACING_V2` and similar | refused | Not settings: a truthy value stops startup, because ambient LangChain tracing would send every prompt (which holds tenant documents) to a third party. Tracing is forced off for the process. |
| `CHAT_ALIAS_FAST` | `fast` | Alias for compaction. |
| `CHAT_ALIAS_SYNTHESIS` | `smart` | Default alias for answers. |
| `EMBEDDING_ALIAS` | `embed` | Alias for embeddings. |
| `EMBEDDING_DIMENSIONS` | none | Vector width the Gateway returns (1 to 16000); sent with each call when set, and every response is checked against it. |
| `EMBEDDING_QUERY_PREFIX` / `EMBEDDING_DOCUMENT_PREFIX` | empty | Text prepended to queries and to documents, for models that need it (at most 512 characters; double-quote a value to carry `\n`). |
| `CHAT_ALIASES_ALLOWED` | none | Comma-separated extra chat aliases a request may name. The three configured chat roles are always allowed. |
| `EVAL_JUDGE_ALIAS` | none | Chat alias for the LLM judge; use a stronger model than the one being judged. |
| `MODEL_TIMEOUT_SECONDS` | `60` | Read timeout per model call. |
| `MODEL_MAX_ATTEMPTS` | `3` | Total attempts per model call. |
| `RETRIEVAL_TOP_K` | `5` | Chunks retrieved per question. |
| `RETRIEVAL_LEXICAL_ENABLED` | `true` | Hybrid retrieval (dense + BM25, RRF fusion). `false` restores dense-only retrieval exactly; with it off, the fusion, BM25 and candidate settings are ignored (dense-only uses the baseline values). |
| `RETRIEVAL_RRF_K` / `RETRIEVAL_CANDIDATE_K` | `10` / `200` | RRF constant and candidates per leg: the measured setting. Used only while a second leg is on. |
| `ENABLE_HITL_LOW_CONFIDENCE` | `true` | Deploy-time killswitch for the approval step. |
| `HITL_MIN_CONFIDENCE` | `0.35` | Cosine threshold below which a human reviews. **Calibrate it** (below). |
| `COMPACTION_TRIGGER_PAIRS` / `COMPACTION_KEEP_PAIRS` | `8` / `4` | History compaction; never splits a human/AI pair. |
| `MAX_UPLOAD_BYTES` | `20971520` | Larger uploads are `413`. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Chunking, in characters. |
| `EMBED_BATCH_SIZE` / `EMBED_CONCURRENCY` | `32` / `4` | Embedding batches and parallelism. |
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

The alias, the dimensions and both prefixes together form the **embedding identity** stored with
every chunk: change any of them and existing chunks are stale until re-ingested (see "Known gaps").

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
changes. Under hybrid retrieval the confidence is still the dense cosine, but it is the maximum
over the FUSED top-k, which can be lower than the dense-only top-1 (fusion can push the best
dense chunk out of the top-k). A threshold calibrated on dense-only retrieval may therefore pause
more turns; recalibrate it on hybrid. `ENABLE_HITL_LOW_CONFIDENCE=false` or the `hitl_low_confidence` flag turns the step off.

## Telemetry

The service emits OpenTelemetry traces and metrics, exported over OTLP/HTTP to
`TELEMETRY_OTLP_ENDPOINT` when it is set (nothing is exported otherwise). In Compose, the app and
the Gateway both send to `otel-collector`. The collector forwards traces to Jaeger
(`http://127.0.0.1:56686`) and metrics to Prometheus (`http://127.0.0.1:59090`).

- **Network.** The app and the Gateway can reach only the collector, and only the collector can
  reach Jaeger and Prometheus, so nothing gets to the viewers without passing its filters. Both of
  those networks are internal, with no route out. Jaeger and Prometheus also share a third network
  that exists only to publish their UIs on loopback. That one is not internal, so they could reach
  the internet; neither is configured to.
- **Storage.** Traces and metrics are kept in memory (on a tmpfs for Prometheus) and are lost on
  restart.
- **Connected traces.** The Gateway's spans join the app's traces: model calls carry a W3C
  `traceparent`.

The app's endpoint, service name and recording options come from Settings. Its OTLP exporter still
honours `OTEL_EXPORTER_OTLP_HEADERS` (collector authentication); no other `OTEL_*` variable changes
what it records, and the ones that would copy content are refused (below).

- **Traces.** One server span per request (FastAPI's built-in support; health checks excluded), a
  span per database statement (psycopg) and per model HTTP call (the SDK's httpx2 clients), plus
  `rag.turn`, `rag.redact`, `rag.retrieve`, `rag.model_call`, `rag.citation_check`,
  `rag.retrieve_only` and `ingest.job`. Model calls send a W3C `traceparent`, so the Gateway's
  spans can join the trace.
- **Trace id.** Each turn gets a random id minted by the service: the `trace_id` a query returns,
  its `TraceRecord`, the `x-litellm-trace-id` sent to the Gateway, and the OpenTelemetry trace id of
  the turn's spans, which link the request that ran them. A `traceparent` sent by a client never
  becomes a turn id, and a turn resumed by a later request rejoins its own trace. An ingest job
  keeps its job id as `x-litellm-trace-id`. In a trace viewer, a turn's trace starts under a
  parent span that is never exported (it is what lets a resumed turn rejoin the same trace), and
  the request trace is reached through the turn's link; the question's redaction span stays in the
  request trace, because it runs before the turn id exists.
- **Metrics.** `http.server.request.duration`, `rag.retrieval.duration`, `rag.ingest.jobs` (by
  outcome), `rag.ingest.retries` (by failure kind), `rag.gateway.errors` (by kind), and the model
  client's request duration. The service's labels are fixed enums (anything else is recorded as
  `other`), and every instrument keeps only allow-listed label keys.
- **Logs** stay on stdout and are not exported. Each line carries `trace_id=` and `span_id=`.

**No content.** Spans and metrics carry ids, durations, counts and status only, never question,
answer, document or tenant text.

- **Every exported span passes one scrubber** (`core/telemetry.py`), whoever created it:
  - Only allow-listed attributes survive: the service's ids and counts, and structural HTTP and
    database fields. The route template is kept, never the raw URL path or query.
  - Events are dropped, so exception messages and stack traces never leave.
  - Status messages are blanked, link attributes are dropped, and span names are clamped.
- **The service's own spans** also get their attributes from one sanitizing helper
  (`core/observability.py`). The import allowlist confines the OpenTelemetry trace API to that
  module and the scrubber's, and a test fails if span attributes are set anywhere else.
- **Database spans** carry SQL with placeholders and never a bound value; parameter capture is off.
- **Startup refuses** `OTEL_INSTRUMENTATION_HTTP_CAPTURE_HEADERS_*` and
  `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT`, which would copy headers (the Gateway key)
  or prompts into spans.
- **Exporter-level tests** send marker text through:
  - ingest, a query, a streamed query, a model call failing with a 400, and a model HTTP call
    raising an exception that quotes the markers;
  - a raw URL path and query string;
  - on Postgres, the same writes plus a database error that quotes a value.

  They fail if any exported span name, attribute, event, status, link, resource or metric label
  contains the marker text.

**The collector is the second line, and the Gateway's only one.** The Gateway's `otel` callback
records prompts and responses by default. It runs with `turn_off_message_logging: true` and
`OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=NO_CONTENT`, but its error spans still carry
error text and tracebacks as attributes. So the collector (`docker/otel/collector.yaml`):

- drops every span event;
- blanks every status message;
- keeps only allow-listed attribute keys on spans, metric data points and resources. These are the
  app's keys, structural HTTP and database fields, and the Gateway's model and token-count fields;
  never URLs, messages or error text.

**Jaeger** would otherwise trace its own UI requests (raw paths, client addresses) straight into
its storage; it runs with `OTEL_TRACES_SAMPLER=always_off`, which stops that (its config file's
tracing level does not). It also runs without its MCP, sampling and Zipkin endpoints.
**Prometheus** scrapes nothing; it only receives from the collector.

Tests pin the collector's pipelines and allow-list, the Jaeger extensions and the Gateway switches.
The allow-list is also checked against the app's own keys, so the two cannot drift apart.

A live check runs against the running stack with `pytest -m observability`
(`tests/gateway/test_gateway_observability_live.py`; needs the `dev` profile up). It sends a
unique marker through the Gateway, then searches Jaeger and Prometheus for it. It also checks that
Jaeger holds no spans of its own and that every exported attribute is on the collector's list.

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
  The default `doc_id` hashes tenant, user and the bytes, so the same user uploading identical
  bytes under a lower label is caught by the same rule. Identical bytes from another user get
  another id and are a separate document, so they are not caught.
- Documents have an owner (the first uploader). Replace, delete and reclassify are allowed for
  the owner or an admin; anyone else gets `403 DOCUMENT_OWNER_REQUIRED`. Reads stay governed by
  the visibility policy (classification plus the department, region and tag attributes), which
  lives only on the document row so a change applies to search immediately.
- Feedback is verified against the caller's own traces. A corrected answer is stored as
  `pending_review` and reaches the eval set only when an admin approves it (the review is a
  single compare-and-set, so it can be resolved once); the approval and the eval example are one
  transaction.
- Eval runs force HITL off and use a fresh `eval-<uuid>` thread per sample.
- The model path is one seam (`gateway/client.py`) against one Gateway URL with one scoped key;
  the environment cannot redirect it (a hostile-environment test pins that). Static gates fail the
  build when new code imports a provider SDK or a network client outside the allowed modules, names
  a provider hostname, or adds a provider dependency. That is a tripwire against accidents, not a
  proof: it does not stop someone who edits the gates or builds an import at runtime. What carries
  the weight is physical: the app container holds no provider credential.
- The Gateway holds every provider credential, so it is the highest-value target in the stack. Its
  published port is loopback-only, its admin UI and docs routes are off, and the app's key cannot
  call admin routes.
- The Postgres checkpointer uses a strict msgpack serializer, and the image also sets
  `LANGGRAPH_STRICT_MSGPACK=true`. Graph state is kept to safe types so strict mode is safe.

## Testing the gateway

The default `uv run pytest` needs no Gateway. The smoke tests in `tests/gateway/` run against a live
Gateway and are skipped unless both `-m gateway` is given and `RAG_TEST_GATEWAY_URL` and
`RAG_TEST_GATEWAY_API_KEY` are set (`scripts/make_dev_secrets.py` writes both into the gitignored
`.env.test`):

```bash
docker compose --profile gateway up -d    # gateway-db, gateway, gateway-bootstrap
uv run pytest -m gateway
```

They need no upstream model and no money: each case is decided by the Gateway before any provider
call (readiness, the model list, denied routes, an unknown alias, a chat call to an embedding alias,
client-supplied `api_base` and similar). The observed statuses are committed in
`tests/fixtures/gateway/observed.json`; set `RAG_TEST_GATEWAY_RECORD=1` to rewrite it. Anything that
needs a real model is the manual checklist in
[ADR 0002](docs/adr/0002-litellm-gateway-is-the-only-model-path.md).

## Benchmarks (`rag-eval`)

`rag-eval` measures retrieval on a dataset and writes run artifacts. It runs the service's own
retrieval: the same `redact_pii`, the same indexing function the ingestion service uses, the same
`retrieve_with_diagnostics`. A config without a `retrieval:` section measures dense-only retrieval
(the dense baseline, not the service default); `benchmarks/configs/lexical_only.yaml` and
`hybrid_rrf.yaml` measure keyword-only and hybrid retrieval with a domain profile. A keyword or
hybrid run fails when a configured leg returns nothing for every query, and records each leg's
yield in its summary. It needs no FastAPI and never imports the API container.

```bash
cp .env.example .env.eval     # then set GATEWAY_BASE_URL, GATEWAY_API_KEY (the eval host's own
                              # scoped key), EMBEDDING_ALIAS and, for Postgres, DATABASE_URL
uv run rag-eval doctor                                  # env, database guard, Gateway verify
uv run rag-eval datasets list
uv run rag-eval datasets fetch scifact                  # public BEIR archive, md5-checked
uv run rag-eval run --dataset scifact --split test --config benchmarks/configs/baseline_dense.yaml
uv run rag-eval run --dataset scifact --split train --config benchmarks/configs/hybrid_rrf.yaml \
    --set retrieval.rrf_k=20                            # tuning override, recorded in the manifest
uv run rag-eval sanity RUN                              # keyword-only run vs the BM25 band; full
                                                        # decision-split runs only
uv run rag-eval compare RUN_A RUN_B                     # exit 0; 2 when the runs are not comparable
uv run rag-eval freeze RUN --name my-baseline           # copies into benchmarks/baselines/
uv run rag-eval gate --baseline benchmarks/baselines/my-baseline \
    --config benchmarks/configs/baseline_dense.yaml     # exit 1 when a metric or a hard-zero moved
uv run rag-eval synth generate --seed 1 --out .cache/rag-eval/datasets/synthetic-tech
```

Runs, the dataset cache and the embedding cache (`embeddings.sqlite`) live in `.cache/rag-eval/`,
which is gitignored. The cache key includes the model name the Gateway reports on a probe call at
the start of a run, so repointing an alias never reuses old vectors; if the Gateway does not name
its model, the cache is refused. Every run records the models that served it. The default backend
is memory; `--backend postgres` refuses any database whose name does not end in `_eval`, and any
`DATABASE_URL` whose query string has a parameter other than `sslmode` or `connect_timeout`. Tenants
the runner writes are named `eval-{dataset}-{fingerprint}-{tenant_key}`, and every runner write
path refuses a tenant without the `eval-` prefix before writing anything. The fingerprint includes
the model name the Gateway reports on a probe call (made on every run, with or without the cache),
so an alias repointed at another model gets a new index; a Gateway that does not name its model
fails the run.

Exit codes: `0` ok; `1` a gate failed or a `doctor` check failed (Gateway, database); `2` refused
(runs not comparable, a missing or invalid env file or config, a guard, a locked embedding cache;
`doctor` returns 2 for a missing or invalid env file).

`benchmarks/baselines/ci-tiny/` was produced on the committed `tiny` fixture with a deterministic
hashing embedder; a test reruns it and fails the build if the metrics move or a hidden document
leaks. `benchmarks/baselines/ci-hybrid/` does the same for the default hybrid search on 54
multi-tenant questions, embedded by the fake model server; its scores say nothing about a real
model. Numbers from a local-model run are development plumbing figures, not benchmark results. The
miss tags that need the staged retrieval pipeline (`never_fetched`, `fused_out`, `filtered`) come
with it.

Answer mode: `rag-eval run ... --e2e [--repeats N] [--chat-alias A]` also asks the real `RagService`
(memory checkpointer, human review off, `origin="eval"`, a fresh thread per attempt) each question
that has an expected answer, and classifies the answers deterministically. The summary gets the
per-outcome counts, the all-N-correct rate and the leak count; an answer that reveals a hidden value
counts toward the hard-zero `hidden_leaks`. The chat alias's serving model is recorded in the
manifest. An e2e run file holds question and passage text, so it stays in `.cache/rag-eval/`
(gitignored) and `freeze` refuses it without `--include-answer-text`.

## Answer-quality scoring

Model-judged scores (DeepEval and RAGAS) live in a separate project, `evals/quality/`, with its own
`pyproject.toml` and lock. Neither library touches the service's dependencies, and the project
never imports the service: it scores run artifacts. Both libraries send usage events and fall back
to hosted models by default. There:

- the telemetry is switched off;
- every judge must be an explicit Gateway alias;
- the tests run under a tripwire that refuses Python-level connections to anything but loopback,
  and prove it catches both libraries when their switches are on.

The tripwire does not replace operating-system egress limits for a real scoring run. See
[evals/quality/README.md](evals/quality/README.md).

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
- An interrupted ingest job resumes only after its lease expires (up to
  `INGEST_JOB_LEASE_SECONDS` after a restart), and a resumed job uses the submitter's roles,
  clearance and attributes from submit time, not the current ones, until the submitting token
  expires. Resumed jobs hold their bytes in memory while
  they wait for an ingest slot.
- A job has no retry fields: its attempt count and next retry time are only in the log and in a
  failed job's error. Storing them on the job (and a `retrying` status) needs a schema migration;
  it is planned for when a job-status reader needs them.
- The eval dataset is written (with a human review step) but no eval run reads it yet.
- Episodic memory is recorded but not injected into prompts.
- No OIDC/JWKS identity provider yet; only HS256. No rate limiting.
- No FIPS or GovCloud claim is made for any traffic or container ([ADR 0003](docs/adr/0003-fips-and-govcloud-not-configured-here.md)).

Retrieval:

- Documents ingested before profile-aware ingestion have no keyword postings and no analyzer
  stamp. Dense retrieval still finds them; keyword search does not until they are re-ingested. The
  `retrieval_stale_analyzer` mode and warning fire only when the lexical leg returns nothing for
  the whole query, so in a mixed corpus the old documents are silently dense-only.

Authorization gaps (known, not fixed):

- An explicit `doc_id` taken by a document the caller cannot read answers `409`, which reveals that
  the id exists in the tenant, and a user can occupy an explicit `doc_id` (for example a high-clearance user) so that other
  users cannot use it. The default `doc_id` includes the user, so it has neither problem.
- Job status is tenant-wide: any user of a tenant who holds a job id can read its classification,
  attributes, source name and error. Job ids are random, but they are not scoped to the submitter.
- Authorization is not constant-time.
- Attribute changes on a principal take effect when a new token is issued.
- No database-level (row-level security) enforcement of attribute policy: the database enforces the
  tenant only.
- Stored thread text (checkpoints) is not scrubbed when a document is deleted, reclassified or a
  clearance is lowered; the thread is refused with `409 THREAD_STALE`, but the text stays at rest.
- Feature flags apply to every tenant (operator-only); there are no per-tenant overrides.
- Card redaction is a heuristic. It redacts any run of adjacent digit groups (13 to 19 digits)
  that passes the Luhn check, taking the union of overlapping candidates, so it can over-redact
  long lists of short numbers by chance and it cannot catch obfuscated or spelled-out numbers.
  It is not a substitute for not sending card data to the service.
- `GET /health` discloses the environment without a token. The default `ENVIRONMENT`
  is `development`; set it explicitly in every deployment.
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

- Changing the embedding identity (alias, dimensions or either prefix) leaves old vectors from
  another space; search only compares vectors with the same identity, so queries answer
  "insufficient context" (flagged with the `retrieval_stale_embeddings` execution mode) until
  documents are re-ingested.
- The local profile has run end to end against real models (ADR 0002 checklist, 2026-12-14). Two
  items are still open: proof that offline mode makes no outbound request, and the image
  signature check. The local models are development stand-ins; no quality number comes from
  them.
- The service cannot see a model swapped behind an unchanged alias on a deployed Gateway: the
  frozen-alias test covers only the repository's config. Vectors from the new model would be
  compared with the old ones under the same identity.
- A body `api_key` is accepted by this Gateway version, and an embeddings call sent to a chat alias
  is not blocked by it; the service never sends the former and its alias policy guards the latter.
- The Gateway image is pinned and its signature check has not been run; a newer security advisory
  needs a human to bump the pin.
- One app replica, so the Gateway adds no scale yet.

Ingestion and operations:

- Ingest is capped per tenant (`429`) and per process, but still shares the default thread
  executor with query-time embedding, so a burst of uploads can slow queries.
- The `MAX_UPLOAD_BYTES` cap applies after Starlette has spooled the request body. Cap request
  size at the proxy as well.
- Real Starlette client-disconnect cleanup of streams is only tested at the service-generator
  level, not through a live server.
- Unknown routes and methods use the error envelope with codes like `HTTP_404`.
