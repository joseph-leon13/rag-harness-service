# Running it

The one-command demo with fake models is in the [README](../README.md#try-it-without-any-accounts).

## Run the app without Docker

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env            # then set JWT_SECRET, GATEWAY_BASE_URL and GATEWAY_API_KEY
uv run uvicorn rag_harness_service.main:app --reload
```

Importing `rag_harness_service.main` builds the app, so a bad configuration (for example a weak
`JWT_SECRET` outside `ENVIRONMENT=development`) stops the process at startup. So does a missing
`GATEWAY_BASE_URL` or `GATEWAY_API_KEY`, in every environment, and a Gateway that fails
verification (see "Model gateway" below): the app needs a running Gateway. Start one with the Compose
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
gateway" below).

## Run with Docker

Prerequisites: Docker with Compose v2.24 or newer (`env_file` with `required: false`), and `uv`.

**You bring the models.** Every model call goes through the Gateway, so nothing answers until the
Gateway has an upstream. The default config expects OpenAI-compatible servers you run (a chat model
and an embedding model; see `gateway.env.example`). To use a cloud provider instead, adapt
`docker/litellm/config.bedrock.example.yaml` with your own credentials; that example is untested.
To try the stack without any of that, run the demo.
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
schema and migrations only ([ADR 0001](adr/0001-alembic-and-sqlalchemy-core.md)).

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
and residuals: [ADR 0002](adr/0002-litellm-gateway-is-the-only-model-path.md).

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
way. A job is marked `completed` in the same transaction that stores its document, so a stored
document is never written again by its job and its job is never reported `failed`
([ADR 0005](adr/0005-transactions-isolation-and-at-least-once-ingest.md)).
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
document is visible exactly as before. The ingest form sets them (see [API](API.md)).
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
cannot toggle flags.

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
[ADR 0002](adr/0002-litellm-gateway-is-the-only-model-path.md).

## Continuous integration

`.github/workflows/ci.yml` runs five jobs on push to `main` and on pull requests:

- `lint`: `ruff format --check`, `ruff check` and `lint-imports`.
- `unit`: `pytest -m "not postgres"`, including the two frozen-benchmark gates.
- `postgres`: the Postgres-marked tests, against a service container from the same pinned pgvector
  image as `docker-compose.yml`. The job bootstraps throwaway roles and the `rag_test` database; the
  tests run the migrations themselves.
- `quality`: the separate answer-scoring project in `evals/quality/`.
- `demo`: `scripts/demo.py`, the whole Compose stack with fake models behind the real Gateway.

## Pinned versions

Verified against **langgraph 1.2.25** (the version `uv.lock` resolves; check with
`uv run python -c "import importlib.metadata as m; print(m.version('langgraph'))"`).
Every runtime and dev dependency is pinned to an exact version in `pyproject.toml`
(`langgraph==1.2.25`) and locked in `uv.lock`; only the `uv_build` build backend is a range. The service relies on `interrupt()`, the
`__interrupt__` key in `ainvoke` output, `astream(stream_mode=["updates", "messages"])` in the
default (v1) tuple format, and `aupdate_state(..., as_node=...)`. The canary test
`tests/harness/test_harness_langgraph_contract.py` fails loudly if an upgrade changes any of it.
