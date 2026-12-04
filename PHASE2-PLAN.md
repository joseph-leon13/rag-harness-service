# Build plan: rag-harness-service Phase 2 (design consult)

**Bottom line.** Phase 2 lands in two short serial steps and then runs seven slices in parallel. **Phase 0a** freezes the contracts and updates the in-memory reference implementations, and the suite stays green with no database. **Phase 0b** adds the database plumbing: `PostgresDatabase` with its tenant chokepoint, the migration runner and schema `0001`, the Postgres service in compose, and the test fixtures. Then slices **V** (vectors), **J** (jobs), **R** (records and flags), **C** (checkpointer), **D** (documents and ingest policy) and **K** (Docker and docs) build in parallel on disjoint files. **A** (app wiring) integrates and lands last; K's README is finalized after A. No two slices own the same file.

**In plain terms.** Today all data lives in process memory and is lost on restart. Phase 2 moves every store into Postgres, with pgvector holding the embeddings, without changing behavior. The in-memory implementations stay as the reference. One shared set of "contract tests" runs against both backends, so drift fails CI. Tenant isolation is enforced twice: by the queries, and by Postgres row-level security keyed on a per-transaction tenant setting. The service ships as a non-root container next to a pgvector Postgres container. Migrations run as an explicit one-shot step under a separate owner role. Two findings change the plan in ways most people would miss:
- **Approximate vector indexes silently break "filter before rank".** With a tenant or classification filter they can return fewer than `top_k` rows. Phase 2 therefore uses exact search and no ANN index.
- **The governed test runner does not pass your shell's environment variables to pytest.** So the test database URL must come from a gitignored file, not just `export`.

Read for this plan: `README.md`, `PHASE1.md`, `BUILD-PLAN.md`, `pyproject.toml`, `uv.lock`, and these modules:
- `repositories/{base,memory,checkpoint}.py`, `models/domain.py`
- `core/{config,flags}.py`, `container.py`
- `services/{ingestion,rag,feedback}.py`, `harness/{context,retrieval}.py`, `harness/agents.py` (retrieve node), `harness/memory/episodic.py`
- `api/v1/{router,rag,flags}.py`
- `tests/{fakes,conftest}.py`, `tests/{api,harness}/conftest.py`, `tests/data/test_data_{repos,vector_memory,ingestion_service}.py`, `tests/api/test_api_{auth,ingest}.py`
- the installed `langgraph-checkpoint` 4.3.2 and `pydantic-settings` 2.16.4 source
- the khimaira `safe_test_runner.py`, read-only

---

## 0. Verified facts and pins

Evidence grade: **[src]** means I read the source (installed or GitHub). **[doc]** means official documentation. **[api]** means a registry or PyPI JSON query. Everything here is inspection-grade; the tests in §3 turn it into runtime evidence.

### Pins (`uv add`)

| Package | Pin | Evidence |
|---|---|---|
| `langgraph-checkpoint-postgres` | `>=3.2.1,<3.3` | [api] latest 3.2.1 (2026-11-14). It requires `langgraph-checkpoint>=4.3.0,<5` (our lock has 4.3.2), `psycopg>=3.2.0`, `psycopg-pool>=3.2.0` and `orjson>=3.11.5`. It does not depend on `langgraph` itself, so `langgraph>=1.2.25,<1.3` is unaffected. |
| `psycopg[binary,pool]` | `>=3.3.9,<3.4` | [api] latest 3.3.9. The `binary` extra pins `psycopg-binary==3.3.9`, which bundles libpq, so the slim image needs no system libpq. |
| `psycopg-pool` | `>=3.3.3,<3.4` | [api] latest 3.3.3. The `pool` extra leaves it unpinned, so pin it explicitly. |
| `pgvector` (Python) | `>=0.5.1,<0.6` | [api] latest 0.5.1. It provides `register_vector_async`. |

### Images

| Image | Choice | Evidence |
|---|---|---|
| pgvector | `pgvector/pgvector:0.8.7-pg17-trixie`, extension 0.8.7 | [api] Docker Hub lists `0.8.7-pg17`, `0.8.7-pg17-trixie` and `0.8.7-pg17-bookworm`, all updated 2026-11-12. The linux/amd64 digest of the trixie tag is `sha256:494f5c10…db71d`. **Pin the multi-arch index digest.** Resolve it with `docker buildx imagetools inspect pgvector/pgvector:0.8.7-pg17-trixie`; I could not run docker. |
| uv | `ghcr.io/astral-sh/uv:0.13.13` | [api] 0.13.13 is the latest on PyPI. [doc] The uv Docker guide pins the image the same way. Note: our build backend is `uv_build>=0.12.10,<0.13.0`, so the build downloads `uv_build` 0.12.x. That works and needs no change. |
| Python base | `python:3.12-slim-trixie`, pinned by digest at build time | I did not verify the patch level. |

### pgvector behavior

[doc] pgvector README v0.8.7 and [src] `vector.c`:
- **Filtering.** "With approximate indexes, filtering is applied *after* the index is scanned." With HNSW and the default `hnsw.ef_search` of 40, "if a condition matches 10% of rows … only 4 rows will match on average".
- **Iterative scans** (since 0.8.0): `hnsw.iterative_scan = strict_order | relaxed_order`. They are bounded by `hnsw.max_scan_tuples` (default 20,000) and `hnsw.scan_mem_multiplier` (default 1), so they can still under-return. IVFFlat has `ivfflat.iterative_scan` and `ivfflat.max_probes`. The README recommends partial indexes for a few filter values and partitioning for many.
- **Dimensions.** `vector` and `halfvec` can be stored up to 16,000 dimensions. Indexes support up to 2,000 dimensions for `vector` and 4,000 for `halfvec`.
- **Mixed dimensions in one column.** "Use `vector` (instead of `vector(n)`)". An index is then possible only per dimension, as an expression plus partial index, for example `((embedding::vector(3)) vector_l2_ops) WHERE (model_id = 123)`.
- **Zero vectors.** `cosine_distance` computes 0/0 for a zero vector. That is NaN and passes through the clamp to [-1, 1] unchanged. Zero vectors are also not indexed for cosine. **NaN sorts above every number in Postgres**, so the score must be guarded.
- **Precision.** Similarity accumulates in float4 and is clamped to [-1, 1].
- **Not a trusted extension.** `vector.control` has no `trusted = true`, so `CREATE EXTENSION vector` needs a superuser and goes in the database bootstrap, not in migrations.

### LangGraph checkpointer

[src] `checkpoint-postgres/aio.py`, `base.py` and `_ainternal.py`:
- `AsyncPostgresSaver(conn, pipe=None, serde=None)` accepts `AsyncConnection[DictRow] | AsyncConnectionPool`.
- **With a pool, `_cursor` uses `nullcontext()` instead of the global `asyncio.Lock`**, so concurrency scales with the pool. With a single connection, every operation is serialized.
- `__init__` calls `asyncio.get_running_loop()`, so the saver must be constructed inside the lifespan.
- `from_conn_string` connects with `autocommit=True, prepare_threshold=0, row_factory=dict_row`. Rows are read by key, so `dict_row` is mandatory.
- `setup()` always runs `MIGRATIONS[0]`, then reads `SELECT v FROM checkpoint_migrations ORDER BY v DESC LIMIT 1` and applies the rest.
- There are **10 migrations (latest version 9)**. Numbers 6 to 8 are `CREATE INDEX CONCURRENTLY`, so setup needs an autocommit connection.
- All table names are unqualified, so `search_path` decides the schema.

### Strict msgpack

[src] installed `langgraph/checkpoint/serde/_msgpack.py` and `jsonplus.py`:
- `STRICT_MSGPACK_ENABLED` is read **once at import** from `LANGGRAPH_STRICT_MSGPACK`. The values `1`, `true` and `yes` count as on.
- `JsonPlusSerializer(allowed_msgpack_modules=None)` passed explicitly means strict mode, independent of the environment.
- **Strict mode blocks silently.** A non-allowlisted type logs "Blocked deserialization …" and returns the raw payload instead of raising. That is why §5 R5 adds a caplog gate.
- `SAFE_MSGPACK_TYPES` covers every langchain-core message and chunk type, `RemoveMessage`, `Document`, and `langgraph.types` `Interrupt`, `Command`, `Send` and `Overwrite`. Our graph state is therefore strict-safe.

### psycopg and the pool

[doc] psycopg 3 pool, prepare and from-pg2 pages:
- Opening an async pool in the constructor warns since psycopg_pool 3.2. Use `open=False` and `await pool.open(wait=True, timeout=…)`.
- `check=AsyncConnectionPool.check_connection` is available since 3.2.
- `connection()` commits or rolls back on exit and replaces broken connections.
- Multiple statements in one `execute()` are allowed **only without parameters**. Server-side binding does not work for `SET`, so use `SELECT set_config(...)`.
- Prepared statements are incompatible with pooling middleware unless declared. PgBouncer support needs PgBouncer 1.22+ and libpq 17+.

### Postgres row-level security and locking

[doc] PG 17 `ddl-rowsecurity` and `explicit-locking`:
- Superusers and `BYPASSRLS` roles always bypass RLS.
- Table owners bypass it unless `FORCE ROW LEVEL SECURITY`.
- With no policy, the default is deny.
- "Security-definer functions can be used to access data not available to the calling user."
- Referential-integrity checks bypass RLS.
- `FOR UPDATE` locks only rows the `SELECT` returns, so it cannot lock an absent row.
- Transaction-level advisory locks are released at transaction end.

### Docker Compose

[doc] Compose container spec:
- **For file-sourced secrets, `uid`, `gid` and `mode` "are silently ignored".** They are bind mounts carrying the host file's permissions. They are honored only for `environment`-sourced secrets.
- The default mode is 0444, mounted under `/run/secrets/<target>`.
- `depends_on` supports `service_healthy` and `service_completed_successfully`.
- A service with `profiles` is enabled only when one of its profiles is active.

[doc] uv Docker guide: copy `/uv` from the pinned image, `--no-install-project` then `--no-editable`, `UV_COMPILE_BYTECODE`, `UV_LINK_MODE=copy`, `UV_PYTHON_DOWNLOADS=0`, `UV_NO_DEV=1`, put `.venv` in `.dockerignore`, and use the multi-stage copy of the venv.

[doc] uv build backend: wheels include the module root minus `__pycache__`, `*.pyc` and `*.pyo`. So `.md` and `.sql` package data **should** ship. This is unverified at runtime, and the protocol checks it in the image.

### pydantic-settings and the test runner

[src] installed `pydantic-settings` 2.16.4:
- `secrets_dir` warns if the directory is missing.
- Secret file names include `env_prefix` (for example `migration_database_password`). Values are `.strip()`ped. Symlinks resolving outside the directory are refused.

[src] khimaira `safe_test_runner.py` (`_service_command`, `_CONTAINED_DATA_ENV`):
- **Pytest runs under `systemd-run --user`, with the user manager's environment plus `--setenv` for HOME, the `XDG_*` variables and two khimaira variables only. Your exported variables do not reach the tests.**
- There is no network namespace unless `--lab-cell` (bwrap `--unshare-net`). So 127.0.0.1:55432 should be reachable; this is inspection-grade.
- The runner uses the project `.venv` interpreter.

---

## 1. Scope: in, and out with reasons

**In:**
1. Postgres implementations of every repository ABC:
   - vector (filter then rank, exact)
   - jobs
   - traces
   - feedback, including the review compare-and-set
   - eval dataset
   - episodic memory
   - flags
2. `AsyncPostgresSaver` behind `CHECKPOINTER=postgres`: its own pool, strict serializer, version check at startup, and no `setup()` at runtime.
3. A shared, durable flag store. Flags stay global; see question 3.
4. A numbered-SQL migration runner and an explicit `rag-migrate` step.
5. A Dockerfile, `.dockerignore`, `docker-compose.yml` with `dev` and `test` profiles, a secrets generator, and a README section.
6. These known-gap closures:
   - document **delete** and **reclassify**, with API routes
   - classification as the single source of truth on the document row, which closes "chunks keep stale classification" for search
   - **document ownership** for mutations
   - **embedding model and dimension** stored per chunk; search compares only same-model, same-dimension vectors, and a `retrieval_stale_embeddings` execution mode flags the formerly silent case
   - **durable jobs** with lease and sweep
   - **per-tenant active-job cap** (429) and a per-process ingest concurrency cap
   - **startup validation of model aliases**
   - feedback PII redaction, which costs one line now that feedback is stored at rest
   - the **human review step** for eval candidates
7. A readiness endpoint, and startup refusal of unsafe database roles.

**Out, with reasons:**
- **ANN indexes (HNSW/IVFFlat).** They break exact filter-then-rank parity (§0). Exact search is correct at expected tenant sizes. The scale path, documented below, is Phase 3 alongside the retrieval-quality work.
- **Resuming interrupted ingest jobs.** It needs the raw upload, up to 20 MB and possibly classified, stored durably, plus a leased work queue. Marking the job failed and asking the client to resubmit is idempotent, because the default `doc_id` is a content hash.
- **Cross-replica per-thread locking.** Holding a database connection across an LLM turn is the wrong trade-off. A correct design needs a lease table with fencing tokens. Compose runs one replica, and the README states the limit.
- **Scrubbing checkpoints on delete or reclassify.** The checkpointer's blob format is library-internal. The known gap stays and is documented.
- **Per-tenant flags and a platform-admin role.** These are a policy decision (question 3); the store makes them a cheap follow-up.
- **Eval runs reading the stored dataset.** Phase 3 builds the retrieval eval CLI that consumes it. Phase 2 closes the write side of the flywheel.
- **A separate executor for ingest.** The concurrency cap covers most of the "uploads slow queries" gap. The executor split is a Phase 3 nicety.

---

## 2. Phase 0 (serial; one implementer or the master)

### Phase 0a: contracts and reference semantics (no database needed)

**Dependencies:**
```bash
uv add "psycopg[binary,pool]>=3.3.9,<3.4" "psycopg-pool>=3.3.3,<3.4" \
  "langgraph-checkpoint-postgres>=3.2.1,<3.3" "pgvector>=0.5.1,<0.6"
uv sync
```

**`pyproject.toml` additions:**
```toml
[project.scripts]
rag-migrate = "rag_harness_service.migrations.cli:main"

[tool.pytest.ini_options]   # add to the existing table
markers = ["postgres: needs the Postgres test database; skipped when it is not configured"]
```

**`core/config.py` additions** (pasted; the existing validator is kept and extended):
```python
import os
from urllib.parse import urlsplit

class StorageBackend(StrEnum):
    MEMORY = "memory"
    POSTGRES = "postgres"

class CheckpointerKind(StrEnum):
    MEMORY = "memory"
    POSTGRES = "postgres"


def secrets_dir_from_env() -> str | None:
    """Compose/Docker secrets directory. The image sets RAG_SECRETS_DIR=/run/secrets; unset elsewhere."""
    return os.environ.get("RAG_SECRETS_DIR") or None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False,
        env_ignore_empty=True, secrets_dir=secrets_dir_from_env(),
    )
    ...
    # Persistence (replaces postgres_dsn)
    storage_backend: StorageBackend = StorageBackend.MEMORY
    checkpointer: CheckpointerKind = CheckpointerKind.MEMORY
    allow_ephemeral_storage: bool = False  # production refuses memory backends unless true
    database_url: str | None = None  # postgresql://user@host:port/db, normally WITHOUT a password
    database_password: SecretStr | None = None  # env or secrets file "database_password"
    db_pool_min_size: int = Field(default=1, ge=0, le=50)
    db_pool_max_size: int = Field(default=10, ge=1, le=100)
    checkpoint_pool_min_size: int = Field(default=1, ge=0, le=50)
    checkpoint_pool_max_size: int = Field(default=10, ge=1, le=100)
    db_pool_timeout_seconds: float = Field(default=10.0, gt=0, le=120)
    db_statement_timeout_ms: int = Field(default=30_000, ge=0, le=600_000)

    # Ingestion limits and durability
    ingest_max_active_jobs_per_tenant: int = Field(default=4, ge=1, le=1000)
    ingest_max_concurrent_jobs: int = Field(default=2, ge=1, le=64)
    ingest_job_lease_seconds: float = Field(default=300.0, ge=30, le=86_400)
    ingest_heartbeat_seconds: float = Field(default=30.0, ge=1, le=3_600)

    # in _validate(), after the existing checks:
        backends = (self.storage_backend, self.checkpointer)
        if StorageBackend.POSTGRES.value in backends:
            if not self.database_url:
                raise ValueError("STORAGE_BACKEND/CHECKPOINTER=postgres requires DATABASE_URL")
            parts = urlsplit(self.database_url)
            if parts.scheme not in {"postgresql", "postgres"}:
                raise ValueError("DATABASE_URL must be a postgresql:// URL")
            if parts.password and self.database_password is not None:
                raise ValueError("set the database password in DATABASE_URL or DATABASE_PASSWORD, not both")
            if parts.password and self.environment is not Environment.DEVELOPMENT:
                raise ValueError("outside development the database password must come from DATABASE_PASSWORD")
        if (
            self.environment is Environment.PRODUCTION
            and not self.allow_ephemeral_storage
            and StorageBackend.MEMORY.value in backends
        ):
            raise ValueError("production refuses in-memory storage (lost on restart); use postgres "
                             "or set ALLOW_EPHEMERAL_STORAGE=true")
        if self.db_pool_min_size > self.db_pool_max_size or (
            self.checkpoint_pool_min_size > self.checkpoint_pool_max_size
        ):
            raise ValueError("pool min size must not exceed max size")
        if self.ingest_job_lease_seconds < 3 * self.ingest_heartbeat_seconds:
            raise ValueError("INGEST_JOB_LEASE_SECONDS must be at least 3x INGEST_HEARTBEAT_SECONDS")
```
The two enums share string values, so compare on `.value`. Remove `postgres_dsn`.

**`core/exceptions.py` additions:**
```python
class DocumentNotFoundError(NotFoundError):
    code = "DOCUMENT_NOT_FOUND"

class FeedbackNotFoundError(NotFoundError):
    code = "FEEDBACK_NOT_FOUND"

class DocumentOwnershipError(AuthorizationError):
    code = "DOCUMENT_OWNER_REQUIRED"

class CandidateNotPendingError(ConflictError):
    code = "CANDIDATE_NOT_PENDING"

class IngestCapacityError(ServiceError):
    code, http_status = "INGEST_CAPACITY_EXCEEDED", 429

class ServiceUnavailableError(ServiceError):
    code, http_status = "SERVICE_UNAVAILABLE", 503
```

**`models/domain.py` changes:**
```python
from dataclasses import dataclass, field

class ExecutionMode(StrEnum):
    ...  # existing members
    RETRIEVAL_STALE_EMBEDDINGS = "retrieval_stale_embeddings"

@dataclass(frozen=True, slots=True)
class ChunkRecord:
    tenant_id: str
    doc_id: str
    chunk_id: str
    text: str
    embedding: tuple[float, ...]
    classification: Classification
    metadata: Mapping[str, str] = field(default_factory=dict)
    # ModelRoute.model_id that produced `embedding`. Required (keyword-only, no default) so no
    # call site can forget it; search only compares vectors of the same model AND dimension.
    embedding_model: str = field(kw_only=True)

@dataclass(frozen=True, slots=True)
class DocumentInfo:
    """One row per (tenant, doc_id): the ONLY place classification and ownership live."""
    tenant_id: str
    doc_id: str
    owner_user_id: str
    classification: Classification
    source_name: str
    embedding_model: str
    embedding_dim: int
    chunk_count: int
    created_at: datetime
    updated_at: datetime

# TraceRecord: append  max_classification: Classification | None = None   (highest retrieved)
# FeedbackRecord: append  reviewed_by: str | None = None ; reviewed_at: datetime | None = None
```
In `services/rag.py`, `_complete_turn` sets `max_classification=max((Classification(c["classification"]) for c in retrieved), key=lambda c: c.rank, default=None)`.

**`repositories/base.py`** (pasted; replaces the vector, jobs and feedback ABCs; the others are unchanged apart from docstrings):
```python
"""Repository contracts. Every method is async and takes tenant_id explicitly, except methods
whose name says they are cross-tenant maintenance (never reachable from a request)."""

DocumentGuard = Callable[[DocumentInfo | None], None]
MutationGuard = Callable[[DocumentInfo], None]


class VectorRepository(ABC):
    @abstractmethod
    async def upsert_document(
        self, tenant_id: str, doc_id: str, chunks: Sequence[ChunkRecord], *,
        owner_user_id: str, source_name: str, guard: DocumentGuard | None = None,
    ) -> int:
        """Atomically replace ALL chunks of (tenant_id, doc_id); returns chunks written.
        ValueError, nothing written, if: chunks is empty; a chunk's tenant_id/doc_id differs from
        the arguments; chunk_ids repeat; chunks disagree on classification, embedding_model or
        len(embedding); embedding_model is empty; the dimension is not 1..16000.
        A new document is owned by owner_user_id; a replacement keeps owner and created_at.
        guard runs under the per-(tenant, doc_id) write lock with the existing DocumentInfo (None if
        absent) BEFORE anything changes; whatever it raises propagates and nothing changes."""

    @abstractmethod
    async def get_document(self, tenant_id: str, doc_id: str) -> DocumentInfo | None: ...

    async def get_document_classification(self, tenant_id: str, doc_id: str) -> Classification | None:
        info = await self.get_document(tenant_id, doc_id)
        return None if info is None else info.classification

    @abstractmethod
    async def delete_document(
        self, tenant_id: str, doc_id: str, *, guard: MutationGuard | None = None
    ) -> int:
        """Delete the document and all its chunks; returns chunks removed. Absent: 0 and guard is
        NOT called. guard runs under the same lock; if it raises nothing is deleted."""

    @abstractmethod
    async def reclassify_document(
        self, tenant_id: str, doc_id: str, classification: Classification, *,
        guard: MutationGuard | None = None,
    ) -> DocumentInfo | None:
        """Atomically set the classification of the document (and so of every chunk as search sees
        it). Absent: None, guard not called. Returns the updated DocumentInfo."""

    @abstractmethod
    async def search(
        self, tenant_id: str, query_embedding: Sequence[float], *, embedding_model: str,
        allowed_classifications: frozenset[Classification], top_k: int,
    ) -> list[SearchHit]:
        """Filter by tenant AND document classification AND (embedding_model,
        len(query_embedding)) FIRST, then rank by cosine score descending, ties by chunk_id
        ascending (codepoint order). EXACT: never an approximate index. A zero-norm query or chunk
        scores 0.0. top_k <= 0 returns []. Hit chunks carry the document's CURRENT classification."""

    @abstractmethod
    async def count_stale_embeddings(
        self, tenant_id: str, *, embedding_model: str, embedding_dim: int,
        allowed_classifications: frozenset[Classification],
    ) -> int:
        """Chunks in READABLE documents embedded with another model or dimension (so invisible to
        search). Never counts unreadable documents: no existence oracle."""

    @abstractmethod
    async def count(self, tenant_id: str) -> int: ...


class JobRepository(ABC):
    @abstractmethod
    async def create(self, job: IngestJob, *, max_active_per_tenant: int | None = None) -> None:
        """ValueError if (tenant_id, job_id) exists. With max_active_per_tenant, ATOMICALLY refuse
        with IngestCapacityError when the tenant already has that many queued+running jobs."""

    @abstractmethod
    async def get(self, tenant_id: str, job_id: str) -> IngestJob | None: ...

    @abstractmethod
    async def update(
        self, tenant_id: str, job_id: str, *, status: JobStatus,
        error: str | None = None, chunk_count: int | None = None,
    ) -> IngestJob:
        """JobNotFoundError if absent. error is overwritten (None clears it); chunk_count is kept
        when None; updated_at is refreshed; the lease is refreshed."""

    @abstractmethod
    async def count_active(self, tenant_id: str) -> int: ...

    @abstractmethod
    async def heartbeat(self, keys: Sequence[tuple[str, str]]) -> int:
        """Refresh the lease of these (tenant_id, job_id) if still queued/running; returns count."""

    @abstractmethod
    async def fail_stale(self, *, lease_seconds: float, error: str) -> int:
        """CROSS-TENANT maintenance: every queued/running job whose lease is at least lease_seconds
        old becomes failed with `error`. Returns the number failed. Never request-reachable."""


class FeedbackRepository(ABC):
    @abstractmethod
    async def add(self, record: FeedbackRecord) -> None:
        """ValueError on duplicate (tenant_id, feedback_id)."""

    @abstractmethod
    async def get(self, tenant_id: str, feedback_id: str) -> FeedbackRecord | None: ...

    @abstractmethod
    async def list_for_tenant(
        self, tenant_id: str, *, candidate_state: FeedbackCandidateState | None = None
    ) -> list[FeedbackRecord]:
        """Insertion order."""

    @abstractmethod
    async def resolve_candidate(
        self, tenant_id: str, feedback_id: str, *, decision: FeedbackCandidateState,
        reviewer_id: str, example: EvalExample | None,
    ) -> FeedbackRecord:
        """Compare-and-set PENDING_REVIEW -> decision (APPROVED or REJECTED), recording reviewer and
        time; iff APPROVED, insert `example` into the eval dataset in the SAME transaction.
        FeedbackNotFoundError if absent; CandidateNotPendingError if not pending (two concurrent
        reviews: exactly one wins). ValueError: decision not APPROVED/REJECTED; APPROVED without
        example or REJECTED with one; example.tenant_id != tenant_id or
        example.source_feedback_id != feedback_id. This is the ONLY production write path into
        the eval dataset."""


class EvalDatasetRepository(ABC):
    """list_for_tenant: insertion order. add: ValueError on duplicate (tenant_id, example_id)."""
    ...
```
`TraceRepository`, `EpisodicMemoryRepository` and `CheckpointerFactory` are unchanged.

**`core/flags.py`:** `FlagStore.set(self, name: FlagName, enabled: bool, *, updated_by: str | None = None) -> None`. `FeatureFlags.set_flag` passes `updated_by=f"{actor.tenant_id}:{actor.user_id}"`.

**In-memory reference semantics** (`repositories/memory.py`; Phase 0a implements these, and the contract tests pin them for both backends):
- **Vectors.**
  - Store `dict[tenant][doc_id] -> (DocumentInfo, tuple[ChunkRecord, ...])` under the existing lock.
  - Validation runs before taking the lock.
  - `reclassify` rewrites the stored chunks with `dataclasses.replace(classification=…)`.
  - `search` filters on `info.classification`, `info.embedding_model` and `info.embedding_dim == len(query)`, then applies the existing numpy scoring and sort.
  - Timestamps use `datetime.now(UTC)`.
- **Jobs.**
  - A private `_leases: dict[key, datetime]`.
  - `create` checks the duplicate and the cap under the lock.
  - `update` and `heartbeat` refresh the lease.
  - `fail_stale` uses cutoff `now - lease_seconds` and fails active jobs with `lease <= cutoff`, setting `error` and `updated_at`.
- **Feedback.**
  - Constructor `InMemoryFeedbackRepository(eval_dataset: InMemoryEvalDatasetRepository | None = None)`; it uses a private repository when given None.
  - `resolve_candidate` runs under a lock: validate, then `eval.add` first (so a duplicate leaves the state unchanged), then replace the record.
- **Eval dataset.** Raises `ValueError` on a duplicate id.

**Stubs and wiring with frozen signatures** (Phase 0a creates them; each slice later owns its file):
```python
# services/documents.py (D)
class DocumentService:
    def __init__(self, *, settings: Settings, vectors: VectorRepository) -> None
    async def get(self, identity: Identity, doc_id: str) -> DocumentInfo        # DocumentNotFoundError
    async def delete(self, identity: Identity, doc_id: str) -> int              # chunks removed
    async def reclassify(self, identity: Identity, doc_id: str, classification: Classification) -> DocumentInfo
# services/feedback.py (R): add
class CandidateReviewService:
    def __init__(self, *, settings: Settings, traces: TraceRepository, feedback: FeedbackRepository) -> None
    async def list_pending(self, reviewer: Identity, *, limit: int = 50) -> list[ReviewCandidate]
    async def review(self, reviewer: Identity, feedback_id: str, *, approve: bool,
                     relevant_doc_ids: Sequence[str] | None = None) -> tuple[FeedbackRecord, str | None]  # (record, example_id)
# services/job_maintenance.py (J)
INGEST_INTERRUPTED_ERROR: Final = ("INGEST_INTERRUPTED: the service stopped before this job "
                                   "finished; submit the document again")
class JobMaintenance:
    def __init__(self, *, jobs: JobRepository, active_jobs: Callable[[], Sequence[tuple[str, str]]],
                 lease_seconds: float, heartbeat_seconds: float) -> None
    async def start(self) -> None          # stub: no-op
    async def run_once(self) -> tuple[int, int]   # (heartbeats, failed); stub: NotImplementedError
    async def stop(self) -> None           # stub: no-op
# services/ingestion.py: add  def active_job_keys(self) -> list[tuple[str, str]]
# repositories/postgres/{vector,jobs,records,flags}.py: class declarations only, ctor (self, db: PostgresDatabase)
#   PostgresVectorRepository, PostgresJobRepository, PostgresTraceRepository, PostgresFeedbackRepository,
#   PostgresEvalDatasetRepository, PostgresEpisodicMemory(db, *, max_per_user=200), PostgresFlagStore
# repositories/checkpoint.py (C): class PostgresCheckpointerFactory(CheckpointerFactory): __init__(self, settings)
# repositories/postgres/startup.py (A): async def verify_database(db: PostgresDatabase) -> None
# gateway/validation.py (A): def validate_model_aliases(settings: Settings, models: ModelProvider) -> None
```
- `container.py` gains the Container fields `documents`, `review` and `job_maintenance`, all wired from the in-memory repositories. The lifespan calls `job_maintenance.start()` and `stop()`.
- `api/deps.py` gains `get_document_service` and `get_review_service`, which read the container.
- `api/v1/documents.py` holds an empty `router = APIRouter(prefix="/rag/documents", tags=["documents"], dependencies=[Depends(get_identity)])`, and `api/v1/router.py` includes it.

**Mechanical call-site updates:**
- `services/ingestion.py`: pass `embedding_model`, `owner_user_id=identity.user_id` and `source_name`. The guard receives `DocumentInfo | None` and keeps Phase 1 policy by reading `existing.classification`.
- `harness/retrieval.py`: pass `embedding_model=deps.models.resolve(alias, EMBEDDING).model_id`.
- Tests:
  - `tests/fakes.make_settings` passes `_secrets_dir=None` to stay hermetic.
  - `tests/harness/conftest.py` sets `embedding_model="fake/embed"` and `owner_user_id`, and `stack_factory` gains a `saver: BaseCheckpointSaver | None = None` parameter.
  - `tests/data/test_data_vector_memory.py` and `tests/data/test_data_ingestion_service.py` get helpers that pass the new keywords.
  - `tests/api/test_api_docs_and_env.py` passes `allow_ephemeral_storage=True` to its two production apps.
  - `tests/core/test_core_settings_persistence.py` (new) covers every new validator branch.

### Phase 0b: database plumbing

**`repositories/postgres/database.py`** (pasted, frozen):
```python
"""Postgres pool lifecycle and THE tenant-scoping chokepoint for every Postgres repository.

tenant_tx(tenant_id) opens a transaction and sets app.tenant_id (transaction-local). Row-level
security on every tenant table compares each row's tenant_id with it: a query that forgets its
tenant predicate still cannot cross tenants, and a query outside tenant_tx sees no tenant rows.
global_tx() is ONLY for non-tenant tables (feature_flags), the SECURITY DEFINER maintenance
function and startup checks; a source-scan gate allowlists the modules that may call it."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Final

from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection, AsyncCursor
from psycopg.conninfo import make_conninfo
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool, PoolTimeout
from pydantic import SecretStr

from rag_harness_service.core.config import Settings
from rag_harness_service.core.exceptions import ConfigurationError
from rag_harness_service.core.security.identity import TENANT_ID_RE

logger = logging.getLogger(__name__)
TENANT_SETTING: Final = "app.tenant_id"
APPLICATION_NAME: Final = "rag-harness-service"


def build_conninfo(url: str, password: SecretStr | None = None, **params: str) -> str:
    """URL (+ password, + libpq params) -> conninfo string. NEVER log the result."""
    if password is not None:
        params["password"] = password.get_secret_value()
    return make_conninfo(url, **params)


async def _configure(conn: AsyncConnection) -> None:
    await register_vector_async(conn)  # autocommit connection: leaves it idle, as the pool requires


class PostgresDatabase:
    def __init__(self, conninfo: str, *, min_size: int = 1, max_size: int = 10,
                 timeout_s: float = 10.0, statement_timeout_ms: int = 30_000,
                 name: str = "rag-app") -> None:
        self._conninfo, self._name = conninfo, name
        self._min, self._max, self._timeout = min_size, max_size, timeout_s
        self._statement_timeout_ms = statement_timeout_ms
        self._pool: AsyncConnectionPool | None = None

    @classmethod
    def from_settings(cls, settings: Settings) -> "PostgresDatabase":
        if not settings.database_url:
            raise ConfigurationError("DATABASE_URL is required for the postgres backend")
        return cls(build_conninfo(settings.database_url, settings.database_password),
                   min_size=settings.db_pool_min_size, max_size=settings.db_pool_max_size,
                   timeout_s=settings.db_pool_timeout_seconds,
                   statement_timeout_ms=settings.db_statement_timeout_ms)

    async def open(self) -> None:
        if self._pool is not None:
            raise RuntimeError("database already open")
        pool = AsyncConnectionPool(
            self._conninfo, min_size=self._min, max_size=self._max, timeout=self._timeout,
            name=self._name, open=False, configure=_configure,
            check=AsyncConnectionPool.check_connection,
            kwargs={"autocommit": True, "application_name": APPLICATION_NAME,
                    "options": f"-c statement_timeout={self._statement_timeout_ms}"},
        )
        try:
            await pool.open(wait=True, timeout=self._timeout)
        except PoolTimeout as exc:
            await pool.close()
            raise ConfigurationError(
                f"could not connect to Postgres (pool {self._name}) within {self._timeout}s") from exc
        self._pool = pool

    async def close(self) -> None:
        if self._pool is not None:
            pool, self._pool = self._pool, None
            await pool.close()

    @property
    def pool(self) -> AsyncConnectionPool:
        if self._pool is None:
            raise RuntimeError("database is not open (the app lifespan opens it)")
        return self._pool

    @asynccontextmanager
    async def tenant_tx(self, tenant_id: str) -> AsyncIterator[AsyncCursor[DictRow]]:
        if not TENANT_ID_RE.fullmatch(tenant_id):
            raise ValueError("invalid tenant_id")
        async with (self.pool.connection() as conn, conn.transaction(),
                    conn.cursor(row_factory=dict_row) as cur):
            await cur.execute("SELECT set_config(%s, %s, true)", (TENANT_SETTING, tenant_id))
            yield cur

    @asynccontextmanager
    async def global_tx(self) -> AsyncIterator[AsyncCursor[DictRow]]:
        async with (self.pool.connection() as conn, conn.transaction(),
                    conn.cursor(row_factory=dict_row) as cur):
            yield cur

    async def ping(self, *, timeout_s: float = 2.0) -> bool:
        try:
            async with asyncio.timeout(timeout_s), self.pool.connection(timeout=timeout_s) as conn:
                await conn.execute("SELECT 1")
            return True
        except Exception:
            logger.warning("database ping failed", exc_info=True)
            return False
```

**Migrations: a small numbered-SQL runner, not alembic.**
- **Why not alembic.** We have no ORM. Alembic would add SQLAlchemy, an `env.py`, autogenerate we cannot use, and downgrade scripts we would not trust.
- **What the runner does.** It is about 120 lines of reviewable SQL handling. A sha256 per file enforces the rule "never edit an applied migration".
- **Files** (all Phase 0b): `migrations/__init__.py`, `migrations/runner.py`, `migrations/cli.py` and `migrations/sql/0001_init.sql`.
- **Runner algorithm** (sync psycopg):
  1. Connect as the **owner role** with `autocommit=True`, and take `pg_advisory_lock(7216309115220419413)` (session level) to serialize concurrent runners.
  2. In one transaction: `CREATE SCHEMA IF NOT EXISTS rag; CREATE TABLE IF NOT EXISTS rag.schema_migrations (version integer PRIMARY KEY, name text NOT NULL, sha256 text NOT NULL, applied_at timestamptz NOT NULL DEFAULT now())`.
  3. Load files from `importlib.resources.files("rag_harness_service.migrations") / "sql"`. Names must match `^(\d{4})_([a-z0-9_]+)\.sql$`, and versions must be exactly 1..N. Refuse a changed checksum (`MigrationError`) and refuse versions the build does not know.
  4. Apply each pending file as `conn.execute(sql)`, which is legal because it has no parameters, plus the `INSERT` into `schema_migrations`, in **one transaction per file**. Numbered migrations never use `CONCURRENTLY`.
  5. Run the checkpointer migrations: `psycopg.connect(conninfo, autocommit=True, prepare_threshold=0, row_factory=dict_row, options="-c search_path=langgraph")`, then `PostgresSaver(conn).setup()`.
  6. Run `GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA langgraph TO rag_runtime`, which is idempotent.
  7. Unlock in `finally`.
- **API:** `migrate(conninfo, *, dry_run=False) -> MigrationReport(applied, pending, current_version, checkpointer_version)` and `latest_version() -> int`.
- **CLI:**
  - `MigrationSettings(BaseSettings)` uses `env_prefix="MIGRATION_"` and `secrets_dir=secrets_dir_from_env()`, with fields `database_url: str` and `database_password: SecretStr | None`.
  - `rag-migrate [--check]`; `--check` exits 1 if anything is pending and changes nothing.
  - It prints versions only, never the conninfo.

**`migrations/sql/0001_init.sql`** (pasted):
```sql
-- 0001_init: Phase 2 schema. Applied by rag-migrate as the schema OWNER role, one transaction.
-- Never edit once applied anywhere; add 0002_*.sql (the runner refuses a changed checksum).
DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector') THEN
    RAISE EXCEPTION 'extension "vector" missing: a superuser must CREATE EXTENSION vector here';
  END IF;
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rag_runtime') THEN
    RAISE EXCEPTION 'role "rag_runtime" missing: create it in the database bootstrap';
  END IF;
END $$;

CREATE SCHEMA IF NOT EXISTS langgraph;
GRANT USAGE ON SCHEMA rag, langgraph TO rag_runtime;

CREATE TABLE rag.documents (
  tenant_id text NOT NULL,
  doc_id text NOT NULL,
  owner_user_id text NOT NULL,
  classification text NOT NULL
    CHECK (classification IN ('public','internal','confidential','restricted')),
  source_name text NOT NULL,
  embedding_model text NOT NULL CHECK (embedding_model <> ''),
  embedding_dim integer NOT NULL CHECK (embedding_dim BETWEEN 1 AND 16000),
  chunk_count integer NOT NULL CHECK (chunk_count >= 1),
  created_at timestamptz NOT NULL,
  updated_at timestamptz NOT NULL,
  PRIMARY KEY (tenant_id, doc_id)
);

-- Untyped vector: the dimension is per row (enforced by the CHECK). Classification lives ONLY on
-- documents; embedding model/dim are immutable per document version, so denormalising them is safe.
CREATE TABLE rag.chunks (
  tenant_id text NOT NULL,
  doc_id text NOT NULL,
  chunk_id text COLLATE "C" NOT NULL,          -- tie-break order must equal Python str order
  text text NOT NULL,
  embedding vector NOT NULL,
  embedding_model text NOT NULL,
  embedding_dim integer NOT NULL,
  metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
  PRIMARY KEY (tenant_id, doc_id, chunk_id),
  FOREIGN KEY (tenant_id, doc_id) REFERENCES rag.documents (tenant_id, doc_id) ON DELETE CASCADE,
  CHECK (vector_dims(embedding) = embedding_dim)
);
CREATE INDEX chunks_search_idx ON rag.chunks (tenant_id, embedding_model, embedding_dim);
-- NO hnsw/ivfflat index: search is exact (filter-before-rank). A gate test enforces this.

CREATE TABLE rag.ingest_jobs (
  tenant_id text NOT NULL,
  job_id text NOT NULL,
  user_id text NOT NULL,
  doc_id text NOT NULL,
  source_name text NOT NULL,
  classification text NOT NULL
    CHECK (classification IN ('public','internal','confidential','restricted')),
  status text NOT NULL CHECK (status IN ('queued','running','failed','completed')),
  error text,
  chunk_count integer,
  created_at timestamptz NOT NULL,
  updated_at timestamptz NOT NULL,
  lease_at timestamptz NOT NULL DEFAULT now(),   -- DB clock only
  PRIMARY KEY (tenant_id, job_id)
);
CREATE INDEX ingest_jobs_active_idx ON rag.ingest_jobs (tenant_id) WHERE status IN ('queued','running');
CREATE INDEX ingest_jobs_lease_idx ON rag.ingest_jobs (lease_at) WHERE status IN ('queued','running');

CREATE TABLE rag.traces (
  tenant_id text NOT NULL,
  trace_id text COLLATE "C" NOT NULL,
  user_id text NOT NULL,
  thread_id text NOT NULL,
  question text NOT NULL,
  effective_question text NOT NULL,
  retrieved_doc_ids text[] NOT NULL,
  retrieved_chunk_ids text[] NOT NULL,
  answer text NOT NULL,
  model_alias text NOT NULL,
  model_id text,
  prompt_version text NOT NULL,
  skill_name text,
  skill_version text,
  execution_modes text[] NOT NULL,
  citations_verified boolean NOT NULL,
  unknown_citations text[] NOT NULL,
  origin text NOT NULL CHECK (origin IN ('api','eval')),
  max_classification text
    CHECK (max_classification IN ('public','internal','confidential','restricted')),
  created_at timestamptz NOT NULL,
  PRIMARY KEY (tenant_id, trace_id)
);
CREATE INDEX traces_thread_idx ON rag.traces (tenant_id, thread_id, created_at, trace_id);

CREATE TABLE rag.feedback (
  seq bigint GENERATED ALWAYS AS IDENTITY,
  tenant_id text NOT NULL,
  feedback_id text NOT NULL,
  user_id text NOT NULL,
  trace_id text NOT NULL,
  rating text NOT NULL CHECK (rating IN ('up','down')),
  comment text,
  corrected_answer text,
  candidate_state text CHECK (candidate_state IN ('pending_review','approved','rejected')),
  reviewed_by text,
  reviewed_at timestamptz,
  created_at timestamptz NOT NULL,
  PRIMARY KEY (tenant_id, feedback_id)
);
CREATE INDEX feedback_state_idx ON rag.feedback (tenant_id, candidate_state, seq);

CREATE TABLE rag.eval_examples (
  seq bigint GENERATED ALWAYS AS IDENTITY,
  tenant_id text NOT NULL,
  example_id text NOT NULL,
  question text NOT NULL,
  relevant_doc_ids text[] NOT NULL,
  reference_answer text,
  source_feedback_id text,
  created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (tenant_id, example_id)
);
CREATE UNIQUE INDEX eval_examples_source_uq ON rag.eval_examples (tenant_id, source_feedback_id)
  WHERE source_feedback_id IS NOT NULL;

CREATE TABLE rag.episodes (
  seq bigint GENERATED ALWAYS AS IDENTITY,
  tenant_id text NOT NULL,
  user_id text NOT NULL,
  thread_id text NOT NULL,
  trace_id text NOT NULL,
  question text NOT NULL,
  answer text NOT NULL,
  created_at timestamptz NOT NULL,
  PRIMARY KEY (tenant_id, user_id, trace_id)
);
CREATE INDEX episodes_recent_idx ON rag.episodes (tenant_id, user_id, seq DESC);

-- Global, not tenant data: no RLS (allowlisted in the RLS gate test).
CREATE TABLE rag.feature_flags (
  name text PRIMARY KEY,
  enabled boolean NOT NULL,
  updated_by text,
  updated_at timestamptz NOT NULL DEFAULT now()
);

-- Row-level security: ENABLE (not FORCE). The app role is never owner/superuser/BYPASSRLS
-- (asserted at startup); the owner role bypasses, which is what lets the SECURITY DEFINER sweep work.
DO $$
DECLARE t text;
BEGIN
  FOREACH t IN ARRAY ARRAY['documents','chunks','ingest_jobs','traces','feedback','eval_examples','episodes']
  LOOP
    EXECUTE format('ALTER TABLE rag.%I ENABLE ROW LEVEL SECURITY', t);
    EXECUTE format('CREATE POLICY tenant_isolation ON rag.%I '
                   'USING (tenant_id = current_setting(''app.tenant_id'', true)) '
                   'WITH CHECK (tenant_id = current_setting(''app.tenant_id'', true))', t);
  END LOOP;
END $$;

-- The ONLY cross-tenant operation: runs as the owner (bypasses RLS), callable by the runtime role.
CREATE FUNCTION rag.fail_stale_ingest_jobs(p_lease_seconds double precision, p_error text)
RETURNS integer LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE n integer;
BEGIN
  UPDATE rag.ingest_jobs
     SET status = 'failed', error = p_error, updated_at = now(), lease_at = now()
   WHERE status IN ('queued','running')
     AND lease_at <= now() - make_interval(secs => p_lease_seconds);
  GET DIAGNOSTICS n = ROW_COUNT;
  RETURN n;
END $$;
REVOKE ALL ON FUNCTION rag.fail_stale_ingest_jobs(double precision, text) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION rag.fail_stale_ingest_jobs(double precision, text) TO rag_runtime;

-- Least-privilege DML per table (traces and eval examples are append-only for the app).
GRANT SELECT, INSERT, UPDATE, DELETE ON rag.documents, rag.chunks TO rag_runtime;
GRANT SELECT, INSERT, UPDATE ON rag.ingest_jobs, rag.feedback, rag.feature_flags TO rag_runtime;
GRANT SELECT, INSERT ON rag.traces, rag.eval_examples TO rag_runtime;
GRANT SELECT, INSERT, DELETE ON rag.episodes TO rag_runtime;
GRANT SELECT ON rag.schema_migrations TO rag_runtime;
GRANT USAGE ON ALL SEQUENCES IN SCHEMA rag TO rag_runtime;
```

**Database bootstrap** (`docker/postgres/initdb/10-bootstrap.sh`, superuser, runs only on an empty volume):
```bash
#!/usr/bin/env bash
set -euo pipefail
owner_pw="$(cat /run/secrets/rag_owner_password)"
app_pw="$(cat /run/secrets/rag_app_password)"
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname postgres \
  -v owner_pw="$owner_pw" -v app_pw="$app_pw" <<'SQL'
CREATE ROLE rag_runtime NOLOGIN;
CREATE ROLE rag_owner LOGIN PASSWORD :'owner_pw' NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS;
CREATE ROLE rag_app LOGIN PASSWORD :'app_pw' NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS IN ROLE rag_runtime;
CREATE DATABASE rag OWNER rag_owner;
CREATE DATABASE rag_test OWNER rag_owner;
\connect rag
CREATE EXTENSION IF NOT EXISTS vector;
REVOKE ALL ON DATABASE rag FROM PUBLIC;
GRANT CONNECT ON DATABASE rag TO rag_runtime;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
\connect rag_test
CREATE EXTENSION IF NOT EXISTS vector;
REVOKE ALL ON DATABASE rag_test FROM PUBLIC;
GRANT CONNECT ON DATABASE rag_test TO rag_runtime;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
SQL
```

**`docker-compose.yml`** (pasted; Phase 0b, then owned by K):
```yaml
# rag-harness-service local stack. Fixed project name: never collides with other stacks on this
# host. Postgres on 127.0.0.1:55432 only; the app on 127.0.0.1:58000 only.
name: rag-harness

services:
  db:
    image: pgvector/pgvector:0.8.7-pg17-trixie   # K pins @sha256:<index digest>
    profiles: [dev, test]
    environment:
      POSTGRES_USER: postgres
      POSTGRES_DB: postgres
      POSTGRES_PASSWORD_FILE: /run/secrets/postgres_superuser_password
    secrets: [postgres_superuser_password, rag_owner_password, rag_app_password]
    volumes:
      - pgdata:/var/lib/postgresql/data
      - ./docker/postgres/initdb:/docker-entrypoint-initdb.d:ro
    ports: ["127.0.0.1:55432:5432"]
    command: ["postgres", "-c", "max_connections=100"]
    shm_size: 256mb
    healthcheck:   # TCP on purpose: the init-time temp server listens on no TCP port
      test: ["CMD", "pg_isready", "-h", "127.0.0.1", "-p", "5432", "-U", "postgres"]
      interval: 5s
      timeout: 3s
      retries: 30
      start_period: 30s
    networks: [backend]
    restart: unless-stopped

  migrate:
    build: {context: ., target: runtime}
    image: rag-harness-service:dev
    profiles: [dev]
    command: ["rag-migrate"]
    environment:
      MIGRATION_DATABASE_URL: postgresql://rag_owner@db:5432/rag
    secrets:
      - {source: rag_owner_password, target: migration_database_password}
    depends_on:
      db: {condition: service_healthy}
    read_only: true
    networks: [backend]
    restart: "no"

  app:
    build: {context: ., target: runtime}
    image: rag-harness-service:dev
    profiles: [dev]
    env_file:
      - {path: ./compose.env, required: false}
    environment:
      STORAGE_BACKEND: postgres
      CHECKPOINTER: postgres
      DATABASE_URL: postgresql://rag_app@db:5432/rag
    secrets:
      - {source: rag_app_password, target: database_password}
      - {source: jwt_secret, target: jwt_secret}
    ports: ["127.0.0.1:58000:8000"]
    depends_on:
      db: {condition: service_healthy}
      migrate: {condition: service_completed_successfully}
    read_only: true
    tmpfs: ["/tmp:size=256m,mode=1777"]   # Starlette spools uploads over 1 MB to /tmp
    cap_drop: [ALL]
    security_opt: ["no-new-privileges:true"]
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/ready', timeout=4)"]
      interval: 15s
      timeout: 5s
      retries: 3
      start_period: 20s
    stop_grace_period: 30s
    networks: [backend]
    restart: unless-stopped

volumes:
  pgdata: {name: rag-harness-pgdata}

networks:
  backend: {name: rag-harness-backend}

secrets:
  postgres_superuser_password: {file: ./secrets/postgres_superuser_password}
  rag_owner_password: {file: ./secrets/rag_owner_password}
  rag_app_password: {file: ./secrets/rag_app_password}
  jwt_secret: {file: ./secrets/jwt_secret}
```

**`scripts/make_dev_secrets.py`** (Phase 0b):
- Creates `secrets/` with mode 0700.
- Writes each missing file (`postgres_superuser_password`, `rag_owner_password`, `rag_app_password` from `secrets.token_urlsafe(32)`, and `jwt_secret` from `token_urlsafe(48)`) with mode **0644**. File-sourced Compose secrets are bind mounts whose mode is ignored, so the postgres (uid 999) and app (uid 10001) containers must be able to read them. The 0700 directory protects them on the host.
- **Never overwrites** an existing file, because passwords are baked into the volume at first initdb.
- Always regenerates `.env.test` with mode 0600 and the lines `RAG_TEST_DATABASE_URL=postgresql://rag_app:<pw>@127.0.0.1:55432/rag_test` and `RAG_TEST_ADMIN_DATABASE_URL=postgresql://rag_owner:<pw>@127.0.0.1:55432/rag_test`.

**`.gitignore` additions:** `secrets/` and `compose.env`. `.env.test` is already covered by `.env.*`.

**`tests/pgtest.py`** (helper, pasted in essence):
```python
PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

class PgTestSettings(BaseSettings):
    # The governed runner does NOT forward shell env vars to pytest: .env.test is the channel.
    model_config = SettingsConfigDict(env_prefix="RAG_TEST_", env_file=PROJECT_ROOT / ".env.test",
                                      extra="ignore", env_ignore_empty=True)
    database_url: str | None = None        # rag_app -> rag_test (RLS applies)
    admin_database_url: str | None = None  # rag_owner -> rag_test (migrate, TRUNCATE)

@dataclass(frozen=True, slots=True)
class PgUrls:
    app: str
    admin: str

def load_pg_urls() -> PgUrls | None:
    s = PgTestSettings()
    if not (s.database_url and s.admin_database_url):
        return None
    for url in (s.database_url, s.admin_database_url):
        parts = urlsplit(url)
        if parts.hostname not in LOCAL_HOSTS or not parts.path.lstrip("/").endswith("_test"):
            raise RuntimeError("refusing destructive Postgres tests against a non-local or non-*_test database")
    return PgUrls(app=s.database_url, admin=s.admin_database_url)

def truncate_all(admin_url: str) -> None:   # every rag/langgraph table except the two migration ledgers
    ...  # SELECT schemaname, tablename FROM pg_tables ...; TRUNCATE via psycopg.sql.Identifier ... RESTART IDENTITY CASCADE

@asynccontextmanager
async def open_test_database(app_url: str) -> AsyncIterator[PostgresDatabase]:
    db = PostgresDatabase(app_url, min_size=1, max_size=4, timeout_s=5.0,
                          statement_timeout_ms=15_000, name="rag-test")
    await db.open()
    try:
        yield db
    finally:
        await db.close()
```

**Root `tests/conftest.py` additions:**
```python
@pytest.fixture(scope="session")
def pg_urls() -> PgUrls:
    urls = load_pg_urls()
    if urls is None:
        pytest.skip("Postgres tests need RAG_TEST_DATABASE_URL and RAG_TEST_ADMIN_DATABASE_URL "
                    "(environment or .env.test)")
    return urls

@pytest.fixture(scope="session")
def pg_migrated(pg_urls: PgUrls) -> PgUrls:        # sync: no event-loop scope issues
    from rag_harness_service.migrations.runner import migrate
    migrate(pg_urls.admin)
    return pg_urls

@pytest.fixture
def pg_clean(pg_migrated: PgUrls) -> PgUrls:
    truncate_all(pg_migrated.admin)
    return pg_migrated

@pytest.fixture
async def pg_db(pg_clean: PgUrls) -> AsyncIterator[PostgresDatabase]:
    async with open_test_database(pg_clean.app) as db:
        yield db
```
The pool is per test because pytest-asyncio runs a fresh loop per function and pools are bound to their loop.

**Contract-test pattern** (`tests/contract/conftest.py`, frozen after Phase 0b). Every contract test runs against the in-memory reference **and** against Postgres:
```python
POSTGRES_CLASSES = {
    "vectors": "rag_harness_service.repositories.postgres.vector:PostgresVectorRepository",
    "jobs": "rag_harness_service.repositories.postgres.jobs:PostgresJobRepository",
    "traces": "rag_harness_service.repositories.postgres.records:PostgresTraceRepository",
    "feedback": "rag_harness_service.repositories.postgres.records:PostgresFeedbackRepository",
    "eval_dataset": "rag_harness_service.repositories.postgres.records:PostgresEvalDatasetRepository",
    "episodes": "rag_harness_service.repositories.postgres.records:PostgresEpisodicMemory",
    "flags": "rag_harness_service.repositories.postgres.flags:PostgresFlagStore",
}

class MemoryRepos:
    backend = "memory"
    db = None
    def __init__(self) -> None:
        self.eval_dataset = InMemoryEvalDatasetRepository()
        self.vectors = InMemoryVectorRepository()
        self.jobs = InMemoryJobRepository()
        self.traces = InMemoryTraceRepository()
        self.feedback = InMemoryFeedbackRepository(eval_dataset=self.eval_dataset)
        self.episodes = InMemoryEpisodicMemory()
        self.flags = InMemoryFlagStore()

class PostgresRepos:
    """Lazy, so a slice's contract tests pass as soon as ITS class exists."""
    backend = "postgres"
    def __init__(self, db: PostgresDatabase) -> None:
        self.db, self._built = db, {}
    def __getattr__(self, name: str):
        if name.startswith("_") or name not in POSTGRES_CLASSES:
            raise AttributeError(name)
        if name not in self._built:
            module, _, cls = POSTGRES_CLASSES[name].partition(":")
            self._built[name] = getattr(importlib.import_module(module), cls)(self.db)
        return self._built[name]

@pytest.fixture(params=["memory", pytest.param("postgres", marks=pytest.mark.postgres)])
def backend(request: pytest.FixtureRequest) -> str:
    return request.param

@pytest.fixture
def pg_target(backend: str, request: pytest.FixtureRequest) -> PgUrls | None:
    # sync fixture: getfixturevalue here never re-enters the event loop
    return None if backend == "memory" else request.getfixturevalue("pg_clean")

@pytest.fixture
async def repos(pg_target: PgUrls | None) -> AsyncIterator[MemoryRepos | PostgresRepos]:
    if pg_target is None:
        yield MemoryRepos()
    else:
        async with open_test_database(pg_target.app) as db:
            yield PostgresRepos(db)
```

**Phase 0b gate tests:**
- `tests/pg/test_pg_schema_gates.py`:
  1. Every `rag` table with a `tenant_id` column has `relrowsecurity` and a `tenant_isolation` policy. Tables without `tenant_id` are a subset of `{feature_flags, schema_migrations}`.
  2. There is no `hnsw` or `ivfflat` index in schema `rag`.
  3. The app role has no CREATE on schema `rag` or `langgraph`.
  4. Connected as the app role: `rolsuper` and `rolbypassrls` are false, and it is not a member of any owner of a `rag` table.
  5. The admin inserts a document plus chunk for tenant `t1`. The app role then sees **0** rows outside `tenant_tx`, 0 rows inside `tenant_tx("t2")`, and 1 inside `tenant_tx("t1")` from a query **without** a WHERE clause. An `INSERT` with `tenant_id='t2'` inside `tenant_tx("t1")` fails the `WITH CHECK` (`InsufficientPrivilege`).
  6. A source-scan gate: only `repositories/postgres/{flags,jobs,startup}.py` may reference `global_tx`.
- `tests/pg/test_pg_migrations.py`:
  1. A second `migrate()` applies nothing.
  2. `--check` returns 0 when nothing is pending.
  3. A changed checksum, done by monkeypatching `load_migrations`, raises `MigrationError`.
  4. An unknown applied version (admin inserts 999, removed in `finally`) raises.
  5. The checkpointer version equals `len(PostgresSaver.MIGRATIONS) - 1`.
  6. A pure unit test checks gap and duplicate detection.

**Phase 0 done means:**
- `<runner> -- --project-dir . -- tests -q -m "not postgres"` passes: 545 tests plus the new ones.
- `ruff format` and `ruff check` are clean.
- With the database up, `-m postgres` passes the schema and migration gates.
- The contract tests' **postgres** parameters error only with "Can't instantiate abstract class …" until each slice lands. That is the expected red, and each slice turns its own tests green.

---

## 3. Slices (parallel after Phase 0; disjoint files)

Rules from Phase 1 still apply:
- Test file basenames are globally unique.
- No slice edits `pyproject.toml`, `uv.lock`, `tests/fakes.py`, `tests/conftest.py`, `tests/pgtest.py`, `tests/contract/conftest.py`, `repositories/base.py`, `models/domain.py`, `core/config.py`, `core/exceptions.py` or `migrations/sql/*`.
- A missing contract goes through the master.
- Every Postgres SQL statement is **schema-qualified** and **parameterized**.
- Every tenant-scoped statement runs inside `db.tenant_tx(tenant_id)` **and** still carries `WHERE tenant_id = %s`, for index use and clarity.

### Slice V: vector repository on Postgres
- **Owns:** `repositories/postgres/vector.py`, `tests/contract/test_contract_vector.py`, `tests/pg/test_pg_vector_search.py`.
- **`upsert_document`:**
  1. Validate first, with the same `ValueError`s as the in-memory reference.
  2. In one `tenant_tx`: `SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))` with key `f"doc:{tenant_id}:{doc_id}"`. Neither id can contain `:`.
  3. `SELECT` the document row and build the `DocumentInfo`, then call `guard(info_or_none)`. Whatever it raises propagates, and the transaction rolls back.
  4. Upsert the document row: `INSERT … ON CONFLICT (tenant_id, doc_id) DO UPDATE` setting everything except `owner_user_id` and `created_at`. `updated_at` and `created_at` are Python `datetime.now(UTC)`.
  5. `DELETE FROM rag.chunks WHERE tenant_id=%s AND doc_id=%s`, then `cur.executemany(INSERT …)`. Pass `embedding=Vector(list(e))` and `metadata=Jsonb(dict(m))`.
- **`delete_document` and `reclassify_document`:** same lock, read, then guard. Delete removes the document row (chunks cascade) and returns the old `chunk_count`. Reclassify runs `UPDATE rag.documents SET classification, updated_at … RETURNING *`.
- **`search`:**
  - Return `[]` if `top_k <= 0`.
  - `qnorm = np.linalg.norm(query)`.
  - SQL (for a zero-norm query, replace the `CASE` with `0.0::float8`):
    ```sql
    SELECT c.doc_id, c.chunk_id, c.text, c.embedding, c.embedding_model, c.metadata, d.classification,
           CASE WHEN vector_norm(c.embedding) = 0 THEN 0.0::float8
                ELSE 1.0 - (c.embedding <=> %(q)s) END AS score
    FROM rag.chunks c JOIN rag.documents d ON d.tenant_id = c.tenant_id AND d.doc_id = c.doc_id
    WHERE c.tenant_id = %(t)s AND c.embedding_model = %(m)s AND c.embedding_dim = %(dim)s
      AND d.classification = ANY(%(allowed)s)
    ORDER BY score DESC, c.chunk_id ASC LIMIT %(k)s
    ```
  - Convert the returned vector with a helper that accepts both `np.ndarray` and pgvector `Vector`: `tuple(float(x) for x in …)`.
- **`count_stale_embeddings`:** `count(*)` over the same join with `(embedding_model, embedding_dim) <> (%s, %s)` and classification in the allowed set.
- **Tests, contract** (both backends; the existing `test_data_vector_memory.py` stays as is):
  - every case from `test_data_vector_memory.py`, ported
  - each `ValueError` leaves nothing written
  - a replacement keeps owner and `created_at` and updates `source_name`, `chunk_count` and the embeddings
  - `get_document` is tenant-scoped
  - delete with a guard: a raising guard leaves the document; the guard is not called when the document is absent; the return value is the chunk count
  - reclassify changes search visibility for a lower-clearance caller; a raising guard leaves the classification; absent returns `None`
  - **same dimension, different model is never compared**
  - `count_stale_embeddings` ignores unreadable documents and other tenants
  - zero-norm parity
  - scores equal numpy cosine within `abs=1e-5` (float4)
  - exactly representable embeddings (0.0, 0.5, 1.0) round-trip exactly
  - **race:** `asyncio.gather` of 8 upserts of one new `doc_id` by 8 owners, each guard raising `PermissionError` when `existing is not None and existing.owner_user_id != me`. Exactly 1 succeeds, the other 7 raise exactly `PermissionError`, and the final owner is the winner.
- **Tests, PG-only:**
  - **selective-filter recall:** tenant B has 500 chunks nearer the query, tenant A has 3. A at `top_k=3` returns exactly A's 3. The same holds for classification: 500 nearer restricted chunks against 3 internal ones.
  - a raw unfiltered `SELECT count(*)` inside `tenant_tx("A")` equals A's count
  - chunk ids that differ only in case or in `-` versus `_` sort in Python order

### Slice J: jobs repository and job maintenance
- **Owns:** `repositories/postgres/jobs.py`, `services/job_maintenance.py`, `tests/contract/test_contract_jobs.py`, `tests/data/test_data_job_maintenance.py`.
- **`create`:**
  - In `tenant_tx`: `pg_advisory_xact_lock(hashtextextended('jobs:'||tenant, 0))`.
  - If a cap is given, `SELECT count(*) … status IN ('queued','running')` and raise `IngestCapacityError(details={"max_active": n})` at or above the cap.
  - `INSERT`; a unique violation becomes `ValueError`.
- **`update`:** `UPDATE … SET status, error, chunk_count = COALESCE(%s, chunk_count), updated_at = %s (Python UTC now), lease_at = now() … RETURNING *`. No row raises `JobNotFoundError`.
- **`heartbeat`:** group keys by tenant; one `tenant_tx` per tenant: `UPDATE … SET lease_at = now() WHERE tenant_id=%s AND job_id = ANY(%s) AND status IN (…)`.
- **`fail_stale`:** `global_tx`: `SELECT rag.fail_stale_ingest_jobs(%s, %s)`.
- **`JobMaintenance`:**
  - `start()` awaits `run_once()` (the startup sweep), then creates the loop task.
  - `run_once()` runs **heartbeat first, then sweep**, so this process's own jobs can never be swept.
  - The loop catches and logs `Exception` per tick and keeps going.
  - `stop()` cancels and awaits the loop.
- **Tests, contract:**
  - the old job tests, ported
  - the cap under `gather` of 10 creates with max 3: exactly 3 succeed and 7 raise `IngestCapacityError`
  - `count_active`
  - `fail_stale(lease_seconds=0)` fails every active job across tenants and leaves completed jobs alone
  - with `lease_seconds=0.5`, after 0.6 s, a job heartbeated just before the sweep survives while the other fails
  - heartbeat on a finished job does nothing
- **Tests, data:** with in-memory jobs: the startup sweep marks a stale job failed with `INGEST_INTERRUPTED_ERROR`; the loop heartbeats active keys; `stop()` is clean; a raising repository does not kill the loop.

### Slice R: records, flags, feedback review
- **Owns:** `repositories/postgres/records.py`, `repositories/postgres/flags.py`, `services/feedback.py`, `schemas/feedback.py`, `api/v1/feedback.py`, `tests/contract/test_contract_records.py`, `tests/contract/test_contract_flags.py`, `tests/api/test_api_feedback_review.py`, `tests/data/test_data_feedback_redaction.py`.
- **Traces:** `INSERT … ON CONFLICT (tenant_id, trace_id) DO NOTHING`, which is first-write-wins. `list_for_thread` orders by `created_at, trace_id`. Arrays become tuples.
- **Feedback:**
  - `add` turns a unique violation into `ValueError`. `list_for_tenant` orders by `seq`.
  - `resolve_candidate` runs `UPDATE … SET candidate_state, reviewed_by, reviewed_at = now() WHERE … AND candidate_state = 'pending_review' RETURNING *`. With no row, a `SELECT` decides between `FeedbackNotFoundError` and `CandidateNotPendingError`.
  - When approved, it inserts the eval example **in the same `tenant_tx`**. A unique violation becomes `ValueError` and rolls back.
- **Eval dataset:** ordered by `seq`.
- **Episodes:** `INSERT … ON CONFLICT DO NOTHING`, then trim beyond `max_per_user` in the same transaction. `recent` uses `ORDER BY seq DESC LIMIT`.
- **Flags:** `global_tx`. `set` is `INSERT … ON CONFLICT (name) DO UPDATE` with `updated_by`. `all()` skips names that are no longer in `FlagName`, with a warning.
- **`FeedbackService.submit`:** redact `comment` and `corrected_answer` with `redact_pii`.
- **`CandidateReviewService`:**
  - Admin role required, otherwise `AuthorizationError`. The tenant comes from the reviewer.
  - A candidate is visible only if `trace.max_classification` is `None` or readable by the reviewer; otherwise `FeedbackNotFoundError`.
  - Approval builds `EvalExample(example_id=uuid4().hex, question=trace.effective_question, relevant_doc_ids=request ids or trace.retrieved_doc_ids, reference_answer=record.corrected_answer, source_feedback_id=…)`. A trace that has gone missing raises `ConflictError`.
- **Routes** (feedback router, auth at router level):
  - `GET /feedback/candidates?limit=` (admin) returns `{candidates: [{feedback_id, trace_id, rating, comment, corrected_answer, question, answer, created_at}]}`.
  - `POST /feedback/candidates/{feedback_id}/review` (admin) takes `{decision: "approve"|"reject", relevant_doc_ids?: [≤50, each DOC_ID_RE]}` and returns `{feedback_id, candidate_state, eval_example_id}`.
- **Tests:**
  - contract: idempotent trace save; order with ids differing in case; tenant scope; `max_classification` round-trips
  - contract, feedback: order; duplicates; `get`; compare-and-set race (two concurrent approvals give one winner and one `CandidateNotPendingError`); approve inserts exactly one example and reject inserts none; each validation `ValueError`
  - contract, eval: duplicates
  - contract, episodes: idempotent; recent order; trim with `max_per_user=3`, building the instance by backend from `repos.db`
  - flags: unset gives `None`; set and get; `all`; `updated_by` persists (PG)
  - API: non-admin 403; cross-tenant 404; unreadable classification 404; approve then the eval count goes up by one and links the source; a second review 409; reject
  - redaction of a card number and an email in the comment and the correction

### Slice C: Postgres checkpointer
- **Owns:** `repositories/checkpoint.py`, `tests/harness/test_harness_pg_checkpointer.py`, `tests/data/test_data_checkpoint_factory.py`.
- **`PostgresCheckpointerFactory.open()`:**
  1. Create `AsyncConnectionPool(build_conninfo(...), min_size=checkpoint_pool_min_size, max_size=checkpoint_pool_max_size, timeout=db_pool_timeout_seconds, name="rag-checkpoints", open=False, check=AsyncConnectionPool.check_connection, kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row, "options": f"-c search_path=langgraph -c statement_timeout={ms}"})`.
  2. `await pool.open(wait=True, timeout=…)`.
  3. Verify `SELECT max(v) AS v FROM checkpoint_migrations` equals `len(AsyncPostgresSaver.MIGRATIONS) - 1`. A missing table (`UndefinedTable`) or a mismatch raises `ConfigurationError("checkpointer schema not migrated: run rag-migrate")`.
  4. Yield `AsyncPostgresSaver(pool, serde=JsonPlusSerializer(allowed_msgpack_modules=None))`.
  5. Close the pool in `finally`.
- **Never call `setup()` at runtime.** The app role has no CREATE privilege and would fail anyway, which is a structural guard.
- `build_checkpointer_factory` returns it for `POSTGRES`.
- **Tests** (in `tests/harness` so they can reuse `stack_factory(saver=…)`; marked `postgres`):
  - a HITL query interrupts; **close the factory, reopen a new one, build a new `RagService`**; resume works and the turn is answered, which is persistence across restart
  - `list_checkpoints`; rewind fork and replay; another tenant's thread is 404
  - 5 concurrent queries on different threads complete
  - **caplog shows no "Blocked deserialization" record** anywhere
  - a factory whose `search_path` points at an empty schema raises `ConfigurationError`
  - update the existing factory test (POSTGRES no longer raises)

### Slice D: documents, ingest policy, stale-embedding flag
- **Owns:** `services/document_policy.py`, `services/documents.py`, `services/ingestion.py`, `schemas/documents.py`, `api/v1/documents.py`, `harness/retrieval.py`, `harness/agents.py`, `tests/data/test_data_document_policy.py`, `tests/data/test_data_ingestion_service.py`, `tests/data/test_data_ingest_limits.py`, `tests/api/test_api_documents.py`, `tests/harness/test_harness_stale_embeddings.py`.
- **`document_policy.py`** is the single chokepoint for document mutation; all functions are pure:
  - `check_replace(identity, existing, new, *, admin_role)`:
    1. Absent means OK.
    2. Unreadable gives `ConflictError("doc_id is not available")`, unchanged from Phase 1.
    3. A non-owner who is not admin gets `DocumentOwnershipError`.
    4. Lowering the classification without admin gives `DeclassificationForbiddenError`.
  - `check_mutation(identity, existing, *, admin_role)`: unreadable gives `DocumentNotFoundError`; a non-owner who is not admin gets `DocumentOwnershipError`.
  - `check_reclassify(...)`: `check_mutation`, plus the new level within clearance (else `ClearanceExceededError`), plus a lowering needs admin.
  - `visible(identity, info)`.
- **Ingestion:**
  - Both the submit pre-check and the guard call `check_replace`.
  - `jobs.create(job, max_active_per_tenant=settings.ingest_max_active_jobs_per_tenant)`.
  - `asyncio.Semaphore(ingest_max_concurrent_jobs)` around `_ingest`. The job stays `queued` while waiting. Cancelling a waiting job marks it failed.
- **`DocumentService`:**
  - validates `DOC_ID_RE`
  - `get` raises `DocumentNotFoundError` for absent or unreadable documents
  - `delete` calls the repository delete with a guard from `check_mutation`; a result of 0 raises `DocumentNotFoundError`
  - `reclassify` calls the repository with a guard from `check_reclassify`; `None` raises `DocumentNotFoundError`
- **Routes:**
  - `GET /rag/documents/{doc_id}` returns `DocumentResponse{doc_id, source_name, classification, chunk_count, embedding_model, created_at, updated_at, owned_by_caller}`. It never returns other users' ids.
  - `PATCH /rag/documents/{doc_id}` with `{classification}` returns 200 `DocumentResponse`.
  - `DELETE /rag/documents/{doc_id}` returns 204.
- **Retrieval:**
  - Add `retrieve_with_diagnostics(...) -> RetrievalResult(chunks, stale_embedding_chunks)`. `retrieve_chunks` stays as the wrapper. Count stale embeddings **only when the hits are empty**.
  - The retrieve node adds `RETRIEVAL_STALE_EMBEDDINGS` to `RETRIEVAL_EMPTY` when the stale count is above zero, and logs a warning with the tenant, the model and the count (ids only).
- **Gate test:** a source scan asserts that every `upsert_document(`, `delete_document(` and `reclassify_document(` call in `src/` (outside `repositories/`) passes `guard=`.
- **Tests:**
  - the policy table, every branch
  - ingestion by the same user, by an admin, by a non-owner reader (403 `DOCUMENT_OWNER_REQUIRED`), and by an unreadable caller (409); the existing Phase 1 replace tests keep passing
  - the cap gives 429 `INGEST_CAPACITY_EXCEEDED` with no job created
  - the concurrency cap keeps the third job queued while two hold the slots (use gated embeddings)
  - API: 404 for unreadable, 403 for non-owner, admin succeeds, a non-admin lowering gives 403, reclassify then a lower-clearance query no longer retrieves the document, delete then `count` is 0, and every route returns 401 without a token
  - harness: a chunk seeded with model `old/model` sets the flag; a stale chunk that is unreadable does not

### Slice A: application wiring (lands after V, J, R, C and D)
- **Owns:** `container.py`, `api/deps.py`, `api/v1/router.py`, `schemas/common.py`, `gateway/validation.py`, `repositories/postgres/startup.py`, `tests/api/test_api_auth.py`, `tests/api/test_api_docs_and_env.py`, `tests/api/test_api_readiness.py`, `tests/data/test_data_alias_validation.py`, `tests/pg/test_pg_app_lifecycle.py`.
- **`build_container`:**
  - Selects the repositories by `storage_backend`. For Postgres it builds one `PostgresDatabase.from_settings`, the Postgres repositories, `PostgresFlagStore` and `PostgresEpisodicMemory`.
  - Container gains `database: PostgresDatabase | None`.
  - It calls `validate_model_aliases(settings, models)` (a `ConfigurationError` listing every bad alias among `chat_alias_fast`, `chat_alias_synthesis`, `embedding_alias` and `eval_judge_alias`).
- **Lifespan** uses an `AsyncExitStack`; the order is load-bearing:
  ```python
  async with AsyncExitStack() as stack:
      if container.database:
          await container.database.open(); stack.push_async_callback(container.database.close)
          await verify_database(container.database)
      checkpointer = await stack.enter_async_context(container.checkpointer_factory.open())
      ...build graph, RagService, EvalService; set app.state...
      await container.job_maintenance.start(); stack.push_async_callback(container.job_maintenance.stop)
      stack.push_async_callback(container.ingestion.aclose)   # LIFO: runs FIRST, DB still open
      yield
  ```
- **`verify_database`:**
  - Refuse a superuser or `BYPASSRLS` role, or a role that is a member of any `rag` table owner (`bool_or(pg_has_role(current_user, c.relowner, 'USAGE'))`). The message must say *why*: owners bypass row-level security.
  - The `vector` extension must be present.
  - `max(version)` from `rag.schema_migrations` lower than `latest_version()` raises `ConfigurationError("…run rag-migrate")`. Higher than it gives a warning.
- **Readiness:** `GET /api/v1/ready` needs no authentication. Memory returns 200 `{"status":"ready"}`. Postgres returns 200 if `db.ping(timeout_s=2)`, else 503 `SERVICE_UNAVAILABLE` with no details. The auth gate test gets an explicit `OPEN_ROUTES = {"/api/v1/health", "/api/v1/ready"}` allowlist.
- **Tests:**
  - readiness: memory 200; Postgres with the pool closed after startup gives 503
  - alias validation: each bad alias, and all of them listed together
  - **PG lifecycle**, using `create_app(make_settings(storage_backend="postgres", checkpointer="postgres", database_url=<app URL>), model_provider=FakeModelProvider())`:
    1. ingest, query, PUT a flag, post feedback
    2. exit the lifespan and build a **new app**
    3. the job is still completed, the flag persisted, the checkpoints are listed, and feedback on the old trace works
    4. an admin-inserted `running` job with a lease 1 hour old is `failed` with `INGEST_INTERRUPTED` after startup
  - **owner bypass refused:** `create_app` with `database_url=<admin URL>` raises `ConfigurationError` in the lifespan
  - schema behind: monkeypatch `latest_version` up by one, which raises `ConfigurationError`

### Slice K: Docker, docs, config surface (lands last)
- **Owns:** `Dockerfile`, `.dockerignore`, `docker-compose.yml` (from Phase 0b), `compose.env.example`, `README.md`, `.env.example`, `tests/core/test_core_container_files.py`.
- **`Dockerfile`:**
  ```dockerfile
  # syntax=docker/dockerfile:1.7
  ARG PYTHON_IMAGE=python:3.12-slim-trixie   # pin @sha256 digest
  FROM ghcr.io/astral-sh/uv:0.13.13 AS uv

  FROM ${PYTHON_IMAGE} AS builder
  COPY --from=uv /uv /uvx /bin/
  ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0 UV_NO_DEV=1 \
      UV_PROJECT_ENVIRONMENT=/app/.venv
  WORKDIR /app
  RUN --mount=type=cache,target=/root/.cache/uv \
      --mount=type=bind,source=uv.lock,target=uv.lock \
      --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
      uv sync --locked --no-install-project --no-editable
  COPY pyproject.toml uv.lock README.md LICENSE ./
  COPY src ./src
  RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-editable

  FROM ${PYTHON_IMAGE} AS runtime
  RUN groupadd --system --gid 10001 app \
   && useradd --system --uid 10001 --gid 10001 --no-create-home --home-dir /nonexistent \
      --shell /usr/sbin/nologin app
  COPY --from=builder /app/.venv /app/.venv      # root-owned: the app user cannot modify code
  ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
      LANGGRAPH_STRICT_MSGPACK=true RAG_SECRETS_DIR=/run/secrets
  WORKDIR /app
  USER 10001:10001
  EXPOSE 8000
  HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=4)"]
  CMD ["uvicorn", "rag_harness_service.main:app", "--host", "0.0.0.0", "--port", "8000", \
       "--timeout-graceful-shutdown", "20", "--no-server-header"]
  ```
- **`.dockerignore`:** `.git`, `.venv`, `.env`, `.env.*` (keep `!.env.example`), `compose.env`, `secrets/`, `.kt/`, `.claude/`, `.pytest_cache/`, `.ruff_cache/`, `**/__pycache__`, `tests/`, `docker/`, `docker-compose.yml`, `*.md` except `README.md`.
- **README "Run with Docker" section:**
  - prerequisites
  - `make_dev_secrets` and `compose.env`
  - profiles: `test` is the database only; `dev` is db, migrate and app
  - ports 55432 and 58000 (localhost only)
  - migrations as an explicit step
  - the roles `rag_owner`, `rag_app` and `rag_runtime`, and why
  - secrets mode 0644 inside a 0700 directory, with the reason
  - durability semantics: the job lease, one replica
  - teardown, including "**never** `docker volume prune` or `docker system prune` on this host"
  - the pool-size formula: replicas × (`DB_POOL_MAX_SIZE` + `CHECKPOINT_POOL_MAX_SIZE`) + 10 ≤ `max_connections`
  - the updated environment-variable table, and the updated known gaps (§1 "Out" plus the remaining Phase 1 items)
- **`.env.example`:** every new variable.
- **Static gate test** (YAML plus text):
  - `name: rag-harness`
  - every published port starts with `127.0.0.1:`
  - no service uses `network_mode: host`
  - no `environment` value has a key matching `PASSWORD|SECRET|KEY` with a literal value
  - the volume and network have explicit names
  - the Dockerfile has a numeric non-root `USER` and a `HEALTHCHECK`, and no `ARG`/`ENV` line with secret-looking names other than `RAG_SECRETS_DIR`
  - `.dockerignore` covers `.env`, `secrets/` and `.venv`

### Order and integration
1. Phase 0a lands, then Phase 0b.
2. V, J, R, C, D and K start together. **V, J, R, C and D land in any order**; each one's gate is its postgres contract parameters going green.
3. **A lands after all five.** Its lifecycle test needs every Postgres class.
4. **K lands last.** The README describes the integrated behavior, and the image build plus the dev-profile smoke test (§6) run against A's wiring.

---

## 4. Risky points and how each is resolved

- **R1. pgvector filtering versus "filter before rank".**
  - **The problem.** With an ANN index, Postgres still never returns a forbidden row; the WHERE clause holds. Completeness breaks instead: post-filtering can return fewer than `top_k` allowed rows, and iterative scans are capped by `max_scan_tuples`.
  - **Resolution.** **Exact scan, no ANN index.**
    - The btree on `(tenant_id, embedding_model, embedding_dim)` plus the join to `documents` filters first, and ORDER BY/LIMIT ranks after. That is SQL semantics, and it is identical to the in-memory store.
    - Gates: the "no hnsw/ivfflat index in `rag`" schema test, and the 500-against-3 selective-filter recall test.
  - **Future path (Phase 3), only with those two gates kept green:**
    - partition `chunks` by tenant, or add a per-tenant partial expression HNSW `((embedding::vector(D)) vector_cosine_ops) WHERE tenant_id = … AND embedding_model = …` for large tenants
    - `SET LOCAL hnsw.iterative_scan = strict_order` and an `ef_search` well above `top_k`
    - an exact fallback whenever fewer than `top_k` rows come back while the filtered count is at least `top_k`
  - **Cost.** Exact scan is linear in the tenant's chunks for the active model. Measure; my rough expectation is tens of milliseconds per 10⁴ to 10⁵ rows at 1024 dimensions.
  - `halfvec` is unnecessary without an index.
- **R2. The atomic overwrite guard under concurrent transactions.**
  - **Why not `SELECT … FOR UPDATE`.** It cannot lock a row that does not exist yet. Two first uploads of the same `doc_id` would both see "absent", and ownership would go to whoever commits last.
  - **Why not SERIALIZABLE.** It works, but it needs retry loops everywhere.
  - **Resolution.** `pg_advisory_xact_lock(hashtextextended('doc:'||tenant||':'||doc, 0))` as the first statement of the transaction. The `SELECT` that follows sees the previous holder's committed state, because under READ COMMITTED each statement takes a fresh snapshot and the lock is released at commit.
  - **Safety notes.** Each transaction takes one document lock, so there are no deadlocks. A 64-bit hash collision only over-serializes. The lock covers upsert, delete and reclassify. The guard is synchronous and makes no database calls, so it cannot deadlock.
  - **Proof.** The 8-way race test.
- **R3. Tenant isolation at the SQL level.**
  - **Layer 1.** `tenant_tx` is the only path to tenant rows. `set_config(…, true)` is transaction-local, so a pooled connection never carries the setting into another request.
  - **Layer 2.** RLS on every tenant table, failing closed: an unset setting is NULL or `''`, so nothing matches.
  - **Layer 3.** The contract tests run **as `rag_app`**. A repository method that forgets `tenant_tx` sees zero rows and fails its contract test, so "forgot tenant scoping" fails loudly in CI rather than in production.
  - **Why ENABLE but not FORCE.** FORCE only matters when the app connects as the owner. That case is refused at startup by `verify_database`, which also catches the subtle "member of the owner role" bypass. FORCE would also make the owner-run SECURITY DEFINER sweep see nothing, unless the owner had `BYPASSRLS`. Many managed Postgres services do not grant that attribute freely; I have not verified this for any specific provider. An equivalent FORCE variant uses `TO rag_runtime` and `TO rag_owner USING (true)` policies; it adds surface and no protection here.
  - **Is RLS worth it?** Yes. Cross-tenant leakage is this service's top-severity bug class. In memory, isolation is structural (dicts keyed by tenant). In SQL it would otherwise be one WHERE clause per query; RLS turns it back into a database invariant for roughly 40 lines.
- **R4. Pool sizing and lifespan ordering.**
  - **Two pools.** The checkpointer needs `dict_row`, `prepare_threshold=0`, autocommit and its own `search_path`; the app pool uses autocommit plus explicit transactions. Defaults are max 10 each.
  - **Pools are created inside the lifespan.** The async pool is bound to the event loop, and the saver captures the running loop.
  - **Shutdown order** (LIFO through the exit stack): `ingestion.aclose()` first, while the database is open, so cancelled jobs get recorded as failed; then the maintenance stop; then the checkpointer pool; then the app pool.
  - uvicorn's `--timeout-graceful-shutdown 20` must fit inside compose's `stop_grace_period: 30s`.
  - **PgBouncer.** If it is ever introduced in transaction mode, set `prepare_threshold=None` on the app pool. The psycopg 3.2+ conditions for keeping prepared statements: PgBouncer 1.22+, `max_prepared_statements` above 0, libpq 17+.
- **R5. LangGraph checkpointer settings.**
  - Use a pool, not `from_conn_string`. A single connection serializes everything behind one lock.
  - Pass the kwargs `from_conn_string` uses, plus `options=-c search_path=langgraph`.
  - **Use an explicit strict serializer** rather than relying on the environment variable, which is read once at import. Keep `LANGGRAPH_STRICT_MSGPACK=true` in the image as a backstop.
  - Strict mode **degrades silently**. The caplog gate in C's test is the only detector, so it is mandatory.
  - The tables live in schema `langgraph`, apart from ours. There is no `setup()` at runtime; the version check is at startup.
- **R6. Migrations at startup versus as an explicit step.** **Explicit** (`rag-migrate`, compose's `migrate` one-shot with `service_completed_successfully`):
  - Startup migrations would put DDL-capable owner credentials into every app replica and make N replicas race.
  - The app only *verifies* the version. It refuses when behind and warns when ahead, which allows expand/contract deploys.
  - The runner serializes on a session advisory lock and refuses checksum drift.
- **R7. Idempotent trace save.** `ON CONFLICT (tenant_id, trace_id) DO NOTHING` matches in-memory first-write-wins, and concurrent saves cannot raise. Replay already mints a new trace id, as in Phase 1. Traces are append-only for `rag_app` (no UPDATE grant).
- **R8. Embedding dimension handling.**
  - The `vector` column is untyped, `embedding_dim` is stored per row, and `CHECK (vector_dims(embedding) = embedding_dim)` enforces it.
  - Upsert refuses mixed dimensions, mixed models or an empty model.
  - **Search filters by (model, dimension).** That closes a Phase 1 bug that was worse than skipping: two different 1024-dimension models were silently scored against each other.
  - Zero norms are guarded against NaN.
  - **float4 storage.** Scores match within about 1e-6 and round-tripped embeddings are float32-rounded. Contract tests use `approx(abs=1e-5)` and exactly representable values.
  - **The silent "insufficient context" case** after an alias change now shows as `retrieval_stale_embeddings`, counted over readable documents only.
- **R9. Collation** (the thing most people miss). The official image initializes with en_US.UTF-8, whose ordering ignores punctuation and case at the first level. Phase 1's tie-break `chunk_id ascending` (Python codepoint order) would differ, and so would trace order. Resolution: the `COLLATE "C"` column definitions on `chunk_id` and `trace_id` act as a chokepoint, because no query can forget them. A contract test uses ids that differ in case and in `-` versus `_`.
- **R10. Durable jobs.**
  - **Why a lease rather than "mark everything running as failed at startup".** The naive startup sweep would kill a *live* replica's jobs.
  - **Mechanism.** The lease is refreshed on create, update and heartbeat (every 30 s). The sweep runs at startup and on every tick: jobs at least 300 s stale become failed with `INGEST_INTERRUPTED`. Heartbeat always runs before sweep.
  - **Edge case.** A process stalled for more than the lease can be swept and later write `completed`. That outcome is accepted, because its chunks really were written; the Phase 1 test also permits that transition.
  - Graceful shutdown still fails in-flight jobs immediately, as today.
- **R11. Secrets in Compose.**
  - **Why secret files and not environment variables.** Environment variables are visible through `docker inspect`. So passwords and the JWT secret are Compose secret files read through `secrets_dir`, and only non-secret config goes through `compose.env`.
  - **Least privilege by service.** The app mounts only `database_password` and `jwt_secret`; the migrator mounts only the owner password.
  - **Permissions.** File-sourced secrets ignore `mode`, so the files are 0644 inside a 0700 `secrets/` directory.
  - **Startup guards.** A database password inside `DATABASE_URL` is refused outside development. Conninfo is never logged.
- **R12. Running as non-root.**
  - UID 10001, and the venv is owned by root and read-only to the app.
  - `read_only: true`, a tmpfs `/tmp` (upload spooling needs it), `cap_drop: ALL` and `no-new-privileges`.
  - Postgres keeps its own entrypoint, which drops privileges with gosu.
- **R13. Health and readiness.** `/health` stays as the image `HEALTHCHECK`; it does not depend on the database. `/ready` checks the pool and is the compose healthcheck. Both are explicitly allowlisted in the auth gate. `/ready` leaks no details.
- **R14. The governed runner and test configuration.** The runner does not forward shell environment variables, so `.env.test` is the channel; the variables still win when they are present. Guards: destructive fixtures refuse a non-local or non-`*_test` database. Tests run as `rag_app`, and only migrate and TRUNCATE use the owner URL.
- **R15. Known gap that remains:** per-thread locks are per process. Run one app replica, or use sticky routing, until Phase 3 adds a lease or fencing design. This is stated in the README.

---

## 5. Owner questions (each has a default; build with the defaults)

1. **Document ownership.**
   - **Default:** replace, delete and reclassify are allowed for the owner (the first uploader) or an admin. Reads stay governed by classification.
   - **Consequence:** a second user uploading identical bytes (the same content-hash `doc_id`) gets 403 `DOCUMENT_OWNER_REQUIRED`.
   - **Alternative:** Phase 1 semantics, where any reader may replace at the same or a higher classification.
2. **Production with memory storage.** **Default:** refuse at startup unless `ALLOW_EPHEMERAL_STORAGE=true`, so that data loss on restart is fail-loud. The alternative is a warning only.
3. **Flags scope.**
   - **Default:** global flags, as in Phase 1, toggled by any token holding `ADMIN_ROLE`.
   - **My recommendation before production:** a separate platform-admin role.
   - Per-tenant flags would add a `tenant_id` column and a policy change.
4. **Who reviews eval candidates.** **Default:** `ADMIN_ROLE` within the reviewer's own tenant, restricted to candidates whose trace classification the reviewer can read. The alternative is a dedicated `REVIEWER_ROLE` setting.
5. **Postgres major version.** **Default:** pg17 (`0.8.7-pg17-trixie`). pg18 images exist; nothing in this design needs them.

---

## 6. Test and verification protocol (for the master)

Run from `/home/_3ntropy/dev/rag-harness-service`. `<runner>` is the exact Phase 1 invocation: `<khimaira-venv-python> -m khimaira.safe_test_runner -- --project-dir . -- tests -q`. Append the marker arguments after `tests -q`. **Never touch `khimaira-postgres` or `mnemosyne-qdrant`; never prune volumes, images or the system.**

```bash
# 0. Read-only preflight
docker --version; docker compose version
docker ps --format '{{.Names}}\t{{.Ports}}'           # khimaira-postgres, mnemosyne-qdrant present; nothing on 55432/58000
ss -ltn '( sport = :55432 or sport = :58000 )'         # must print no listeners
docker compose config --quiet                          # validates docker-compose.yml (name: rag-harness)
docker buildx imagetools inspect pgvector/pgvector:0.8.7-pg17-trixie   # index digest to pin

# 1. Secrets and environment (once)
uv sync
uv run python scripts/make_dev_secrets.py              # secrets/* (kept if present) + .env.test
cp -n compose.env.example compose.env                  # optional for the test profile

# 2. Unit tests, no database involvement
<runner> -m "not postgres"

# 3. Bring up the database only (test profile)
docker compose --profile test up -d --wait db
docker compose ps                                       # db healthy, 127.0.0.1:55432->5432

# 4. Postgres tests (fixtures migrate rag_test and truncate per test, connecting as rag_app)
<runner> -m postgres
<runner>                                                # full suite: both together

# 5. Image and dev stack (after A and K land)
docker compose --profile dev build
docker compose --profile dev up -d                      # db -> migrate (one-shot) -> app
docker compose --profile dev ps -a                      # migrate Exited (0); app (healthy) within ~60 s
curl -fsS 127.0.0.1:58000/api/v1/health; curl -fsS 127.0.0.1:58000/api/v1/ready
TOKEN=$(JWT_SECRET="$(cat secrets/jwt_secret)" uv run python scripts/mint_dev_token.py \
  --tenant tenant-a --user alice --clearance internal --roles admin)
curl -fsS -X PUT 127.0.0.1:58000/api/v1/flags/llm_judge -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' -d '{"enabled": false}'
docker compose --profile dev restart app                # then poll /ready until 200
curl -fsS 127.0.0.1:58000/api/v1/flags -H "Authorization: Bearer $TOKEN"   # llm_judge still false
docker compose exec app id -u                           # 10001
docker compose exec app python -c "import importlib.resources as r; \
  print(sorted(p.name for p in (r.files('rag_harness_service.migrations')/'sql').iterdir())); \
  print(sorted(p.name for p in (r.files('rag_harness_service.harness')/'prompts').iterdir()))"
docker compose run --rm migrate rag-migrate --check     # exit 0: nothing pending
docker image inspect rag-harness-service:dev --format '{{.Config.User}}'  # 10001:10001
docker history --no-trunc rag-harness-service:dev | grep -iE 'password|secret' # only RAG_SECRETS_DIR

# 6. Teardown (this project only)
docker compose --profile dev --profile test down        # keeps the rag-harness-pgdata volume
docker compose --profile dev --profile test down -v     # ALSO deletes rag-harness-pgdata (ours only)
```

**What each step proves:**
- Steps 2 and 4 prove both backends against one contract, RLS enforcement as the app role, the migrations, the checkpointer persisting across restart, and the startup refusals.
- Step 5 proves the image builds, runs as non-root, ships its package data, keeps flags durable across a container restart, and has an explicit, idempotent migration step.
- Without AWS credentials, an ingest in the dev stack fails at the embedding call. That is expected. The failed job **row** persisting across restart is itself a valid durability check.

---

## 7. What I could and could not verify from here

**Could** (documentation or source, inspection-grade):
- every fact and pin in §0
- the runner's environment forwarding and its lack of network isolation (khimaira source, read-only)
- the installed pydantic-settings secrets behavior and the strict-msgpack internals
- the existing call sites and tests that the contract changes touch

**Could not** (a Themis consultant rule blocked every `docker`, `uv` and `curl -o` call, including read-only ones):
- the Docker 29.10.1 and Compose 5.8.1 versions
- the `docker ps` contents
- whether ports 55432 and 58000 are free
- the local uv version
- any runtime behavior

**Unknown until run:**
- whether `docker compose up --wait` treats the one-shot `migrate` as success. The protocol avoids `--wait` for `dev`; fall back to polling `/ready`.
- whether `uv_build` ships `.sql` and `.md` package data in the wheel. Step 5 checks it; if not, set `tool.uv.build-backend` data or include options.
- these points recalled from memory, each pinned by a test above:
  - `make_conninfo` accepting a URI
  - a `field(kw_only=True)` without a default after defaulted fields being legal in a slots dataclass
  - the return type of the pgvector-python loader (ndarray or `Vector`)
  - `CREATE TABLE IF NOT EXISTS` checking schema privilege before existence

Sources: https://github.com/pgvector/pgvector/blob/master/README.md, https://raw.githubusercontent.com/pgvector/pgvector/v0.8.7/vector.control, https://raw.githubusercontent.com/pgvector/pgvector/v0.8.7/src/vector.c, https://hub.docker.com/v2/repositories/pgvector/pgvector/tags?name=pg17, https://pypi.org/pypi/langgraph-checkpoint-postgres/json, https://pypi.org/pypi/langgraph-checkpoint/json, https://pypi.org/pypi/psycopg/json, https://pypi.org/pypi/psycopg-pool/json, https://pypi.org/pypi/pgvector/json, https://pypi.org/pypi/uv/json, https://raw.githubusercontent.com/langchain-ai/langgraph/main/libs/checkpoint-postgres/langgraph/checkpoint/postgres/aio.py, https://raw.githubusercontent.com/langchain-ai/langgraph/main/libs/checkpoint-postgres/langgraph/checkpoint/postgres/base.py, https://raw.githubusercontent.com/langchain-ai/langgraph/main/libs/checkpoint-postgres/langgraph/checkpoint/postgres/_ainternal.py, https://raw.githubusercontent.com/langchain-ai/langgraph/main/libs/checkpoint/langgraph/checkpoint/serde/jsonplus.py, https://docs.langchain.com/oss/python/langgraph/add-memory, https://www.psycopg.org/psycopg3/docs/api/pool.html, https://www.psycopg.org/psycopg3/docs/advanced/prepare.html, https://www.psycopg.org/psycopg3/docs/basic/from_pg2.html, https://www.postgresql.org/docs/17/ddl-rowsecurity.html, https://www.postgresql.org/docs/17/explicit-locking.html, https://docs.docker.com/reference/compose-file/container-spec/, https://docs.docker.com/reference/compose-file/workload-spec/, https://docs.astral.sh/uv/guides/integration/docker/, https://docs.astral.sh/uv/concepts/build-backend/

Local files read: `/home/_3ntropy/dev/rag-harness-service/{README.md,PHASE1.md,BUILD-PLAN.md,pyproject.toml,uv.lock}`, `src/rag_harness_service/**` (as listed at the top), `tests/{fakes.py,conftest.py,api/conftest.py,harness/conftest.py,api/apihelpers.py,data/test_data_repos.py,data/test_data_vector_memory.py,data/test_data_ingestion_service.py,api/test_api_auth.py,api/test_api_ingest.py}`, `.venv/lib/python3.12/site-packages/{langgraph/checkpoint/serde/_msgpack.py,langgraph/checkpoint/serde/jsonplus.py,pydantic_settings/sources/providers/secrets.py}`, and `/home/_3ntropy/dev/khimaira/packages/khimaira/src/khimaira/safe_test_runner.py` (read-only). I edited no project files. My memory notes are in `/home/_3ntropy/dev/rag-harness-service/.claude/agent-memory-local/khimaira-internal-consultant/`.