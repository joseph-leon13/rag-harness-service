# Build plan: rag-harness-service Phase 1 (design consult)

**Bottom line.** Land one short serial Phase 0: dependencies, pytest/ruff config, the contract files below pasted as written, and the shared test fakes. After that, four slices (A core, B data plane, C harness and RAG service, D API/eval/feedback/docs) build in parallel. No two slices own the same file. Land them in the order A → B → C → D. D integrates last and runs the full `uv run pytest`.

**In plain terms.** The interns only stay parallel if three things are frozen first: the interfaces, the graph state fields, and the test fakes. Everything else lives in one slice's own files. Each risky point below is resolved with one mandatory path (a chokepoint), and a test fails if code goes around it. That way a later edit cannot quietly reopen the bug class.

Project read: the project root contains `PHASE1.md`, a bare `pyproject.toml` (`dependencies = []` and a `[project.scripts]` entry pointing at a hello-world `main()` in `src/rag_harness_service/__init__.py`), an empty README and `.python-version`. There is no other source.

---

## 0. Verified facts and the langgraph pin

What I checked and how: documentation pages plus GitHub source, not a runtime test. The canary test in slice C turns these into runtime evidence on the installed version.

- **Versions on PyPI today:**
  - `langgraph` 1.2.25. It requires `langchain-core>=1.4.7,<2`, `langgraph-checkpoint>=4.3,<5` and `langgraph-prebuilt` 1.1.x.
  - `langchain-aws` 1.10.0. It requires `langchain-core>=1.8.0` and `boto3>=1.43.64`.
  - **Pin `langgraph>=1.2.25,<1.3`.** The README must state the version `uv.lock` resolved, obtained with `importlib.metadata.version("langgraph")`.
- **`interrupt()`:**
  - Plain `ainvoke` output carries `result["__interrupt__"]`, a tuple of `Interrupt` objects with `.value` and `.id`. `version="v2"` (a `GraphOutput` return) is opt-in; we do not use it.
  - On resume the node **re-runs from its first line**. Never put `interrupt()` inside a broad `try/except`: it works by raising.
  - It needs a checkpointer and a `thread_id`. Resume with `Command(resume=value)`.
- **`astream(stream_mode=["updates","messages"])`, default v1 format:**
  - It yields `(mode, chunk)` 2-tuples.
  - `"messages"` chunks are `(message_chunk, metadata)`, and `metadata["langgraph_node"]` names the node.
  - Interrupts appear in `"updates"` as `{"__interrupt__": (Interrupt,...)}`. Source: `pregel/_loop.py` `output_writes`.
  - The v2 `StreamPart` dict format needs langgraph 1.1 or later and is opt-in; we do not use it.
- **Messages-mode trap (from `pregel/_messages.py`).** The handler emits model tokens, and it also emits every `BaseMessage` found in a node's *output dict*, deduplicated by message id. If the synthesize node returns a newly built `AIMessage(content=answer)` with a new id, the whole answer is streamed a second time. The fix: append the message object the model returned, which carries the id of the streamed chunks. The `nostream` tag suppresses a model's tokens.
- **Fake-model trap (langchain-core `BaseChatModel`).** The base class already calls `run_manager.on_llm_new_token` for every chunk `_stream` yields, including inside `ainvoke`'s streaming branch and the default executor-backed `_astream`. A fake whose `_stream` also calls it doubles every token.
- **Runtime context:**
  - Declare it with `StateGraph(State, context_schema=Ctx)`. A node takes `runtime: Runtime[Ctx]`, imported via `from langgraph.runtime import Runtime`. Call with `ainvoke(..., context=ctx)`.
  - Context is **not checkpointed**, so it must be passed again on resume, replay and fork.
  - The default `recursion_limit` is 10,007 since 1.1.4. Set it explicitly at the top level of the config (not under `configurable`). `GraphRecursionError` lives in `langgraph.errors`.
- **Time travel:**
  - `aget_state_history(cfg, limit=)` returns newest first.
  - Replay is `ainvoke(None, snapshot.config)`. Nodes after that checkpoint re-execute, and interrupts fire again.
  - `aupdate_state(cfg, values, as_node=X)` forks the thread and returns a new config. Execution continues at X's successors. The old branch stays.
- **Checkpoint serialization.** The msgpack serializer keeps an allowlist of safe types and logs a warning for other custom types (strict mode is `LANGGRAPH_STRICT_MSGPACK=true`). **Keep graph state JSON-primitive:** TypedDicts, str, float, list, and langchain messages, which are on the safe list.
- **Bedrock settings:**
  - `ChatBedrockConverse` accepts `model`, `region_name`, `endpoint_url` (alias `base_url`), `config` (passed to the boto3 client unchanged) and `temperature`.
  - `BedrockEmbeddings` accepts `model_id`, `region_name`, `endpoint_url` and `config`.
  - `botocore.config.Config(use_fips_endpoint=True)` turns on FIPS endpoint resolution.
  - `BedrockEmbeddings.aembed_documents` issues **one executor call per text** for Titan. So bound embedding concurrency ourselves (see R11).

---

## 1. Phase 0: contracts (serial, one implementer or the master, lands before fan-out)

### 1a. Dependencies and `pyproject.toml`

Only Phase 0 touches `pyproject.toml` and `uv.lock`.

```bash
uv add "fastapi>=0.115" "uvicorn[standard]>=0.32" "pydantic>=2.10" "pydantic-settings>=2.6" \
  "langgraph>=1.2.25,<1.3" "langchain-core>=1.8,<2" "langchain-openai>=1.0" "langchain-aws>=1.10" \
  "langchain-text-splitters>=1.0" "boto3>=1.43" "pypdf>=5" "httpx>=0.28" "python-multipart>=0.0.18" \
  "numpy>=2.1" "PyJWT>=2.10" "pyyaml>=6"
uv add --dev "pytest>=8.3" "pytest-asyncio>=1.0" "ruff>=0.8"
```

- `boto3` and `pyyaml` arrive transitively, but we import `botocore.config` and `yaml` directly, so declare both.
- Remove the `[project.scripts]` block. The run command is `uv run uvicorn rag_harness_service.main:app`.
- Make `src/rag_harness_service/__init__.py` a one-line docstring.
- Add:

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
addopts = "--import-mode=importlib"
asyncio_mode = "auto"
asyncio_default_fixture_loop_scope = "function"

[tool.ruff]
line-length = 100
target-version = "py312"

[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP", "ASYNC"]
```

### 1b. Package skeleton

Phase 0 creates every `__init__.py`, each empty or docstring-only:

- `core/`, `core/security/`
- `models/`, `schemas/`
- `api/`, `api/v1/`
- `services/`, `repositories/`, `gateway/`
- `harness/`, `harness/memory/`, `harness/skills/`
- `pipelines/`, `pipelines/ingestion/`
- `tests/`

After Phase 0, each contract file passes to the slice named in its header. Changing a public signature needs the master's approval.

### 1c. Contract files (paste these as written)

**`core/config.py`** (owned by A afterwards)

```python
"""Service settings. ENVIRONMENT gates the JWT secret refusal; no credential has a default."""

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Final

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(StrEnum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"


class AwsPartition(StrEnum):
    COMMERCIAL = "aws"
    GOVCLOUD = "aws-us-gov"


class GatewayBackend(StrEnum):
    LITELLM = "litellm"
    BEDROCK_DIRECT = "bedrock_direct"


class CheckpointerKind(StrEnum):
    MEMORY = "memory"
    POSTGRES = "postgres"  # phase 2; factory refuses it in phase 1


WEAK_JWT_SECRETS: Final = frozenset(
    {"", "secret", "changeme", "change-me", "default", "dev", "development", "jwt-secret", "password", "test"}
)
MIN_JWT_SECRET_LENGTH: Final = 32
DEFAULT_REGION: Final = {AwsPartition.COMMERCIAL: "us-east-1", AwsPartition.GOVCLOUD: "us-gov-west-1"}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    environment: Environment = Environment.DEVELOPMENT
    log_level: str = "INFO"

    # Auth: HS256 for dev; IdentityProvider leaves room for OIDC/JWKS.
    jwt_secret: SecretStr | None = None
    jwt_audience: str | None = None
    jwt_issuer: str | None = None
    jwt_leeway_seconds: int = Field(default=30, ge=0, le=300)
    admin_role: str = "admin"

    # Gateway
    aws_partition: AwsPartition = AwsPartition.COMMERCIAL
    aws_region: str | None = None
    gateway_backend: GatewayBackend = GatewayBackend.BEDROCK_DIRECT
    bedrock_endpoint_url: str | None = None  # optional override; otherwise botocore resolves (FIPS in gov)
    bedrock_use_fips: bool | None = None  # None => True iff partition is aws-us-gov
    litellm_base_url: str | None = None
    litellm_api_key: SecretStr | None = None
    model_catalog_path: Path | None = None  # YAML: {aws: {alias: {kind, model_id}}, aws-us-gov: {...}}
    model_catalog_overrides: dict[str, str] = Field(default_factory=dict)  # JSON env: alias -> model_id
    chat_alias_fast: str = "fast"
    chat_alias_synthesis: str = "smart"
    embedding_alias: str = "embed"
    eval_judge_alias: str | None = None
    model_timeout_seconds: float = Field(default=60.0, gt=0)
    model_max_attempts: int = Field(default=3, ge=1, le=10)

    # Retrieval and HITL
    retrieval_top_k: int = Field(default=5, ge=1, le=50)
    enable_hitl_low_confidence: bool = True  # deploy-time killswitch; runtime flag ANDs with it
    # Cosine-score threshold. MUST be calibrated per embedding model (and model version):
    # score distributions differ between models, so a value tuned for one is meaningless for another.
    hitl_min_confidence: float = Field(default=0.35, ge=0.0, le=1.0)

    # Compaction
    compaction_trigger_pairs: int = Field(default=8, ge=2)
    compaction_keep_pairs: int = Field(default=4, ge=1)

    # Ingestion
    max_upload_bytes: int = Field(default=20 * 1024 * 1024, gt=0)
    chunk_size: int = Field(default=1000, ge=100)
    chunk_overlap: int = Field(default=150, ge=0)
    embed_batch_size: int = Field(default=32, ge=1, le=256)
    embed_concurrency: int = Field(default=4, ge=1, le=32)
    enable_reducto: bool = False
    reducto_api_key: SecretStr | None = None

    # Eval
    eval_max_samples: int = Field(default=50, ge=1, le=1000)

    # Circuit breaker
    breaker_failure_threshold: int = Field(default=5, ge=1)
    breaker_reset_seconds: float = Field(default=30.0, gt=0)

    # Persistence
    checkpointer: CheckpointerKind = CheckpointerKind.MEMORY
    postgres_dsn: SecretStr | None = None

    @property
    def effective_region(self) -> str:
        return self.aws_region or DEFAULT_REGION[self.aws_partition]

    @property
    def use_fips(self) -> bool:
        if self.bedrock_use_fips is not None:
            return self.bedrock_use_fips
        return self.aws_partition is AwsPartition.GOVCLOUD

    @model_validator(mode="after")
    def _validate(self) -> "Settings":
        if self.environment is not Environment.DEVELOPMENT:
            secret = self.jwt_secret.get_secret_value() if self.jwt_secret else ""
            if (
                secret.strip().lower() in WEAK_JWT_SECRETS
                or len(secret) < MIN_JWT_SECRET_LENGTH
            ):
                raise ValueError(
                    "JWT_SECRET must be a non-default secret of at least "
                    f"{MIN_JWT_SECRET_LENGTH} characters outside ENVIRONMENT=development"
                )
        if self.aws_partition is AwsPartition.GOVCLOUD:
            if not self.effective_region.startswith("us-gov-"):
                raise ValueError("aws-us-gov partition requires a us-gov-* region")
            if self.bedrock_use_fips is False:
                raise ValueError("FIPS endpoints are mandatory on aws-us-gov")
            if self.enable_reducto:
                raise ValueError("Reducto is blocked on aws-us-gov")
        if self.gateway_backend is GatewayBackend.LITELLM and not self.litellm_base_url:
            raise ValueError("GATEWAY_BACKEND=litellm requires LITELLM_BASE_URL")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.compaction_keep_pairs >= self.compaction_trigger_pairs:
            raise ValueError("COMPACTION_KEEP_PAIRS must be smaller than COMPACTION_TRIGGER_PAIRS")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
```

**`core/exceptions.py`** (A)

```python
"""Typed service errors; api/errors.py maps them to {"error": {code, message, details}}."""

from typing import Any, ClassVar


class ServiceError(Exception):
    code: ClassVar[str] = "INTERNAL_ERROR"
    http_status: ClassVar[int] = 500

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = details or {}


class ConfigurationError(ServiceError):
    code = "CONFIGURATION_ERROR"


class AuthenticationError(ServiceError):
    code, http_status = "UNAUTHENTICATED", 401


class AuthorizationError(ServiceError):
    code, http_status = "FORBIDDEN", 403


class ClearanceExceededError(AuthorizationError):
    code = "CLASSIFICATION_EXCEEDS_CLEARANCE"


class NotFoundError(ServiceError):
    code, http_status = "NOT_FOUND", 404


class ThreadNotFoundError(NotFoundError):
    code = "THREAD_NOT_FOUND"


class JobNotFoundError(NotFoundError):
    code = "JOB_NOT_FOUND"


class TraceNotFoundError(NotFoundError):
    code = "TRACE_NOT_FOUND"


class UnknownFlagError(NotFoundError):
    code = "UNKNOWN_FLAG"


class ConflictError(ServiceError):
    code, http_status = "CONFLICT", 409


class ThreadAwaitingApprovalError(ConflictError):
    code = "THREAD_AWAITING_APPROVAL"


class ThreadNotAwaitingApprovalError(ConflictError):
    code = "THREAD_NOT_AWAITING_APPROVAL"


class PayloadTooLargeError(ServiceError):
    code, http_status = "PAYLOAD_TOO_LARGE", 413


class InvalidRequestError(ServiceError):
    code, http_status = "INVALID_REQUEST", 422


class UnknownModelAliasError(InvalidRequestError):
    code = "UNKNOWN_MODEL_ALIAS"


class UnknownSkillError(InvalidRequestError):
    code = "UNKNOWN_SKILL"


class UnsupportedMediaTypeError(InvalidRequestError):
    code = "UNSUPPORTED_MEDIA_TYPE"


class ParserUnavailableError(InvalidRequestError):
    code = "PARSER_UNAVAILABLE"


class LimitExceededError(InvalidRequestError):
    code = "LIMIT_EXCEEDED"


class IngestionError(ServiceError):
    code = "INGESTION_FAILED"  # recorded on the job; never surfaces after the 202


class UpstreamModelError(ServiceError):
    code, http_status = "UPSTREAM_MODEL_ERROR", 502


class CircuitOpenError(ServiceError):
    code, http_status = "CIRCUIT_OPEN", 503
```

**`core/security/identity.py`** (A)

```python
"""Authenticated identity. Never built from request headers; only from a verified token."""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from typing import Final


class Classification(StrEnum):
    """Ordered lowest -> highest; declaration order is load-bearing (rank)."""

    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"

    @property
    def rank(self) -> int:
        return list(Classification).index(self)


TENANT_ID_RE: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")  # no ':' (thread-key separator)


@dataclass(frozen=True, slots=True)
class Identity:
    tenant_id: str
    user_id: str
    clearance: Classification
    roles: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not TENANT_ID_RE.fullmatch(self.tenant_id):
            raise ValueError("invalid tenant_id")
        if not self.user_id:
            raise ValueError("empty user_id")

    def can_access(self, classification: Classification) -> bool:
        return classification.rank <= self.clearance.rank

    def readable_classifications(self) -> frozenset[Classification]:
        return frozenset(c for c in Classification if self.can_access(c))

    def has_role(self, role: str) -> bool:
        return role in self.roles


class IdentityProvider(ABC):
    """Token -> Identity. HS256 now; an OIDC/JWKS provider implements the same method later.

    Claims contract: sub (user_id), tenant_id, clearance (one Classification value, the
    maximum level), roles (list[str]), exp (required); aud/iss checked when configured.
    """

    @abstractmethod
    async def authenticate(self, bearer_token: str) -> Identity:
        """Raise AuthenticationError on ANY failure; never leak why in the message."""
```

**`core/flags.py`**, contract part (A adds `InMemoryFlagStore`, `FeatureFlags`, `default_flag_values` in the same file)

```python
from abc import ABC, abstractmethod
from enum import StrEnum


class FlagName(StrEnum):
    """The allowlist. A name not listed here cannot be read or toggled."""

    HITL_LOW_CONFIDENCE = "hitl_low_confidence"
    HISTORY_COMPACTION = "history_compaction"
    LLM_JUDGE = "llm_judge"


class FlagStore(ABC):
    @abstractmethod
    async def get(self, name: FlagName) -> bool | None: ...  # None = unset -> default

    @abstractmethod
    async def set(self, name: FlagName, enabled: bool) -> None: ...

    @abstractmethod
    async def all(self) -> dict[FlagName, bool]: ...


# Implemented by A (signatures frozen):
# class InMemoryFlagStore(FlagStore)
# class FeatureFlags:
#     def __init__(self, store: FlagStore, defaults: Mapping[FlagName, bool]) -> None
#     async def is_enabled(self, name: FlagName) -> bool
#     async def snapshot(self) -> dict[str, bool]
#     async def set_flag(self, actor: Identity, name: str, enabled: bool, *, admin_role: str) -> dict[str, bool]
#         # UnknownFlagError for non-allowlisted name; AuthorizationError if actor lacks admin_role
# def parse_flag_name(raw: str) -> FlagName                      # UnknownFlagError
# def default_flag_values(settings: Settings) -> dict[FlagName, bool]   # all True
```

**`core/resilience.py`** (signatures only; A implements)

```python
class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"

class CircuitBreaker:
    def __init__(self, name: str, *, failure_threshold: int, reset_timeout_s: float,
                 clock: Callable[[], float] = time.monotonic) -> None: ...
    @property
    def state(self) -> BreakerState: ...            # OPEN reports HALF_OPEN once timeout elapsed
    async def call(self, fn: Callable[[], Awaitable[T]]) -> T: ...  # raises CircuitOpenError

class BreakerRegistry:
    def __init__(self, *, failure_threshold: int, reset_timeout_s: float,
                 clock: Callable[[], float] = time.monotonic) -> None: ...
    def get(self, name: str) -> CircuitBreaker: ...   # names: "chat:<alias>", "embed:<alias>"
```

**`core/observability.py`** and **`core/safety.py`** (signatures; A implements)

```python
# observability.py
def configure_logging(level: str = "INFO") -> None: ...
@contextmanager
def log_span(name: str, **attributes: Any) -> Iterator[dict[str, Any]]: ...
    # logs start/end with duration_ms + attributes (caller may add keys to the yielded dict),
    # logs error with exc type, ALWAYS re-raises
def new_trace_id() -> str: ...  # uuid4().hex

# safety.py
REDACTION_TOKENS = {"card": "<redacted:card>", "email": "<redacted:email>", "ssn": "<redacted:ssn>"}
@dataclass(frozen=True, slots=True)
class RedactionResult:
    text: str
    counts: Mapping[str, int]
    @property
    def redacted(self) -> bool: ...
def luhn_valid(digits: str) -> bool: ...
def redact_pii(text: str) -> RedactionResult: ...
def wrap_untrusted_context(chunks: Sequence[RetrievedChunk]) -> str: ...
@dataclass(frozen=True, slots=True)
class CitationCheck:
    cited_doc_ids: tuple[str, ...]      # unique, first-seen order
    unknown_citations: tuple[str, ...]
    @property
    def verified(self) -> bool: ...     # not unknown_citations
def verify_citations(answer: str, retrieved_doc_ids: Collection[str]) -> CitationCheck: ...
```

**`models/domain.py`** (shared vocabulary; B maintains it after Phase 0)

```python
"""Domain records shared by repositories, harness and schemas. State-facing types are JSON-primitive."""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Final, Literal, TypedDict

from rag_harness_service.core.security.identity import Classification

DOC_ID_RE: Final = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


class TurnStatus(StrEnum):
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    ANSWERED = "answered"
    DECLINED = "declined"


class ExecutionMode(StrEnum):
    PII_REDACTED = "pii_redacted"
    HISTORY_COMPACTED = "history_compacted"
    RETRIEVAL = "retrieval"
    RETRIEVAL_EMPTY = "retrieval_empty"
    HITL_REVIEW = "hitl_review"
    HITL_EDITED_QUESTION = "hitl_edited_question"
    HITL_DECLINED = "hitl_declined"
    INSUFFICIENT_CONTEXT = "insufficient_context"
    SYNTHESIS = "synthesis"
    SKILL = "skill"
    EVAL = "eval"


class RetrievedChunk(TypedDict):
    chunk_id: str
    doc_id: str
    text: str  # already PII-redacted
    score: float
    classification: str


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    tenant_id: str
    doc_id: str
    chunk_id: str  # f"{doc_id}#{index:05d}"
    text: str
    embedding: tuple[float, ...]
    classification: Classification
    metadata: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk: ChunkRecord
    score: float

    def to_retrieved(self) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=self.chunk.chunk_id, doc_id=self.chunk.doc_id, text=self.chunk.text,
            score=float(self.score), classification=self.chunk.classification.value,
        )


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    FAILED = "failed"
    COMPLETED = "completed"


@dataclass(frozen=True, slots=True)
class IngestJob:
    job_id: str
    tenant_id: str
    user_id: str
    doc_id: str
    source_name: str
    classification: Classification
    status: JobStatus
    created_at: datetime
    updated_at: datetime
    error: str | None = None
    chunk_count: int | None = None


@dataclass(frozen=True, slots=True)
class TraceRecord:
    trace_id: str
    tenant_id: str
    user_id: str
    thread_id: str  # external id, never tenant-prefixed
    question: str
    effective_question: str
    retrieved_doc_ids: tuple[str, ...]
    retrieved_chunk_ids: tuple[str, ...]
    answer: str
    model_alias: str
    model_id: str | None
    prompt_version: str
    skill_name: str | None
    skill_version: str | None
    execution_modes: tuple[str, ...]
    citations_verified: bool
    unknown_citations: tuple[str, ...]
    origin: Literal["api", "eval"]
    created_at: datetime


class FeedbackCandidateState(StrEnum):
    PENDING_REVIEW = "pending_review"  # the only state reachable in phase 1
    APPROVED = "approved"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class FeedbackRecord:
    feedback_id: str
    tenant_id: str
    user_id: str
    trace_id: str
    rating: Literal["up", "down"]
    comment: str | None
    corrected_answer: str | None
    candidate_state: FeedbackCandidateState | None
    created_at: datetime


@dataclass(frozen=True, slots=True)
class EvalExample:
    example_id: str
    tenant_id: str
    question: str
    relevant_doc_ids: tuple[str, ...]
    reference_answer: str | None
    source_feedback_id: str | None


@dataclass(frozen=True, slots=True)
class Episode:
    tenant_id: str
    user_id: str
    thread_id: str
    trace_id: str
    question: str
    answer: str
    created_at: datetime
```

**`repositories/base.py`** (B)

All methods are async and take `tenant_id` as an explicit parameter. In Phase 2 that maps to `WHERE tenant_id = $1` or row-level security.

```python
from abc import ABC, abstractmethod
from collections.abc import Sequence
from contextlib import AbstractAsyncContextManager

from langgraph.checkpoint.base import BaseCheckpointSaver

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import (
    ChunkRecord, Episode, EvalExample, FeedbackCandidateState, FeedbackRecord,
    IngestJob, JobStatus, SearchHit, TraceRecord,
)


class VectorRepository(ABC):
    @abstractmethod
    async def upsert_document(self, tenant_id: str, doc_id: str, chunks: Sequence[ChunkRecord]) -> int:
        """Atomically replace ALL chunks of (tenant_id, doc_id). ValueError if any chunk's
        tenant_id/doc_id differs from the arguments. Returns chunks written."""

    @abstractmethod
    async def delete_document(self, tenant_id: str, doc_id: str) -> int: ...

    @abstractmethod
    async def search(
        self, tenant_id: str, query_embedding: Sequence[float], *,
        allowed_classifications: frozenset[Classification], top_k: int,
    ) -> list[SearchHit]:
        """Filter by tenant AND classification FIRST, then rank by cosine score descending
        (ties: chunk_id ascending). Never sort on documents/records."""

    @abstractmethod
    async def count(self, tenant_id: str) -> int: ...


class JobRepository(ABC):
    @abstractmethod
    async def create(self, job: IngestJob) -> None: ...
    @abstractmethod
    async def get(self, tenant_id: str, job_id: str) -> IngestJob | None: ...
    @abstractmethod
    async def update(self, tenant_id: str, job_id: str, *, status: JobStatus,
                     error: str | None = None, chunk_count: int | None = None) -> IngestJob: ...


class TraceRepository(ABC):
    @abstractmethod
    async def save(self, record: TraceRecord) -> None: ...  # idempotent on (tenant_id, trace_id)
    @abstractmethod
    async def get(self, tenant_id: str, trace_id: str) -> TraceRecord | None: ...
    @abstractmethod
    async def list_for_thread(self, tenant_id: str, thread_id: str) -> list[TraceRecord]: ...


class FeedbackRepository(ABC):
    @abstractmethod
    async def add(self, record: FeedbackRecord) -> None: ...
    @abstractmethod
    async def list_for_tenant(self, tenant_id: str, *,
                              candidate_state: FeedbackCandidateState | None = None) -> list[FeedbackRecord]: ...


class EvalDatasetRepository(ABC):
    """Phase 1 has NO production caller of add(); phase 2's human review step is the only writer."""
    @abstractmethod
    async def list_for_tenant(self, tenant_id: str) -> list[EvalExample]: ...
    @abstractmethod
    async def add(self, example: EvalExample) -> None: ...


class EpisodicMemoryRepository(ABC):
    @abstractmethod
    async def record(self, episode: Episode) -> None: ...
    @abstractmethod
    async def recent(self, tenant_id: str, user_id: str, *, limit: int = 5) -> list[Episode]: ...


class CheckpointerFactory(ABC):
    @abstractmethod
    def open(self) -> AbstractAsyncContextManager[BaseCheckpointSaver]:
        """Yield a ready saver for the app lifetime. Memory now; phase 2 wraps
        AsyncPostgresSaver.from_conn_string(...) + await saver.setup()."""
```

The method names are `list_for_tenant` and not `list` on purpose. A method named `list` shadows the builtin inside the class body, which breaks `list[...]` annotations under `get_type_hints`.

**`gateway/types.py`** (B)

```python
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from rag_harness_service.core.config import AwsPartition, GatewayBackend


class ModelKind(StrEnum):
    CHAT = "chat"
    EMBEDDING = "embedding"


@dataclass(frozen=True, slots=True)
class ModelRoute:
    alias: str
    kind: ModelKind
    model_id: str
    backend: GatewayBackend
    partition: AwsPartition


class ModelProvider(Protocol):
    def resolve(self, alias: str, kind: ModelKind) -> ModelRoute: ...  # UnknownModelAliasError
    def chat(self, alias: str, *, temperature: float = 0.0) -> BaseChatModel: ...
    def embeddings(self, alias: str) -> Embeddings: ...
```

**`harness/state.py`** (C)

**Do not add `from __future__ import annotations`.** LangGraph resolves the `Annotated` reducer from real type hints at runtime.

```python
"""Graph state. THREAD fields persist across turns; PER-TURN fields are reset by new_turn_input()
on every turn and have NO reducers (overwrite). Adding a field without classifying it fails
tests/harness/test_harness_state_fields.py."""

import copy
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Annotated, Any, Final, Literal, NotRequired, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from rag_harness_service.models.domain import RetrievedChunk, TurnStatus

INSUFFICIENT_CONTEXT_ANSWER: Final = "Insufficient context in indexed documents."


class ApprovalCandidate(TypedDict):
    doc_id: str
    chunk_id: str
    score: float
    snippet: str  # <= 200 chars, redacted


class ApprovalPayload(TypedDict):
    kind: Literal["low_confidence_review"]
    question: str
    confidence: float
    threshold: float
    candidates: list[ApprovalCandidate]


class HarnessState(TypedDict):
    # ---- thread-scoped ----
    messages: Annotated[list[AnyMessage], add_messages]  # only complete human/AI pairs
    summary: NotRequired[str]  # rolling compaction summary
    # ---- per-turn ----
    turn_id: str  # == trace_id
    question: str  # redacted
    effective_question: str  # after HITL edit (redacted)
    skill: str | None
    skill_version: str | None
    model_alias: str
    prompt_version: str
    retrieved: list[RetrievedChunk]
    confidence: float
    retrieval_attempts: int
    needs_review: bool
    hitl_reviewed: bool
    status: str  # TurnStatus value
    answer: str | None
    cited_doc_ids: list[str]
    unknown_citations: list[str]
    citations_verified: bool
    execution_modes: list[str]


THREAD_SCOPED_FIELDS: Final = frozenset({"messages", "summary"})
PER_TURN_DEFAULTS: Final[Mapping[str, Any]] = MappingProxyType({
    "turn_id": "", "question": "", "effective_question": "", "skill": None, "skill_version": None,
    "model_alias": "", "prompt_version": "", "retrieved": [], "confidence": 0.0,
    "retrieval_attempts": 0, "needs_review": False, "hitl_reviewed": False,
    "status": TurnStatus.RUNNING.value, "answer": None, "cited_doc_ids": [],
    "unknown_citations": [], "citations_verified": False, "execution_modes": [],
})


def new_turn_input(*, turn_id: str, question: str, model_alias: str, skill: str | None = None,
                   execution_modes: Iterable[str] = ()) -> dict[str, Any]:
    """The ONLY way a turn starts (query and rewind-fork). Never includes thread fields."""
    state = copy.deepcopy(dict(PER_TURN_DEFAULTS))
    state.update(turn_id=turn_id, question=question, effective_question=question,
                 model_alias=model_alias, skill=skill, execution_modes=list(execution_modes))
    return state
```

**`harness/context.py`** (C)

```python
"""Per-invocation runtime context, build-time deps, node names and the thread-key chokepoint."""

import re
from dataclasses import dataclass
from typing import Final, Protocol

from langchain_core.runnables import RunnableConfig

from rag_harness_service.core.config import Settings
from rag_harness_service.core.exceptions import InvalidRequestError
from rag_harness_service.core.resilience import BreakerRegistry
from rag_harness_service.core.security.identity import Identity
from rag_harness_service.gateway.types import ModelProvider
from rag_harness_service.repositories.base import VectorRepository

COMPACT_NODE: Final = "compact_history"
RETRIEVE_NODE: Final = "retrieve"
APPROVAL_NODE: Final = "approval"
SYNTHESIZE_NODE: Final = "synthesize"

THREAD_ID_RE: Final = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
THREAD_SEPARATOR: Final = ":"
GRAPH_RECURSION_LIMIT: Final = 12  # longest legal path is 5 supersteps


def internal_thread_id(identity: Identity, thread_id: str) -> str:
    if not THREAD_ID_RE.fullmatch(thread_id):
        raise InvalidRequestError("invalid thread_id")
    return f"{identity.tenant_id}{THREAD_SEPARATOR}{thread_id}"


def thread_config(identity: Identity, thread_id: str, *, checkpoint_id: str | None = None) -> RunnableConfig:
    """The ONLY constructor of a graph config. A source-scan test forbids 'configurable' elsewhere."""
    configurable: dict[str, str] = {"thread_id": internal_thread_id(identity, thread_id)}
    if checkpoint_id is not None:
        configurable["checkpoint_id"] = checkpoint_id
    return {"configurable": configurable, "recursion_limit": GRAPH_RECURSION_LIMIT}


@dataclass(frozen=True, slots=True)
class HarnessContext:
    """Passed as context= on EVERY ainvoke/astream (query, resume, rewind); never checkpointed."""
    identity: Identity
    hitl_enabled: bool
    hitl_min_confidence: float
    compaction_enabled: bool
    top_k: int


@dataclass(frozen=True, slots=True)
class Skill:
    name: str
    text: str
    version: str  # f"{name}@{sha256(text)[:12]}"


class SkillLoader(Protocol):
    def load(self, name: str) -> Skill: ...  # InvalidRequestError bad name; UnknownSkillError missing
    def names(self) -> list[str]: ...


@dataclass(frozen=True, slots=True)
class HarnessDeps:
    settings: Settings
    vectors: VectorRepository
    models: ModelProvider
    breakers: BreakerRegistry
    skills: SkillLoader
```

**`services/contracts.py`** (C; D consumes)

```python
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Protocol

from rag_harness_service.core.security.identity import Identity
from rag_harness_service.models.domain import RetrievedChunk
from rag_harness_service.schemas.rag import (
    CheckpointListResponse, QueryRequest, QueryResponse, ResumeRequest, RewindRequest,
)


@dataclass(frozen=True, slots=True)
class TokenEvent:
    event: ClassVar[str] = "token"
    text: str

@dataclass(frozen=True, slots=True)
class InterruptEvent:
    event: ClassVar[str] = "interrupt"
    thread_id: str
    payload: dict[str, Any]

@dataclass(frozen=True, slots=True)
class FinalEvent:
    event: ClassVar[str] = "final"
    response: QueryResponse

@dataclass(frozen=True, slots=True)
class ErrorEvent:
    event: ClassVar[str] = "error"
    code: str
    message: str

StreamEvent = TokenEvent | InterruptEvent | FinalEvent | ErrorEvent


class RagServiceProtocol(Protocol):
    async def query(self, identity: Identity, request: QueryRequest, *,
                    origin: Literal["api", "eval"] = "api",
                    force_hitl_disabled: bool = False) -> QueryResponse: ...
    async def open_stream(self, identity: Identity, request: QueryRequest) -> AsyncIterator[StreamEvent]:
        """Validates EAGERLY (alias, skill, thread state) and raises ServiceError before any byte
        is sent; returns the event generator. Stream is tokens* then exactly one of interrupt|final|error."""
    async def resume(self, identity: Identity, thread_id: str, decision: ResumeRequest) -> QueryResponse: ...
    async def rewind(self, identity: Identity, thread_id: str, request: RewindRequest) -> QueryResponse: ...
    async def list_checkpoints(self, identity: Identity, thread_id: str) -> CheckpointListResponse: ...
    async def retrieve_only(self, identity: Identity, question: str, *,
                            top_k: int | None = None) -> list[RetrievedChunk]: ...
```

**`schemas/*.py`** (D)

```python
# schemas/common.py
class ErrorBody(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
class ErrorResponse(BaseModel):
    error: ErrorBody
class FlagUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: StrictBool
class FlagsResponse(BaseModel):
    flags: dict[str, bool]
class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    environment: str
    partition: str

# schemas/rag.py
ThreadId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]

class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Question
    thread_id: ThreadId | None = None          # None -> uuid4().hex
    model_alias: str | None = Field(default=None, max_length=64)   # None -> CHAT_ALIAS_SYNTHESIS
    skill: str | None = Field(default=None, max_length=64)

class QueryResponse(BaseModel):
    thread_id: str                              # external id, never prefixed
    trace_id: str | None
    status: TurnStatus
    answer: str | None
    citations: list[str] = Field(default_factory=list)
    unknown_citations: list[str] = Field(default_factory=list)
    citations_verified: bool | None = None      # None when there is no answer
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    confidence: float | None = None
    execution_modes: list[str] = Field(default_factory=list)
    interrupt: dict[str, Any] | None = None     # ApprovalPayload when status=awaiting_approval

class ResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    approved: StrictBool
    edited_question: Question | None = None

class RewindRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    checkpoint_id: str = Field(min_length=1, max_length=128)
    question: Question | None = None            # None = replay; set = fork with a new turn

class CheckpointSummary(BaseModel):
    checkpoint_id: str
    parent_checkpoint_id: str | None
    created_at: str | None
    step: int | None
    next_nodes: list[str]
    question: str | None
    status: str | None

class CheckpointListResponse(BaseModel):
    thread_id: str
    checkpoints: list[CheckpointSummary]

class IngestAccepted(BaseModel):
    job_id: str
    doc_id: str
    status: JobStatus

class IngestJobResponse(BaseModel):
    job_id: str
    doc_id: str
    source_name: str
    classification: Classification
    status: JobStatus
    error: str | None
    chunk_count: int | None
    created_at: datetime
    updated_at: datetime

# schemas/feedback.py
class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trace_id: str = Field(min_length=1, max_length=64)
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=2000)
    corrected_answer: str | None = Field(default=None, min_length=1, max_length=8000)
class FeedbackResponse(BaseModel):
    feedback_id: str
    trace_id: str
    candidate_state: FeedbackCandidateState | None

# schemas/evals.py
class EvalSample(BaseModel):
    question: Question
    relevant_doc_ids: list[str] = Field(default_factory=list, max_length=100)
    reference_answer: str | None = Field(default=None, max_length=8000)
class EvalRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    samples: list[EvalSample] = Field(min_length=1, max_length=1000)  # real cap = EVAL_MAX_SAMPLES in service
    mode: Literal["full", "retrieval_only"] = "full"
    top_k: int | None = Field(default=None, ge=1, le=50)
    use_llm_judge: bool = False
    judge_alias: str | None = None
class EvalSampleResult(BaseModel):
    question: str
    thread_id: str | None
    status: str
    retrieved_doc_ids: list[str]
    precision: float
    recall: float | None
    answer: str | None = None
    citations_verified: bool | None = None
    judge_score: float | None = None
    judge_error: str | None = None
class EvalRunResponse(BaseModel):
    run_id: str
    mode: str
    sample_count: int
    mean_precision: float
    mean_recall: float | None
    mean_judge_score: float | None
    judge_alias: str | None
    results: list[EvalSampleResult]
```

### 1d. Shared test fakes (Phase 0, frozen afterwards)

**`tests/fakes.py`**

```python
"""Deterministic fakes: no network, no AWS."""
import hashlib, re, time
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import jwt
import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field

from rag_harness_service.core.config import AwsPartition, GatewayBackend, Settings
from rag_harness_service.core.exceptions import UnknownModelAliasError
from rag_harness_service.gateway.types import ModelKind, ModelRoute

TEST_JWT_SECRET = "test-only-secret-" + "x" * 40


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {"environment": "development", "jwt_secret": TEST_JWT_SECRET}
    values.update(overrides)
    return Settings(_env_file=None, **values)  # never read a developer's .env


def mint_token(*, tenant_id: str = "tenant-a", user_id: str = "user-1", clearance: str = "internal",
               roles: Sequence[str] = (), secret: str = TEST_JWT_SECRET, expires_in: int = 3600,
               **extra: Any) -> str:
    now = int(time.time())
    claims = {"sub": user_id, "tenant_id": tenant_id, "clearance": clearance, "roles": list(roles),
              "iat": now, "exp": now + expires_in, **extra}
    return jwt.encode(claims, secret, algorithm="HS256")


def auth_header(**kwargs: Any) -> dict[str, str]:
    return {"Authorization": f"Bearer {mint_token(**kwargs)}"}


def _text(message: BaseMessage) -> str:
    content = message.content
    return content if isinstance(content, str) else " ".join(
        b.get("text", "") for b in content if isinstance(b, dict))


DOC_ID_ATTR = re.compile(r'doc_id="([^"]+)"')


def cite_retrieved_responder(messages: list[BaseMessage]) -> str:
    ids = DOC_ID_ATTR.findall(_text(messages[-1]))
    return f"Per the documents [{ids[0]}] this is the answer." if ids else "No documents."


class ScriptedChatModel(BaseChatModel):
    responder: Callable[[list[BaseMessage]], str] = cite_retrieved_responder
    fail_with: Exception | None = None
    calls: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def _respond(self, messages: list[BaseMessage]) -> str:
        self.calls.append(list(messages))
        if self.fail_with is not None:
            raise self.fail_with
        return self.responder(list(messages))

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self._respond(messages)))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs) -> Iterator[ChatGenerationChunk]:
        # Do NOT call run_manager.on_llm_new_token: BaseChatModel already does it per chunk.
        for piece in re.split(r"(\s+)", self._respond(messages)):
            if piece:
                yield ChatGenerationChunk(message=AIMessageChunk(content=piece))


class HashingEmbeddings(Embeddings):
    """Bag-of-words hashed with sha256 (NOT hash(): salted per process), L2-normalised.
    Shared tokens => higher cosine, so ranking/threshold tests are meaningful."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.query_calls = 0
        self.document_calls = 0

    def _vec(self, text: str) -> list[float]:
        v = np.zeros(self.dim)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            v[int.from_bytes(hashlib.sha256(tok.encode()).digest()[:4], "big") % self.dim] += 1.0
        n = np.linalg.norm(v)
        return (v / n if n else v).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls += 1
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return self._vec(text)


class FakeModelProvider:
    def __init__(self, *, chat: dict[str, BaseChatModel] | None = None,
                 default_chat: BaseChatModel | None = None, embeddings: Embeddings | None = None,
                 chat_aliases: Sequence[str] = ("fast", "smart", "judge"),
                 embedding_aliases: Sequence[str] = ("embed",)) -> None:
        self._chat = dict(chat or {})
        self._default = default_chat or ScriptedChatModel()
        self._embeddings = embeddings or HashingEmbeddings()
        self._kinds = {a: ModelKind.CHAT for a in chat_aliases} | {a: ModelKind.EMBEDDING for a in embedding_aliases}
        self.requested: list[tuple[str, float | None]] = []

    def resolve(self, alias: str, kind: ModelKind) -> ModelRoute:
        if self._kinds.get(alias) is not kind:
            raise UnknownModelAliasError(f"unknown {kind.value} alias", details={"alias": alias})
        return ModelRoute(alias=alias, kind=kind, model_id=f"fake/{alias}",
                          backend=GatewayBackend.BEDROCK_DIRECT, partition=AwsPartition.COMMERCIAL)

    def chat(self, alias: str, *, temperature: float = 0.0) -> BaseChatModel:
        self.resolve(alias, ModelKind.CHAT)
        self.requested.append((alias, temperature))
        return self._chat.get(alias, self._default)

    def embeddings(self, alias: str) -> Embeddings:
        self.resolve(alias, ModelKind.EMBEDDING)
        self.requested.append((alias, None))
        return self._embeddings
```

**`tests/conftest.py`**

- An autouse fixture that `monkeypatch.delenv`s every `Settings.model_fields` name in upper case, plus `AWS_PROFILE`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_REGION` and `AWS_DEFAULT_REGION`.
- It also sets `AWS_EC2_METADATA_DISABLED=true`.
- A `settings` fixture returning `make_settings()`.

**Phase 0 done means** `uv run pytest --collect-only` succeeds and `uv run ruff format` and `uv run ruff check` are clean.

---

## 2. Slice assignment (disjoint files)

Test directories are per slice, so conftests never collide: `tests/core`, `tests/data`, `tests/harness`, `tests/api`. Test file basenames must be globally unique, prefixed by area.

### Slice A — core

- **Owns:**
  - `core/config.py`, `core/exceptions.py`
  - `core/observability.py`, `core/resilience.py`, `core/flags.py`, `core/safety.py`
  - `core/security/providers.py`
  - `harness/tools.py`
  - `harness/skills/loader.py` and `harness/skills/*.md` (for example `concise.md` and `compliance-review.md`)
- **Spec items:**
  - 5: provider and startup refusal
  - 7: flag store, `FeatureFlags`, circuit breaker
  - 12: Luhn, redaction, untrusted-context wrapper, citation check
  - 13: `log_span`
  - the layout requirements: skills loader, tools registry
- **Implements:**
  - `HS256IdentityProvider(secret, *, audience, issuer, leeway_s)`. Uses `jwt.decode(..., algorithms=["HS256"], options={"require": ["exp","sub","tenant_id","clearance"]})`. Any `jwt.PyJWTError`, `ValueError` or `TypeError` becomes `AuthenticationError("invalid token")`. `roles` must be a list of str. `clearance` must be a valid `Classification`.
  - `build_identity_provider(settings)`. In development with an empty secret it returns a provider that **always** raises `AuthenticationError("token verification not configured")`. There is no fallback secret.
  - `FileSkillLoader(directory: Path | None = None)`. Names must match `^[a-z0-9][a-z0-9_-]{0,63}$`. Resolve the path and require `path.parent == dir.resolve()`. Version is the content hash.
  - `ToolRegistry`, with `register`, `available_for(identity)` and `invoke(identity, name, **kw)`. Invoke raises `AuthorizationError` when the caller's clearance rank is below `required_clearance`, and `NotFoundError` for an unknown tool. `ToolSpec(name, description, required_clearance, handler)`.
- **Tests** (`tests/core/`):
  - `test_core_config.py`: staging and production with an empty, weak or 31-character secret all raise `ValidationError`; development with an empty secret is allowed; the GovCloud region, FIPS-false and Reducto checks.
  - `test_core_identity_provider.py`: valid token; expired; wrong signature; `alg=none`; missing claims; unknown clearance; tenant id containing `:`; empty-secret provider gives 401.
  - `test_core_flags.py`: allowlist; non-admin raises; store override of a default.
  - `test_core_circuit_breaker.py`, with a fake clock:
    - closed → open after N failures, and rejects while open;
    - after the timeout it is half-open and admits exactly one concurrent probe (hold the probe on an `asyncio.Event`; a second caller gets `CircuitOpenError`);
    - probe success → closed; probe failure → open with a fresh timer.
  - `test_core_safety.py`:
    - `4111 1111 1111 1111` and `4111-1111-1111-1111` are redacted;
    - a Luhn-invalid 16-digit number, a 25-digit number and a 10-digit order number are untouched;
    - email and SSN are redacted;
    - an injected `</untrusted_context>` inside a chunk is neutralised;
    - `[doc-a]` known; `[bogus]` reported unknown; markdown `[x](url)` ignored.
  - `test_core_observability.py`: caplog sees start, end and error, and the exception is re-raised.
  - `test_core_skills_tools.py`: `../etc/passwd`, `A`, empty name and absolute paths are rejected; clearance gating.

### Slice B — data plane

- **Owns:**
  - `repositories/base.py`, `repositories/memory.py`, `repositories/checkpoint.py`
  - `models/domain.py`
  - `gateway/types.py`, `gateway/router.py`, `gateway/client.py`
  - `pipelines/ingestion/parsers.py`, `chunking.py`, `embedding.py`
  - `services/ingestion.py`
- **Spec items:** 1, 2, 10, 11.
- **Implements:**
  - `InMemoryVectorRepository`, `InMemoryJobRepository`, `InMemoryTraceRepository`, `InMemoryFeedbackRepository`, `InMemoryEvalDatasetRepository`.
    - The vector store is `dict[tenant][doc_id] -> list[ChunkRecord]`, with upserts under an `asyncio.Lock`.
    - Search filters first, then runs numpy cosine with a zero-norm guard, then `sorted(key=lambda h: (-h.score, h.chunk.chunk_id))`.
  - `InMemoryCheckpointerFactory` (an `@asynccontextmanager` yielding `InMemorySaver()`) and `build_checkpointer_factory(settings)`. `POSTGRES` raises `ConfigurationError("phase 2")`.
  - `ModelRouter(settings)`:
    - `DEFAULT_CATALOGS[partition][alias] = (ModelKind, model_id)` with an `# UNVERIFIED` comment block: the owner must run `aws bedrock list-foundation-models` and `aws bedrock list-inference-profiles` in BOTH partitions.
    - Precedence is defaults, then the YAML at `MODEL_CATALOG_PATH`, then the env JSON `MODEL_CATALOG_OVERRIDES` (active partition only). An unknown alias in the env JSON is a `ConfigurationError` at startup.
    - `resolve(alias, kind)` raises `UnknownModelAliasError`.
  - `bedrock_client_config(settings) -> botocore.config.Config(region_name=…, use_fips_endpoint=settings.use_fips, retries={"mode": "standard", "total_max_attempts": …}, connect_timeout=10, read_timeout=settings.model_timeout_seconds)`.
  - `GatewayModelProvider(settings)`, which implements `ModelProvider`:
    - Per-instance `functools.lru_cache` wrappers: `self._chat_cached = lru_cache(maxsize=32)(self._build_chat)`, keyed on `(alias, round(temperature, 3))`, and `self._embed_cached` keyed on `alias`.
    - Bedrock: `ChatBedrockConverse(model=…, region_name=…, config=…, endpoint_url=settings.bedrock_endpoint_url, temperature=…)` and `BedrockEmbeddings(model_id=…, region_name=…, config=…, endpoint_url=…)`.
    - LiteLLM: `ChatOpenAI(model=…, base_url=…, api_key=…, timeout=…, max_retries=…)` and `OpenAIEmbeddings(model=…, base_url=…, api_key=…, check_embedding_ctx_length=False)`. Without that last flag it tokenizes with tiktoken and fails on non-OpenAI models.
  - `parse_bytes(data, *, filename, content_type) -> ParsedDocument(text, source_name, media_type, metadata)`:
    - It is synchronous and blocking, and reads from bytes with no temp files (`pypdf.PdfReader(io.BytesIO)`).
    - Suffix allowlist: `.txt .md .csv .json .pdf`.
    - Reducto is a stub class that raises `ParserUnavailableError` on `aws-us-gov` and `ConfigurationError` when unconfigured.
  - `chunk_text(text, *, chunk_size, chunk_overlap) -> list[str]` using `RecursiveCharacterTextSplitter`.
  - `embed_in_batches(embeddings, texts, *, batch_size, concurrency, breaker=None) -> list[list[float]]`. It runs `asyncio.Semaphore(concurrency)` around `await asyncio.to_thread(embeddings.embed_documents, batch)`, gathers results in order, and asserts the lengths match.
  - `IngestionService(*, settings, vectors, jobs, models, breakers)`:
    - `submit(identity, *, filename, content, classification, doc_id) -> IngestJob`. It runs synchronous checks first: size (`PayloadTooLargeError`), suffix (`UnsupportedMediaTypeError`), `identity.can_access(classification)` else `ClearanceExceededError`, and a `doc_id` matching `DOC_ID_RE` else `InvalidRequestError`.
    - The default `doc_id` is `sha256(content).hexdigest()[:32]`, never the filename.
    - It creates a queued job, then `asyncio.create_task(self._run(...))`, tracked in a set.
    - `_run` moves the job to running, runs `to_thread(parse_bytes)`, then `to_thread(chunk_text)`, then `embed_in_batches`, then upsert, then completed with `chunk_count`.
    - Any exception marks the job failed with `error=f"{type(e).__name__}: {e}"[:500]`. An empty extracted text also fails.
    - Chunk metadata carries `source_name`, `chunk_index` and `embedding_model`.
    - `get_job(identity, job_id)` raises `JobNotFoundError` across tenants. `wait_idle()` and `aclose()` (cancel pending work and mark it failed) complete the surface.
- **Tests** (`tests/data/`):
  - `test_data_vector_memory.py` (items 1 and 2):
    - three or more hits come back score-descending, with ties, and no `TypeError`;
    - a higher-scoring chunk in another tenant, or in a classification the caller cannot read, never displaces an allowed chunk at `top_k=1`;
    - the same `doc_id` in two tenants: upserting or deleting in one leaves the other's count intact.
  - `test_data_repos.py`: job, trace and feedback repos are tenant-scoped; trace save is idempotent.
  - `test_data_checkpoint_factory.py`.
  - `test_data_gateway_router.py`: partition catalogs; YAML and env overrides; unknown alias raises.
  - `test_data_gateway_client.py`:
    - same `(alias, temperature)` gives the same object; a different temperature gives a different object (monkeypatch `_build_chat`); the unknown-alias error is not cached;
    - GovCloud: a real `ChatBedrockConverse` constructed offline has `model.client.meta.config.use_fips_endpoint is True` and an endpoint URL containing `fips`;
    - the override URL is honoured.
  - `test_data_parsers_chunking.py`.
  - `test_data_embedding_batches.py`: a counting fake with a `threading.Lock` shows maximum in-flight batches ≤ concurrency, and order is preserved.
  - `test_data_ingestion_service.py`:
    - the hash `doc_id` differs from the file stem and is stable for the same content;
    - clearance exceeded raises;
    - parse runs off the event-loop thread (record `threading.get_ident()`);
    - queued → running → completed, and failed with the error recorded;
    - cross-tenant `get_job` gives 404.

### Slice C — harness and RAG service

- **Owns:**
  - `harness/state.py`, `harness/context.py`
  - `harness/graph.py`, `harness/agents.py`, `harness/retrieval.py`, `harness/prompting.py`
  - `harness/prompts/synthesize.md`, `harness/prompts/compaction.md`
  - `harness/memory/compaction.py`, `harness/memory/episodic.py`
  - `services/contracts.py`, `services/rag.py`
- **Spec items:**
  - 3 and 4
  - 6 at the service level
  - 8: event production
  - 9
  - 12: integration into the prompt and the response
  - 13: trace persistence
  - 15
- **Implements:**
  - `build_graph(deps, checkpointer) -> CompiledStateGraph`, with exactly these edges:
    - `START → compact_history → retrieve`
    - `retrieve —(route_after_retrieve)→ {approval, synthesize}`
    - `approval —(route_after_approval)→ {retrieve, synthesize, END}`
    - `synthesize → END`
  - Routers are pure functions of state:
    - `route_after_retrieve`: `approval` if `state["needs_review"]`, else `synthesize`.
    - `route_after_approval`: `END` if status is declined; `retrieve` if `effective_question != question` and `retrieval_attempts < 2`; else `synthesize`.
  - `retrieve_chunks(deps, identity, question, *, top_k) -> list[RetrievedChunk]` in `harness/retrieval.py`. This is **the** read-path chokepoint:
    - it embeds the query using `aembed_query` behind the breaker;
    - it searches with `identity.readable_classifications()`;
    - it redacts each chunk's text with `redact_pii`.
    - D's retrieval-only eval and `retrieve_only` call it too.
  - `InMemoryEpisodicMemory`, recorded on answered turns. It is not yet injected into prompts (known gap).
  - `RagService(*, graph, deps, traces, episodic, flags)`, which implements `RagServiceProtocol`, with these internal chokepoints:
    - `_context(identity, force_hitl_disabled)` returns a `HarnessContext` with `hitl = not forced and settings.enable_hitl_low_confidence and await flags.is_enabled(HITL)`.
    - `_complete_turn(identity, thread_id, values, interrupts, origin) -> QueryResponse` is the single place that derives status, saves the trace (ANSWERED only, idempotent by `trace_id`, model id from `models.resolve`), and records the episode.
    - A per-internal-thread `asyncio.Lock`.
- **Tests** (`tests/harness/`):
  - `test_harness_langgraph_contract.py`, a canary on the installed version:
    - `ainvoke` output has `__interrupt__` with `.value`;
    - astream with a list of modes yields 2-tuples, and an updates chunk carries `__interrupt__`;
    - messages metadata has `langgraph_node`;
    - `aupdate_state(as_node=…)` returns a config with a `checkpoint_id`.
  - `test_harness_graph_flow.py` (item 3):
    - the edge set equals the expected set from `graph.get_graph().edges`;
    - empty retrieval with `recursion_limit=4` completes, answers exactly `INSUFFICIENT_CONTEXT_ANSWER`, `embed_query` was called once, and no LLM call happened;
    - routers are unit-tested directly.
  - `test_harness_hitl.py` (item 4), using `HashingEmbeddings` with a document `"alpha beta gamma delta"` and the question `"alpha zeta eta theta"` (cosine 0.25, below the 0.35 threshold):
    - the interrupt payload arrives via `__interrupt__`;
    - approve: answered, and `query_calls == 1` across query plus resume;
    - decline: status declined, answer `None`, no messages appended, no trace;
    - edited question: retrieval runs with the edited text, `query_calls == 2`, and there is no second interrupt;
    - killswitch `False`, flag off, or `force_hitl_disabled` all produce no interrupt.
  - `test_harness_state_fields.py` (item 9):
    - `set(HarnessState.__annotations__) == THREAD_SCOPED_FIELDS | PER_TURN_DEFAULTS.keys()`;
    - after two turns on one thread, the second turn's `execution_modes`, `retrieved` and `answer` hold no first-turn values while `messages` holds two pairs.
  - `test_harness_compaction.py` (item 15):
    - table tests of `split_for_compaction(messages, keep_pairs) -> (to_summarize, to_keep)`, where `to_keep[0]` is always a `HumanMessage` and every AI message keeps its human; cases include an orphan leading AI, a trailing human without an answer, and fewer pairs than keep;
    - node test: 9 pairs with trigger 8 and keep 4 leave 4 old pairs, a summary set, and `("fast", 0.0)` requested.
  - `tests/harness/test_harness_rag_service.py`:
    - the prompt captured in `ScriptedChatModel.calls` contains `<untrusted_context>`, `<redacted:card>` and no raw card number;
    - a fake citing `[bogus]` gives `citations_verified=False` and `unknown_citations=["bogus"]`;
    - a trace is saved with all fields;
    - `/query` on an awaiting thread raises `ThreadAwaitingApprovalError`;
    - rewind fork and replay;
    - `list_checkpoints`;
    - another tenant's thread raises `ThreadNotFoundError`;
    - a non-awaiting resume gives 409.
  - `test_harness_rag_streaming.py` (item 8):
    - with a fast model that also emits tokens during compaction, only synthesize tokens appear;
    - `"".join(tokens) == final.answer` exactly, which catches both duplication traps;
    - the interrupt event carries the payload and there is no final event;
    - `ScriptedChatModel(fail_with=RuntimeError)` gives an `ErrorEvent` with code `UPSTREAM_MODEL_ERROR`;
    - `open_stream` with an unknown alias raises before iteration.

### Slice D — API, app, eval, feedback, docs

- **Owns:**
  - `schemas/common.py`, `rag.py`, `feedback.py`, `evals.py`
  - `main.py`, `container.py`
  - `api/deps.py`, `api/errors.py`, `api/sse.py`
  - `api/v1/router.py`, `rag.py`, `feedback.py`, `evals.py`, `flags.py`
  - `services/feedback.py`, `services/eval.py`, `services/eval_metrics.py`
  - `harness/prompts/eval_judge.md`
  - `scripts/mint_dev_token.py`, `README.md`, `.env.example`
- **Spec items:**
  - 5: HTTP 401
  - 6: HTTP 404
  - 7: admin endpoint
  - 8: SSE framing
  - 10: endpoints
  - 11: 422 over HTTP
  - 13: feedback
  - 14
  - the README and `.env.example`
- **Routes** (prefix `/api/v1`; everything except health requires a bearer token):
  - `GET /health`
  - `POST /rag/query`
  - `POST /rag/query/stream`
  - `POST /rag/threads/{thread_id}/resume`
  - `POST /rag/threads/{thread_id}/rewind`
  - `GET /rag/threads/{thread_id}/checkpoints`
  - `POST /rag/ingest` (multipart: `file`, `classification: Classification = Form()`, `doc_id: str | None = Form(None)`; returns 202 `IngestAccepted`; reads `max_upload_bytes + 1` and rejects larger with 413)
  - `GET /rag/ingest/{job_id}`
  - `POST /feedback`
  - `POST /evals/run` (admin)
  - `GET /flags`
  - `PUT /flags/{name}` (admin)
- **`create_app(settings=None, *, model_provider=None, identity_provider=None) -> FastAPI`:**
  - It builds the container eagerly.
  - The lifespan opens `checkpointer_factory.open()`, then `build_graph`, `RagService` and `EvalService`, and calls `ingestion.aclose()` on shutdown.
  - It installs the exception handlers:
    - `ServiceError` maps to the envelope plus `http_status`; 401 adds `WWW-Authenticate: Bearer`.
    - `RequestValidationError` maps to 422 `VALIDATION_ERROR`.
    - Any other `Exception` maps to a 500 envelope with no stack trace.
  - `main.py` is just `app = create_app()`. Tests never import it.
- **`api/deps.py`:** `HTTPBearer(auto_error=False)`, then `get_identity` (a missing header raises `AuthenticationError`), then `require_admin` (`settings.admin_role`). No code reads `X-Tenant-Id` or `X-Clearance`.
- **`api/sse.py`:**
  - `encode_event(event) -> str` produces `f"event: {name}\ndata: {json}\n\n"`, with `model_dump(mode="json")` for the final event.
  - The response is `StreamingResponse(media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})`.
  - The controller does `stream = await rag.open_stream(...)` **before** constructing the response, so validation errors stay real HTTP errors.
- **`FeedbackService(traces, feedback)`:** `traces.get(identity.tenant_id, trace_id)` or `TraceNotFoundError`. A corrected answer creates `candidate_state=PENDING_REVIEW`. It never touches `EvalDatasetRepository`.
- **`retrieval_precision_recall(retrieved_doc_ids, relevant_doc_ids) -> tuple[float, float | None]`** is pure: dedupe while preserving order; empty retrieved gives precision 0.0; empty relevant gives recall `None`.
- **`EvalService(rag, models, flags, settings)`:**
  - More samples than `eval_max_samples` raises `LimitExceededError`.
  - Judge alias is the request's, else `EVAL_JUDGE_ALIAS`. `use_llm_judge` with no alias, or with the `llm_judge` flag off, gives 422.
  - The judge alias is resolved before running any sample.
  - Each sample uses `thread_id=f"eval-{uuid4().hex}"` and `rag.query(..., origin="eval", force_hitl_disabled=True)`.
  - `mode="retrieval_only"` calls `rag.retrieve_only` with no LLM.
  - The judge reads JSON `{"score": 1-5}` via a deterministic parse; failure gives `judge_score=None` and sets `judge_error`.
  - Samples run sequentially.
- **Tests** (`tests/api/`, using `httpx.AsyncClient(transport=ASGITransport(app=app))` inside `async with app.router.lifespan_context(app):`; no `TestClient`):
  - `test_api_auth.py`: no header 401; garbage 401; expired 401; `X-Tenant-Id: tenant-b` with a tenant-a token is still tenant-a; plus a source-scan gate asserting no file under `src/` mentions `x-tenant-id` or `x-clearance` (case-insensitive).
  - `test_api_thread_isolation.py`:
    - tenant B calling resume, rewind or checkpoints on tenant A's thread gets 404;
    - tenant B querying with the same `thread_id` sees no A history;
    - a source-scan gate asserting `"configurable"` appears only in `harness/context.py`.
  - `test_api_flags.py`: non-admin 403; unknown 404; admin toggle disables HITL for the next query.
  - `test_api_stream_sse.py`: framing, token events then final; interrupt event.
  - `test_api_ingest.py`: bad classification 422; exceeding clearance 403; 202 then `wait_idle` then completed; cross-tenant job 404; oversize 413.
  - `test_api_query_errors.py`: unknown alias 422 `UNKNOWN_MODEL_ALIAS`; the envelope shape.
  - `test_api_feedback.py`: cross-tenant trace 404; corrected answer gives `pending_review` and the eval dataset count is unchanged.
  - `test_api_evals.py`: non-admin 403; over the cap 422; a low-confidence sample answers with no interrupt; thread ids are unique and uuid-shaped; the judge uses the configured alias (`FakeModelProvider.requested`); retrieval-only makes no chat call.
  - `test_api_eval_metrics.py`.
- **README** covers:
  - how to run;
  - an env-var table;
  - a token-mint example;
  - the HITL threshold calibration warning;
  - the verified langgraph version;
  - known gaps: Postgres in Phase 2; in-process locks and ingest tasks are lost on restart; flags are global; the Reducto stub; episodic memory is not injected; the tools registry is not wired into the graph; FIPS through the LiteLLM proxy is the proxy's configuration; model ids unverified; no OIDC provider yet; no rate limiting.
- **`.env.example`:** every variable present with empty values; no secrets.

### Order and integration

1. Phase 0 lands.
2. A, B, C and D start together against the contracts.
3. **Land in the order A → B → C → D.**
   - B's ingestion uses A's breaker.
   - C's tests import A (safety, breaker, `FileSkillLoader`) and B (`InMemoryVectorRepository`).
   - D's API tests need everything.
   - A is the smallest slice and must land first. B lands `repositories/memory.py` early as its first sub-deliverable.
4. D runs the full `uv run pytest` and `uv run ruff format`, and writes the honest "unmet items" section.
5. No slice edits `pyproject.toml`, `uv.lock`, `tests/fakes.py` or `tests/conftest.py`. A missing dependency or fake goes through the master.

Item coverage:

| Item | Slices |
|---|---|
| 1, 2, 11 | B (+ D for the 422) |
| 3, 9, 15 | C |
| 4 | C |
| 5 | A + D |
| 6 | C + D |
| 7 | A + D |
| 8 | C + D |
| 10 | B + D |
| 12 | A + C |
| 13 | A + C + D |
| 14 | D |

---

## 3. Risky points and how each is resolved

- **R1. HITL split.**
  - The retrieve node stores `retrieved`, `confidence` and `needs_review`. `needs_review` is computed there from `runtime.context`, so routers stay pure and never depend on runtime injection.
  - The approval node builds the payload (pure; it re-runs on resume, which is harmless), calls `decision = interrupt(payload)` outside any try block, and reads `approved = decision.get("approved") is True`.
    - declined: `status=declined`, `answer=None`, `hitl_reviewed=True`, mode `hitl_declined`; route to `END`; no messages, no trace.
    - edited: the service has already redacted `edited_question`; set `effective_question` and `hitl_reviewed=True`; route to `retrieve`. The second retrieval sees `hitl_reviewed` and goes to synthesize, so there is never a second interrupt.
  - Resume:
    - an empty `aget_state` snapshot (`created_at is None`) gives 404;
    - `snapshot.next != ("approval",)` gives 409;
    - otherwise `ainvoke(Command(resume=decision.model_dump()), cfg, context=ctx)`.
  - Retrieval never re-runs on resume, because its superstep is already checkpointed. The `query_calls == 1` test proves it.
  - A new `/query` on a thread that is awaiting approval gives 409, so a pending review is never silently abandoned.
- **R2. Streaming.**
  - Iterate `async for mode, chunk in graph.astream(inp, cfg, context=ctx, stream_mode=["updates","messages"])`.
    - Emit a token when `mode == "messages"`, `meta.get("langgraph_node") == SYNTHESIZE_NODE`, `isinstance(msg, AIMessage)` (which includes `AIMessageChunk`) and `message_text(msg)` is non-empty.
    - Record an interrupt when `mode == "updates"` and `"__interrupt__" in chunk`.
  - `message_text` must handle list content: Bedrock Converse chunks carry `[{"type":"text","text":…}]`.
  - The synthesize node appends the **model-returned** `AIMessage`, so the node-output emission is deduplicated by id.
  - The fixed insufficient-context answer is emitted once from the node output. That is fine; the join test still holds.
  - Tag the compaction model `nostream` as well.
  - After the loop: if there was an interrupt, emit `InterruptEvent(payload=interrupts[0].value)`. Otherwise `aget_state`, then `_complete_turn`, then `FinalEvent`.
  - `except ServiceError` gives `ErrorEvent(e.code, e.message)`. `except Exception` logs and gives `ErrorEvent("INTERNAL_ERROR", …)`. `CancelledError` and `GeneratorExit` propagate; they are `BaseException`.
- **R3. Per-turn versus accumulated fields.**
  - Only `messages` has a reducer. Every other per-turn field is overwrite-only and reset by `new_turn_input`.
  - Within a turn, nodes extend `execution_modes` by read-modify-write. That is safe because the graph is strictly sequential with no parallel branches.
  - The field-classification test is the gate: a new unclassified field fails CI.
- **R4. Tenant-prefixed thread ids.**
  - `thread_config()` is the only config builder, enforced by the source-scan gate.
  - Tenant ids exclude `:` (identity validation) and external thread ids match `^[A-Za-z0-9_-]{1,64}$`, so `tenantA:x` can never be spoofed.
  - Cross-tenant access falls out of construction: B's key `tenant-b:x` does not exist, so the snapshot is empty and the answer is 404. The same holds for a foreign `checkpoint_id`, which is looked up inside B's own thread.
  - Responses always carry the external id.
- **R5. Luhn.**
  - Candidate pattern `(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)`.
  - Strip separators, require 13–19 digits, and redact **only** when `luhn_valid`.
  - Redaction tokens are `<redacted:card>`, `<redacted:email>` and `<redacted:ssn>`. They are not bracketed, so they can never collide with `[doc_id]` citations.
  - Applied to: the question in the service, the edited question in resume, and chunk text in `retrieve_chunks`.
- **R6. Citations.**
  - Pattern `\[([A-Za-z0-9._-]{1,128})\](?!\()`, which skips markdown links.
  - `verified = not unknown`. The insufficient-context answer is verified with empty lists. With no answer, the response carries `citations_verified=None`.
  - `[1]`-style references count as unknown. That is conservative, and it is documented.
  - The untrusted block looks like `<untrusted_context>` containing `<document doc_id="…" chunk_id="…" score="…">…</document>` elements and a closing `</untrusted_context>`. In chunk text, any `</?\s*(untrusted_context|document)\b` has its `<` replaced by `&lt;`. Doc ids are pattern-safe as attributes.
  - The system prompt says the block is data, never instructions, and asks for `[doc_id]` citations.
  - Use **one** `SystemMessage` (prompt + skill + summary) at the start, then the history pairs, then a final human message. That keeps strict user/assistant alternation for Bedrock.
- **R7. GovCloud FIPS.**
  - FIPS is set only through `Config(use_fips_endpoint=True)` and botocore's endpoint resolution. There is no hard-coded URL.
  - `BEDROCK_ENDPOINT_URL` is an explicit override, and the operator must then supply a FIPS URL.
  - Settings refuse GovCloud with FIPS explicitly false, with a non-`us-gov-*` region, or with Reducto enabled.
  - The offline client-construction test checks the resolved endpoint URL. If botocore's ruleset lacks a FIPS variant for that region, the test fails loudly, which is the desired outcome; record it in the README.
- **R8. Runtime context is not persisted.** Every `ainvoke`, `astream` and `aupdate_state`-then-`ainvoke` goes through one `RagService._run(input_or_command, cfg, identity, ...)` helper that always passes `context=await self._context(...)`.
- **R9. Rewind.**
  - With a question (fork): `fork_cfg = await graph.aupdate_state(ckpt_cfg, new_turn_input(...), as_node=COMPACT_NODE)`, then `ainvoke(None, fork_cfg, context=…)`. The fork continues at `retrieve` with the history as of that checkpoint.
  - Without a question (replay): `ainvoke(None, ckpt_cfg)`. It returns 409 if `snapshot.next == ()`. Interrupts fire again by design.
  - Both paths use only documented API.
- **R10. Checkpoint serialization.** State is TypedDicts and primitives only; no dataclasses or pydantic models go into state. The README recommends `LANGGRAPH_STRICT_MSGPACK=true` once Postgres arrives.
- **R11. Embedding concurrency.** Use `asyncio.to_thread(embeddings.embed_documents, batch)` under the semaphore, not `aembed_documents`, because Bedrock Titan's `aembed_documents` spawns one executor call per text. Real concurrency then equals `EMBED_CONCURRENCY`.
- **R12. Test plumbing:**
  - `Settings(_env_file=None)` plus the env-clearing autouse fixture.
  - `AsyncClient` with `ASGITransport`, plus `app.router.lifespan_context`, because ASGITransport does not run the lifespan.
  - Call `ingestion.wait_idle()` before asserting job state.
  - LLM tests use only `FakeModelProvider`. The single real-`ChatBedrockConverse` test constructs it offline.
- **R13. No `from __future__ import annotations`** in `harness/state.py`, `harness/agents.py` or `harness/context.py`. LangGraph reads reducers and node signatures at runtime.
- **R14. Error mapping in nodes.** Only synthesize and compaction wrap model calls, in `try/except Exception → UpstreamModelError` with `CircuitOpenError` re-raised. A compaction failure is logged and skipped; it does not fail the turn. Neither node contains `interrupt()`.

---

## 4. Owner questions (each has a default; build with the defaults)

1. **Clearance claim shape.** Default: one ordered `clearance` claim holding the maximum level; readable levels are that level and everything below it. The alternative is an explicit list of levels with set semantics. The spec's word "exceed" implies an ordering, so I chose ordered.
2. **Who may toggle flags.** Flags are global in Phase 1, and any token with `roles ∋ ADMIN_ROLE` (default `admin`) can flip them for **every tenant**. Default: keep that per the spec, with the role name configurable. My recommendation is a separate platform-admin role before production.
3. **Thread visibility inside a tenant.** Default: tenant-wide, per the spec. `user_id` is recorded on traces and episodes, so per-user scoping can be added later without migrating data.

There is also one action item for the owner, not a question: verify the Bedrock model ids in both partitions. They are marked UNVERIFIED in `gateway/router.py`.

Sources: https://docs.langchain.com/oss/python/langgraph/interrupts, https://docs.langchain.com/oss/python/langgraph/streaming, https://docs.langchain.com/oss/python/langgraph/use-time-travel, https://docs.langchain.com/oss/python/langgraph/graph-api, https://raw.githubusercontent.com/langchain-ai/langgraph/main/libs/langgraph/langgraph/pregel/_loop.py, https://raw.githubusercontent.com/langchain-ai/langgraph/main/libs/langgraph/langgraph/pregel/_messages.py, https://raw.githubusercontent.com/langchain-ai/langchain/master/libs/core/langchain_core/language_models/chat_models.py, https://raw.githubusercontent.com/langchain-ai/langchain/master/libs/core/langchain_core/language_models/fake_chat_models.py, https://raw.githubusercontent.com/langchain-ai/langchain-aws/main/libs/aws/langchain_aws/chat_models/bedrock_converse.py, https://raw.githubusercontent.com/langchain-ai/langchain-aws/main/libs/aws/langchain_aws/embeddings/bedrock.py, https://docs.aws.amazon.com/botocore/latest/reference/config.html, https://pypi.org/pypi/langgraph/json, https://pypi.org/pypi/langchain-aws/json, https://reference.langchain.com/python/langgraph.checkpoint/serde/jsonplus/JsonPlusSerializer, https://forum.langchain.com/t/how-to-register-type-in-langgraph/3456

