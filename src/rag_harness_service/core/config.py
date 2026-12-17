"""Service settings. ENVIRONMENT gates the JWT secret refusal; no credential has a default."""

import os
import re
from collections.abc import Callable, Mapping
from enum import StrEnum
from functools import lru_cache
from typing import TYPE_CHECKING, Annotated, Any, Final
from urllib.parse import parse_qsl, urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

if TYPE_CHECKING:
    from rag_harness_service.gateway.embeddings import EmbeddingSpec


class Environment(StrEnum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"


class StorageBackend(StrEnum):
    MEMORY = "memory"
    POSTGRES = "postgres"


class CheckpointerKind(StrEnum):
    MEMORY = "memory"
    POSTGRES = "postgres"


WEAK_JWT_SECRETS: Final = frozenset(
    {
        "",
        "secret",
        "changeme",
        "change-me",
        "default",
        "dev",
        "development",
        "jwt-secret",
        "password",
        "test",
    }
)
MIN_JWT_SECRET_LENGTH: Final = 32
MAX_EMBEDDING_PREFIX_LENGTH: Final = 512
# Aliases are ASCII names without spaces; `|` is excluded so an embedding identity cannot collide.
ALIAS_PATTERN: Final = re.compile(r"[A-Za-z0-9._:-]+")
# Variables of the deleted provider-direct paths. A non-empty one is a startup error, not a silent
# no-op: a stale `.env` must not look like it still configures the service. AWS_REGION is NOT here:
# it is an ambient variable on many machines and is simply ignored (set it on the Gateway).
_ADR_FIPS: Final = "docs/adr/0003-fips-and-govcloud-not-configured-here.md"
REMOVED_SETTINGS: Final[dict[str, str]] = {
    "gateway_backend": "GATEWAY_BASE_URL and GATEWAY_API_KEY (every model call uses the Gateway)",
    "litellm_base_url": "GATEWAY_BASE_URL",
    "litellm_api_key": "GATEWAY_API_KEY",
    "aws_partition": f"nothing: FIPS and GovCloud are no longer configured here (see {_ADR_FIPS})",
    "bedrock_endpoint_url": f"nothing: Bedrock is reached through the Gateway (see {_ADR_FIPS})",
    "bedrock_use_fips": f"nothing: FIPS is no longer configured here (see {_ADR_FIPS})",
    "model_catalog_path": "the Gateway config (docker/litellm/config.yaml)",
    "model_catalog_overrides": "the Gateway config (docker/litellm/config.yaml)",
    "enable_reducto": "nothing: the Reducto parser stub was deleted",
    "reducto_api_key": "nothing: the Reducto parser stub was deleted",
}


def secrets_dir_from_env() -> str | None:
    """Compose/Docker secrets directory: the image sets RAG_SECRETS_DIR=/run/secrets."""
    return os.environ.get("RAG_SECRETS_DIR") or None


class Settings(BaseSettings):
    # env_ignore_empty: an unedited copy of .env.example (every variable present, empty) must load,
    # with empty values treated as unset. Secrets still refuse to be empty outside development.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        env_ignore_empty=True,
        secrets_dir=secrets_dir_from_env(),
        # A refused configuration must never print the raw input: pydantic would show the head
        # and tail of the settings dict, which holds DATABASE_URL, DATABASE_PASSWORD and
        # JWT_SECRET as plain strings (SecretStr only wraps them after validation).
        hide_input_in_errors=True,
    )

    environment: Environment = Environment.DEVELOPMENT
    log_level: str = "INFO"

    # OpenTelemetry: traces and metrics go over OTLP/HTTP to this collector base URL (the signal
    # paths are appended). Unset: nothing is exported (spans still give each turn a trace id).
    # Configured here, not through OTEL_* variables (see core/telemetry.py for the one exception).
    telemetry_otlp_endpoint: str | None = None
    telemetry_service_name: str = Field(
        default="rag-harness-service", pattern=r"^[A-Za-z0-9._-]{1,64}$"
    )

    # Auth: HS256 for dev; IdentityProvider leaves room for OIDC/JWKS.
    jwt_secret: SecretStr | None = None
    jwt_audience: str | None = None
    jwt_issuer: str | None = None
    jwt_leeway_seconds: int = Field(default=30, ge=0, le=300)
    admin_role: str = "admin"
    # Authorization policy: a built-in name ("builtin:default") or a path to a policy YAML.
    authz_policy: str = "builtin:default"

    # Gateway: the only way this service reaches a model. Both or neither (an unset pair is valid
    # for Settings alone; the real provider refuses to be built without them).
    gateway_base_url: str | None = None  # OpenAI-compatible base, e.g. http://gateway:4000/v1
    gateway_api_key: SecretStr | None = None  # env or secrets file "gateway_api_key"
    chat_alias_fast: str = "fast"
    chat_alias_synthesis: str = "smart"
    embedding_alias: str = "embed"
    eval_judge_alias: str | None = None
    # Extra chat aliases a request may name (comma-separated); the three configured chat roles
    # are always allowed.
    chat_aliases_allowed: Annotated[tuple[str, ...], NoDecode] = ()
    # Embedding spec: all four fields are part of the embedding identity (see gateway/embeddings).
    embedding_dimensions: int | None = Field(default=None, ge=1, le=16000)
    embedding_query_prefix: str = Field(default="", max_length=MAX_EMBEDDING_PREFIX_LENGTH)
    embedding_document_prefix: str = Field(default="", max_length=MAX_EMBEDDING_PREFIX_LENGTH)
    model_timeout_seconds: float = Field(default=60.0, gt=0)
    model_max_attempts: int = Field(default=3, ge=1, le=10)

    # Retrieval and HITL
    retrieval_top_k: int = Field(default=5, ge=1, le=50)
    enable_hitl_low_confidence: bool = True  # deploy-time killswitch; runtime flag ANDs with it
    # Cosine-score threshold. MUST be calibrated per embedding model (and model version):
    # score distributions differ between models, so a value tuned for one is meaningless
    # for another.
    hitl_min_confidence: float = Field(default=0.35, ge=0.0, le=1.0)

    # Retrieval pipeline. Defaults are the measured hybrid setting (dense + BM25, RRF k=10, 200
    # candidates per leg). RETRIEVAL_LEXICAL_ENABLED=false restores dense-only retrieval exactly.
    domain_profile: str = "default"  # built-in profile name, or a path to a profile YAML
    retrieval_lexical_enabled: bool = True
    retrieval_identifier_enabled: bool = False
    retrieval_candidate_k: int = Field(default=200, ge=1, le=1000)  # per leg; max(this, top_k)
    retrieval_rrf_k: int = Field(default=10, ge=1, le=1000)
    retrieval_bm25_k1: float = Field(default=0.9, ge=0.0, le=10.0)  # BEIR/Anserini defaults
    retrieval_bm25_b: float = Field(default=0.4, ge=0.0, le=1.0)
    retrieval_near_duplicate_cosine: float | None = Field(default=None, ge=0.5, le=1.0)
    retrieval_max_chunks_per_doc: int | None = Field(default=None, ge=1, le=50)
    retrieval_mmr_lambda: float | None = Field(default=None, ge=0.0, le=1.0)

    # Compaction
    compaction_trigger_pairs: int = Field(default=8, ge=2)
    compaction_keep_pairs: int = Field(default=4, ge=1)

    # Ingestion
    max_upload_bytes: int = Field(default=20 * 1024 * 1024, gt=0)
    chunk_size: int = Field(default=1000, ge=100)
    chunk_overlap: int = Field(default=150, ge=0)
    embed_batch_size: int = Field(default=32, ge=1, le=256)
    embed_concurrency: int = Field(default=4, ge=1, le=32)

    # Eval
    eval_max_samples: int = Field(default=50, ge=1, le=1000)

    # Circuit breaker
    breaker_failure_threshold: int = Field(default=5, ge=1)
    breaker_reset_seconds: float = Field(default=30.0, gt=0)

    # Persistence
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

    # Ingestion retry: one longer-horizon retry layer at JOB level (a whole _ingest re-run) on top
    # of the short-horizon per-call retry (model_max_attempts). 1 = no retry.
    ingest_retry_max_attempts: int = Field(default=3, ge=1, le=10)
    ingest_retry_base_seconds: float = Field(default=5.0, ge=0, le=600)
    ingest_retry_max_seconds: float = Field(default=60.0, ge=0, le=600)

    # Durable upload recovery: how many times a restarted service may claim a stale job before the
    # sweep fails it, and how many jobs one maintenance pass claims at most.
    ingest_max_recoveries: int = Field(default=2, ge=1, le=10)
    ingest_recovery_batch: int = Field(default=10, ge=1, le=100)

    @field_validator("chat_aliases_allowed", mode="before")
    @classmethod
    def _split_chat_aliases(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.split(",")
        if isinstance(value, list | tuple) and all(isinstance(item, str) for item in value):
            items = tuple(dict.fromkeys(item.strip() for item in value if item.strip()))
            for item in items:
                if not ALIAS_PATTERN.fullmatch(item):
                    raise ValueError(
                        "CHAT_ALIASES_ALLOWED takes comma-separated alias names (letters, digits, "
                        f"and . _ : -), not a JSON list or names with spaces; got {item!r}"
                    )
            return items
        return value  # anything else fails the tuple[str, ...] validation

    @field_validator("embedding_alias")
    @classmethod
    def _embedding_alias_is_a_plain_name(cls, value: str) -> str:
        if not ALIAS_PATTERN.fullmatch(value):
            raise ValueError("EMBEDDING_ALIAS may use only letters, digits, and . _ : -")
        return value

    @field_validator("chat_alias_fast", "chat_alias_synthesis", "eval_judge_alias")
    @classmethod
    def _chat_alias_is_a_plain_name(cls, value: str | None) -> str | None:
        # Aliases travel to the Gateway as the request's `model` value: plain names only.
        if value is not None and not ALIAS_PATTERN.fullmatch(value):
            raise ValueError("chat aliases may use only letters, digits, and . _ : -")
        return value

    @model_validator(mode="before")
    @classmethod
    def _refuse_removed_settings(cls, values: Any) -> Any:
        """A deleted setting must stop startup (S1), wherever it was set: the process environment,
        a .env file or an init argument. Empty values are an unedited .env.example and pass."""
        found: set[str] = set()
        sources = [os.environ.items()]
        if isinstance(values, Mapping):
            sources.append(values.items())
        for items in sources:
            for key, value in items:
                name = str(key).lower()
                if name in REMOVED_SETTINGS and value is not None and value != "":
                    found.add(name)
        if found:
            # Names only: a value (a key, a URL) is never echoed.
            raise ValueError(
                "removed setting(s) present: "
                + "; ".join(f"{n.upper()} -> use {REMOVED_SETTINGS[n]}" for n in sorted(found))
            )
        return values

    @field_validator("gateway_base_url")
    @classmethod
    def _gateway_base_url_is_strict(cls, value: str | None) -> str | None:
        if value is None:
            return None
        from rag_harness_service.gateway.bootstrap import plain_http_host_is_safe

        problem = _gateway_url_problem(value, plain_http_host_is_safe)
        if problem:
            raise ValueError(f"GATEWAY_BASE_URL {problem}")
        return value

    @field_validator("telemetry_otlp_endpoint")
    @classmethod
    def _telemetry_endpoint_is_strict(cls, value: str | None) -> str | None:
        """The same rules as the Gateway URL: http only for loopback or a single-label (Compose
        service) host, no credentials, query or fragment."""
        if value is None:
            return None
        from rag_harness_service.gateway.bootstrap import plain_http_host_is_safe

        problem = _gateway_url_problem(value, plain_http_host_is_safe)
        if problem:
            raise ValueError(f"TELEMETRY_OTLP_ENDPOINT {problem}")
        return value

    @field_validator("gateway_api_key")
    @classmethod
    def _gateway_api_key_is_a_header_value(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:
            return None
        key = value.get_secret_value()
        if not key or not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
            # The key is sent as an HTTP header: CR, LF, control, non-ASCII or whitespace
            # characters are refused here and never echoed.
            raise ValueError(
                "GATEWAY_API_KEY must be non-empty printable ASCII without whitespace or control "
                "characters"
            )
        return value

    @field_validator("embedding_query_prefix", "embedding_document_prefix")
    @classmethod
    def _prefix_has_no_nul(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("embedding prefixes must not contain the NUL character")
        return value

    @property
    def embedding_spec(self) -> "EmbeddingSpec":
        from rag_harness_service.gateway.embeddings import EmbeddingSpec

        return EmbeddingSpec(
            alias=self.embedding_alias,
            dimensions=self.embedding_dimensions,
            query_prefix=self.embedding_query_prefix,
            document_prefix=self.embedding_document_prefix,
        )

    @property
    def allowed_chat_aliases(self) -> frozenset[str]:
        """The aliases a request may select: the configured chat roles plus the extras."""
        roles = (self.chat_alias_fast, self.chat_alias_synthesis, self.eval_judge_alias)
        return frozenset(alias for alias in (*roles, *self.chat_aliases_allowed) if alias)

    @property
    def required_aliases(self) -> Mapping[str, str]:
        """{setting name: alias} for every alias the service will call, for the startup check
        (the name lets the refusal point at the setting to fix)."""
        required: dict[str, str] = {
            "CHAT_ALIAS_FAST": self.chat_alias_fast,
            "CHAT_ALIAS_SYNTHESIS": self.chat_alias_synthesis,
        }
        if self.eval_judge_alias:
            required["EVAL_JUDGE_ALIAS"] = self.eval_judge_alias
        for alias in self.chat_aliases_allowed:
            required[f"CHAT_ALIASES_ALLOWED[{alias}]"] = alias
        required["EMBEDDING_ALIAS"] = self.embedding_alias
        return required

    @model_validator(mode="after")
    def _validate(self) -> "Settings":
        if self.environment is not Environment.DEVELOPMENT:
            secret = self.jwt_secret.get_secret_value() if self.jwt_secret else ""
            if secret.strip().lower() in WEAK_JWT_SECRETS or len(secret) < MIN_JWT_SECRET_LENGTH:
                raise ValueError(
                    "JWT_SECRET must be a non-default secret of at least "
                    f"{MIN_JWT_SECRET_LENGTH} characters outside ENVIRONMENT=development"
                )
        if (self.gateway_base_url is None) != (self.gateway_api_key is None):
            raise ValueError("GATEWAY_BASE_URL and GATEWAY_API_KEY must be set together")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.retrieval_candidate_k < self.retrieval_top_k:
            raise ValueError("RETRIEVAL_CANDIDATE_K must be at least RETRIEVAL_TOP_K")
        if self.compaction_keep_pairs >= self.compaction_trigger_pairs:
            raise ValueError("COMPACTION_KEEP_PAIRS must be smaller than COMPACTION_TRIGGER_PAIRS")
        # The two enums share string values, so compare on .value.
        backends = (self.storage_backend.value, self.checkpointer.value)
        if StorageBackend.POSTGRES.value in backends:
            if not self.database_url:
                raise ValueError("STORAGE_BACKEND/CHECKPOINTER=postgres requires DATABASE_URL")
            parts = urlsplit(self.database_url)
            if parts.scheme not in {"postgresql", "postgres"}:
                raise ValueError("DATABASE_URL must be a postgresql:// URL")
            url_password = bool(parts.password) or _query_carries_password(parts.query)
            if url_password and self.database_password is not None:
                raise ValueError(
                    "set the database password in DATABASE_URL or DATABASE_PASSWORD, not both"
                )
            if url_password and self.environment is not Environment.DEVELOPMENT:
                raise ValueError(
                    "outside development the database password must come from DATABASE_PASSWORD"
                )
        if (
            self.environment is Environment.PRODUCTION
            and not self.allow_ephemeral_storage
            and StorageBackend.MEMORY.value in backends
        ):
            raise ValueError(
                "production refuses in-memory storage (lost on restart); use postgres "
                "or set ALLOW_EPHEMERAL_STORAGE=true"
            )
        if self.db_pool_min_size > self.db_pool_max_size or (
            self.checkpoint_pool_min_size > self.checkpoint_pool_max_size
        ):
            raise ValueError("pool min size must not exceed max size")
        if self.ingest_job_lease_seconds < 3 * self.ingest_heartbeat_seconds:
            raise ValueError(
                "INGEST_JOB_LEASE_SECONDS must be at least 3x INGEST_HEARTBEAT_SECONDS"
            )
        if self.ingest_retry_max_seconds < self.ingest_retry_base_seconds:
            raise ValueError("INGEST_RETRY_MAX_SECONDS must be at least INGEST_RETRY_BASE_SECONDS")
        return self


def _gateway_url_problem(url: str, plain_http_host_is_safe: Callable[[str], bool]) -> str | None:
    """Why `url` is not an acceptable Gateway (or collector) base URL, or None. Never echoes it."""
    if not url.isascii() or not url.isprintable() or any(c.isspace() or c == "\\" for c in url):
        return "must be printable ASCII without spaces, control characters or backslashes"
    try:
        parts = urlsplit(url)
        host = parts.hostname
        port = parts.port  # raises ValueError for a non-numeric or out-of-range port
    except ValueError:
        return "is not a valid URL (check the host and port)"
    if parts.scheme not in {"http", "https"} or not host:
        return "must be an http(s) URL with a host"
    if port == 0:
        return "has an invalid port"
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        return "must not carry credentials (userinfo)"
    if parts.query or parts.fragment or "?" in url or "#" in url:
        return "must not carry a query or a fragment"
    if parts.scheme == "http" and not plain_http_host_is_safe(host):
        return "may use plain http only for a loopback address or a single-label host name"
    return None


def _query_carries_password(query: str) -> bool:
    """libpq URIs also take `?password=x`; its keys are percent-decoded (`?%70assword=x` is the
    same parameter), so compare the DECODED key. A blank value is not a password."""
    return any(
        key.strip().lower() == "password" and value != ""
        for key, value in parse_qsl(query, keep_blank_values=True)
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
