"""Service settings. ENVIRONMENT gates the JWT secret refusal; no credential has a default."""

import os
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Final
from urllib.parse import parse_qsl, urlsplit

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
DEFAULT_REGION: Final = {
    AwsPartition.COMMERCIAL: "us-east-1",
    AwsPartition.GOVCLOUD: "us-gov-west-1",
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
    bedrock_endpoint_url: str | None = (
        None  # optional override; otherwise botocore resolves (FIPS in gov)
    )
    bedrock_use_fips: bool | None = None  # None => True iff partition is aws-us-gov
    litellm_base_url: str | None = None
    litellm_api_key: SecretStr | None = None
    model_catalog_path: Path | None = (
        None  # YAML: {aws: {alias: {kind, model_id}}, aws-us-gov: {...}}
    )
    model_catalog_overrides: dict[str, str] = Field(
        default_factory=dict
    )  # JSON env: alias -> model_id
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
    # score distributions differ between models, so a value tuned for one is meaningless
    # for another.
    hitl_min_confidence: float = Field(default=0.35, ge=0.0, le=1.0)

    # Retrieval pipeline (Phase 3). Defaults reproduce the Phase 2 dense-only behavior exactly.
    domain_profile: str = "default"  # built-in profile name, or a path to a profile YAML
    retrieval_lexical_enabled: bool = False
    retrieval_identifier_enabled: bool = False
    retrieval_candidate_k: int = Field(default=50, ge=1, le=1000)  # per leg; max(this, top_k)
    retrieval_rrf_k: int = Field(default=60, ge=1, le=1000)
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
    enable_reducto: bool = False
    reducto_api_key: SecretStr | None = None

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
            if secret.strip().lower() in WEAK_JWT_SECRETS or len(secret) < MIN_JWT_SECRET_LENGTH:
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
        return self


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
