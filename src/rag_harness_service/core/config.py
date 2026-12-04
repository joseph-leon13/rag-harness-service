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


class Settings(BaseSettings):
    # env_ignore_empty: an unedited copy of .env.example (every variable present, empty) must load,
    # with empty values treated as unset. Secrets still refuse to be empty outside development.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        env_ignore_empty=True,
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
        if self.compaction_keep_pairs >= self.compaction_trigger_pairs:
            raise ValueError("COMPACTION_KEEP_PAIRS must be smaller than COMPACTION_TRIGGER_PAIRS")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
