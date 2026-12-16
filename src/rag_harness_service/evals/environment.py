"""The eval host: the same model provider and repositories as the service, without FastAPI.

`build_environment` builds `Settings` from an env file (default `.env.eval`, holding the eval
host's own scoped Gateway key), the model provider with the SAME constructor the service uses
(`GatewayModelProvider(settings)`, no second construction path) and the repositories through
`build_repositories`. It never imports `container.py` or anything under `api/`; a subprocess test
pins that.

Guards (a benchmark must not touch real data):
- the Postgres backend refuses any database whose name does not end with `_eval`;
- every tenant id the runner writes is `eval-{dataset}-{index_fp[:12]}-{tenant_key}`.
"""

import hashlib
import json
import platform
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal
from urllib.parse import parse_qsl, urlsplit

from pydantic import ValidationError

from rag_harness_service.core.config import Settings, StorageBackend
from rag_harness_service.core.security.identity import TENANT_ID_RE
from rag_harness_service.evals.datasets.cache import PROJECT_ROOT
from rag_harness_service.evals.datasets.model import DATASET_NAME_RE, TENANT_KEY_RE
from rag_harness_service.evals.runs.storage import redact_endpoint, redact_location
from rag_harness_service.evals.schemas import EnvironmentInfo
from rag_harness_service.gateway.client import GatewayModelProvider
from rag_harness_service.gateway.types import ModelProvider
from rag_harness_service.repositories.factory import Repositories, build_repositories
from rag_harness_service.repositories.postgres.startup import verify_database

Backend = Literal["memory", "postgres"]
DEFAULT_ENV_FILE: Final = ".env.eval"
EVAL_DATABASE_SUFFIX: Final = "_eval"
TENANT_PREFIX: Final = "eval-"
MAX_TENANT_ID_LENGTH: Final = 64
_PROJECT_VERSION_RE: Final = re.compile(r'^version\s*=\s*"([^"]+)"', re.MULTILINE)
_SHA_RE: Final = re.compile(r"^[0-9a-f]{40}$")


class EvalEnvironmentError(ValueError):
    """The eval environment is unusable or unsafe. Messages never carry a credential."""


ALLOWED_URL_PARAMETERS: Final = frozenset({"sslmode", "connect_timeout"})


def database_name(database_url: str | None) -> str:
    """The database a URL names. The guard trusts the path, so any query parameter that could
    name another database (`dbname`, `service`, `host` lists and the like) is refused: only
    `sslmode` and `connect_timeout` may appear."""
    if not database_url:
        raise EvalEnvironmentError("DATABASE_URL is required for the postgres backend")
    try:
        parts = urlsplit(database_url)
        parameters = {key for key, _ in parse_qsl(parts.query, keep_blank_values=True)}
    except ValueError:
        raise EvalEnvironmentError("DATABASE_URL is not a URL") from None
    extra = sorted(parameters - ALLOWED_URL_PARAMETERS)
    if extra:
        raise EvalEnvironmentError(
            f"refusing DATABASE_URL: query parameters {extra} are not allowed "
            f"(only {sorted(ALLOWED_URL_PARAMETERS)}); the database must be named by the path"
        )
    return parts.path.removeprefix("/")


def check_database_guard(settings: Settings) -> None:
    """Refuse a Postgres database that is not an eval database. The memory backend has none."""
    if settings.storage_backend.value != "postgres":
        return
    name = database_name(settings.database_url)
    if not name.endswith(EVAL_DATABASE_SUFFIX):
        raise EvalEnvironmentError(
            f"refusing database {name!r}: an eval run needs a database whose name ends with "
            f"{EVAL_DATABASE_SUFFIX!r}"
        )


def load_settings(env_file: Path | str | None, backend: Backend = "memory") -> Settings:
    """`Settings` from the env file only (plus the process environment, as for the service)."""
    path = Path(env_file) if env_file is not None else Path(DEFAULT_ENV_FILE)
    if not path.is_file():
        raise EvalEnvironmentError(
            f"env file {str(path)!r} not found; create it with GATEWAY_BASE_URL, GATEWAY_API_KEY "
            "and EMBEDDING_ALIAS (see README, Benchmarks)"
        )
    try:
        settings = Settings(_env_file=path, storage_backend=backend)
    except ValidationError as error:
        problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors())
        raise EvalEnvironmentError(f"invalid settings in {path.name}: {problems}") from None
    check_database_guard(settings)
    return settings


def eval_tenant_id(dataset: str, index_fingerprint: str, tenant_key: str) -> str:
    if not DATASET_NAME_RE.fullmatch(dataset) or not TENANT_KEY_RE.fullmatch(tenant_key):
        raise EvalEnvironmentError("the dataset name or tenant key is not valid in a tenant id")
    tenant_id = f"{TENANT_PREFIX}{dataset}-{index_fingerprint[:12]}-{tenant_key}"
    if len(tenant_id) > MAX_TENANT_ID_LENGTH or not TENANT_ID_RE.fullmatch(tenant_id):
        raise EvalEnvironmentError("the eval tenant id is not a valid tenant id")
    return tenant_id


def index_fingerprint(
    *,
    dataset_sha256: str,
    embedding_identity: str,
    served_model_name: str,
    chunk_size: int,
    chunk_overlap: int,
    analyzer_version: str | None = None,
    chunker_version: str | None = None,
) -> str:
    """What the stored index depends on: the data, the vector space, the model that actually
    served it (an alias repointed at another model must not reuse old vectors), the chunking and,
    for a profile-built index, the analyzer and chunker versions (postings written by another
    analyzer are never reused). Both versions are None for the legacy index and then stay out of
    the digest, so a legacy fingerprint is what it always was."""
    payload = {
        "dataset_sha256": dataset_sha256,
        "embedding_identity": embedding_identity,
        "served_model_name": served_model_name,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
    }
    if analyzer_version is not None or chunker_version is not None:
        payload["analyzer_version"] = analyzer_version
        payload["chunker_version"] = chunker_version
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@dataclass(slots=True)
class EvalEnvironment:
    settings: Settings
    models: ModelProvider
    repos: Repositories
    backend: Backend

    async def open(self) -> None:
        """Open the database pool and verify the role and schema (Postgres only)."""
        if self.repos.database is not None:
            await self.repos.database.open()
            await verify_database(self.repos.database)

    async def aclose(self) -> None:
        if self.repos.database is not None:
            await self.repos.database.close()
        await self.models.aclose()


def build_environment(
    env_file: Path | str | None = DEFAULT_ENV_FILE,
    *,
    backend: Backend = "memory",
    settings: Settings | None = None,
    model_provider: ModelProvider | None = None,
) -> EvalEnvironment:
    """`settings` and `model_provider` are test seams: a test injects a fake provider (and
    settings built without a file); nothing else differs from the real path."""
    if settings is None:
        settings = load_settings(env_file, backend)
    else:
        settings = settings.model_copy(update={"storage_backend": StorageBackend(backend)})
        check_database_guard(settings)
    models = model_provider if model_provider is not None else GatewayModelProvider(settings)
    return EvalEnvironment(
        settings=settings, models=models, repos=build_repositories(settings), backend=backend
    )


def _package_version() -> str:
    try:
        match = _PROJECT_VERSION_RE.search((PROJECT_ROOT / "pyproject.toml").read_text("utf-8"))
    except OSError:
        return "unknown"
    return match.group(1) if match else "unknown"


def _git_sha() -> str | None:
    """HEAD's commit from the .git directory (no subprocess); None when it cannot be read."""
    git = PROJECT_ROOT / ".git"
    try:
        head = (git / "HEAD").read_text("utf-8").strip()
        if head.startswith("ref: "):
            head = (git / head.removeprefix("ref: ")).read_text("utf-8").strip()
    except OSError:
        return None
    return head if _SHA_RE.fullmatch(head) else None


def environment_info(settings: Settings, backend: Backend) -> EnvironmentInfo:
    """The credential-free environment block of a manifest."""
    database = (
        redact_location(settings.database_url)
        if backend == "postgres" and settings.database_url
        else None
    )
    endpoint = redact_endpoint(settings.gateway_base_url) if settings.gateway_base_url else None
    return EnvironmentInfo(
        backend=backend,
        package_version=_package_version(),
        git_sha=_git_sha(),
        git_dirty=None,
        python=platform.python_version(),
        platform=platform.system().lower(),
        database=database,
        embedding_endpoint=endpoint,
    )
