"""rag-migrate [--check]: apply (or verify) the schema as the OWNER role. Prints versions only."""

import argparse
import sys
from collections.abc import Sequence

import psycopg
from pydantic import SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from rag_harness_service.core.config import secrets_dir_from_env
from rag_harness_service.migrations.runner import MigrationError, migrate
from rag_harness_service.repositories.postgres.database import build_conninfo

EXIT_OK = 0
EXIT_PENDING = 1
EXIT_ERROR = 2


class MigrationSettings(BaseSettings):
    """MIGRATION_DATABASE_URL (no password) and the MIGRATION_DATABASE_PASSWORD secret file."""

    model_config = SettingsConfigDict(
        env_prefix="MIGRATION_",
        secrets_dir=secrets_dir_from_env(),
        extra="ignore",
        env_ignore_empty=True,
    )

    database_url: str
    database_password: SecretStr | None = None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag-migrate", description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="change nothing; exit 1 if any migration is pending",
    )
    args = parser.parse_args(argv)
    try:
        settings = MigrationSettings()  # type: ignore[call-arg]  # values come from env/secrets
    except ValidationError as exc:
        fields = ", ".join(str(error["loc"][0]) for error in exc.errors())
        print(f"rag-migrate: invalid configuration: {fields}", file=sys.stderr)
        return EXIT_ERROR
    conninfo = build_conninfo(settings.database_url, settings.database_password)
    try:
        report = migrate(conninfo, dry_run=args.check)
    except MigrationError as exc:
        print(f"rag-migrate: refused: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except psycopg.Error as exc:  # never echo the conninfo: report the error class only
        print(f"rag-migrate: database error: {type(exc).__name__}", file=sys.stderr)
        return EXIT_ERROR
    print(
        f"schema version {report.current_version}; checkpointer version "
        f"{report.checkpointer_version}; applied {list(report.applied)}; "
        f"pending {list(report.pending)}; checkpointer pending {report.checkpointer_pending}"
    )
    if args.check and report.has_pending:
        return EXIT_PENDING
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
