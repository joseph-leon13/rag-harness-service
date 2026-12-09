"""rag-migrate [--check]: apply (or verify) the schema as the OWNER role. Prints versions only."""

import argparse
import sys
from collections.abc import Sequence

import psycopg
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from rag_harness_service.migrations.connection import migration_conninfo
from rag_harness_service.migrations.runner import migrate
from rag_harness_service.migrations.versioning import MigrationError

EXIT_OK = 0
EXIT_PENDING = 1
EXIT_ERROR = 2


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag-migrate", description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="change nothing; exit 1 if any migration is pending",
    )
    args = parser.parse_args(argv)
    try:
        conninfo = migration_conninfo()
    except ValidationError as exc:
        fields = ", ".join(str(error["loc"][0]) for error in exc.errors())
        print(f"rag-migrate: invalid configuration: {fields}", file=sys.stderr)
        return EXIT_ERROR
    try:
        report = migrate(conninfo, dry_run=args.check)
    except MigrationError as exc:
        print(f"rag-migrate: refused: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except (SQLAlchemyError, psycopg.Error) as exc:
        # never echo the exception text (it can carry the conninfo): report the class only
        cause = getattr(exc, "orig", None) or exc
        print(f"rag-migrate: database error: {type(cause).__name__}", file=sys.stderr)
        return EXIT_ERROR
    except Exception as exc:  # noqa: BLE001 - last resort: an uncaught error must not exit 1
        # Python's traceback exit code (1) would read as "pending" under --check. Class only: the
        # message of an unexpected error can carry anything.
        print(f"rag-migrate: unexpected error: {type(exc).__name__}", file=sys.stderr)
        return EXIT_ERROR
    line = (
        f"schema version {report.current_version}; checkpointer version "
        f"{report.checkpointer_version}; applied {list(report.applied)}; "
        f"pending {list(report.pending)}; checkpointer pending {report.checkpointer_pending}"
    )
    if report.legacy_adopted:
        line += "; adopted a database migrated by the former runner"
    if report.legacy_adoption_pending:
        line += "; would adopt a database migrated by the former runner"
    print(line)
    if args.check and report.has_pending:
        return EXIT_PENDING
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
