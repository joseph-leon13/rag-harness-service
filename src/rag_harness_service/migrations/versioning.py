"""The schema version this build expects, read from the revision files (no third-party imports).

The app process imports only this module from the migration package (never SQLAlchemy or
Alembic): `startup.verify_database` compares the version recorded in `rag.alembic_version` with
`latest_version()`. Revisions are named `versions/NNNN_slug.py` with ids exactly 0001..N, so the
count of files IS the head version.
"""

import re
from collections.abc import Iterable
from importlib import resources
from typing import Final

REVISION_FILE: Final = re.compile(r"^(\d{4})_([a-z0-9_]+)\.py$")


class MigrationError(Exception):
    """A migration refused to run: drift, unknown revision, or a malformed revision set."""


def parse_revision_files(names: Iterable[str]) -> list[tuple[int, str]]:
    """Validate revision file names: well-formed, no duplicate id, ids exactly 1..N."""
    found: dict[int, str] = {}
    for file_name in names:
        match = REVISION_FILE.fullmatch(file_name)
        if match is None:
            raise MigrationError(f"bad revision file name: {file_name!r}")
        version = int(match.group(1))
        if version in found:
            raise MigrationError(f"duplicate revision {version:04d}")
        found[version] = match.group(2)
    expected = list(range(1, len(found) + 1))
    if sorted(found) != expected:
        raise MigrationError(f"revisions must be exactly 1..{len(found)}: {sorted(found)}")
    return [(version, found[version]) for version in expected]


def latest_version() -> int:
    versions = resources.files("rag_harness_service.migrations") / "versions"
    names = [
        entry.name
        for entry in versions.iterdir()
        if entry.is_file() and entry.name.endswith(".py") and entry.name != "__init__.py"
    ]
    return len(parse_revision_files(names))
