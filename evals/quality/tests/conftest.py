"""Every test here runs in the local-only environment, under the egress guard.

The environment is applied at import time, before any test module imports deepeval or ragas
(both read settings at import). That holds only because pyproject switches off DeepEval's pytest
plugin (`-p no:deepeval`), which pytest would otherwise import before this file. The guard is
session-wide: a Python-level connection or name lookup to anything but loopback fails the run (see
`egress_guard` for what it does not cover).

The one exception is the Gateway of the real quality gate: when QUALITY_GATEWAY_URL is set, its
host is allowed by THIS guard. A test must not nest a second guard for it, because guards stack and
an inner guard can only narrow what the outer one allows.
"""

import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from rag_quality import local_only
from rag_quality.egress_guard import egress_guard

BUILD_DIR = Path(tempfile.mkdtemp(prefix="rag-quality-build-"))
local_only.apply(BUILD_DIR)


def session_allowed_hosts(environ: Mapping[str, str]) -> list[str]:
    """The judge Gateway's host when the real gate is configured; nothing otherwise."""
    url = environ.get("QUALITY_GATEWAY_URL", "").strip()
    host = urlsplit(url).hostname if url else None
    return [host] if host else []


@pytest.fixture(scope="session", autouse=True)
def no_egress():
    with egress_guard(allowed_hosts=session_allowed_hosts(os.environ)) as log:
        yield log
    assert log.denied == [], f"a test tried to reach the network: {log.denied}"
