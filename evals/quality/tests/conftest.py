"""Every test here runs in the local-only environment, under the egress guard.

The environment is applied at import time, before any test module imports deepeval or ragas
(both read settings at import). That holds only because pyproject switches off DeepEval's pytest
plugin (`-p no:deepeval`), which pytest would otherwise import before this file. The guard is
session-wide: a Python-level connection or name lookup to anything but loopback fails the run (see
`egress_guard` for what it does not cover).
"""

import tempfile
from pathlib import Path

import pytest
from rag_quality import local_only
from rag_quality.egress_guard import egress_guard

BUILD_DIR = Path(tempfile.mkdtemp(prefix="rag-quality-build-"))
local_only.apply(BUILD_DIR)


@pytest.fixture(scope="session", autouse=True)
def no_egress():
    with egress_guard() as log:
        yield log
    assert log.denied == [], f"a test tried to reach the network: {log.denied}"
