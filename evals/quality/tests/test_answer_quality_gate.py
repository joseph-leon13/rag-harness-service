"""The real answer-quality gate: scores QUALITY_RUN_DIR with the Gateway judge and asserts the
committed thresholds. Skipped unless run with `-m quality` and QUALITY_RUN_DIR set. The judge comes
from QUALITY_GATEWAY_URL, QUALITY_GATEWAY_KEY_FILE and QUALITY_JUDGE_ALIAS.
"""

import os
from pathlib import Path

import pytest
from rag_quality.artifacts import load_run
from rag_quality.gate import check_gate, load_thresholds
from rag_quality.judges import build_judge
from rag_quality.scoring import score_run

pytestmark = pytest.mark.quality


def test_answer_quality_meets_thresholds(request, tmp_path):
    run_dir = os.environ.get("QUALITY_RUN_DIR")
    if "quality" not in (request.config.getoption("-m") or "") or not run_dir:
        pytest.skip("needs -m quality and QUALITY_RUN_DIR")
    url = os.environ["QUALITY_GATEWAY_URL"]
    key = Path(os.environ["QUALITY_GATEWAY_KEY_FILE"]).read_text(encoding="utf-8").strip()
    judge = build_judge(base_url=url, api_key=key, alias=os.environ["QUALITY_JUDGE_ALIAS"])

    # The session guard (conftest) already allows the Gateway named by QUALITY_GATEWAY_URL; a
    # second, nested guard here could only narrow it and would refuse a non-loopback Gateway.
    summary = score_run(load_run(Path(run_dir)), judge, tmp_path / "scores")

    assert check_gate(summary, load_thresholds()) == []
