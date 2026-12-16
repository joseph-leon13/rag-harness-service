"""Run one DeepEval metric and one RAGAS metric under the egress guard; print what was refused.

Usage: python egress_probe.py MODE BASE_URL BUILD_DIR
  MODE local:   the local-only environment (the normal setting)
  MODE control: telemetry switches left ON (positive control: the guard must refuse something)
Runs in its own interpreter so each library's import-time and cached settings start fresh.
Prints one JSON line: {"denied": [...], "deepeval": score, "ragas": score}.
"""

import asyncio
import json
import os
import sys
import time
from pathlib import Path

mode, base_url, build_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_quality import local_only  # noqa: E402
from rag_quality.egress_guard import egress_guard  # noqa: E402

if mode == "local":
    local_only.apply(build_dir)
else:
    environment = local_only.local_only_environment(build_dir)
    for switch in ("DEEPEVAL_TELEMETRY_OPT_OUT", "RAGAS_DO_NOT_TRACK"):
        environment.pop(switch)
    os.environ.update(environment)
    os.environ.pop("DEEPEVAL_TELEMETRY_OPT_OUT", None)
    os.environ["RAGAS_DO_NOT_TRACK"] = "false"

with egress_guard() as log:
    from deepeval.metrics import FaithfulnessMetric
    from deepeval.test_case import LLMTestCase
    from rag_quality.judges import build_judge
    from ragas.metrics.collections import Faithfulness

    judge = build_judge(base_url=base_url, api_key="sk-local-test", alias="judge")
    case = LLMTestCase(
        input="How long are invoices kept?",
        actual_output="Invoices are kept for seven years.",
        retrieval_context=["The retention policy keeps invoices for seven years."],
    )
    deepeval_metric = FaithfulnessMetric(
        model=judge.deepeval, async_mode=False, include_reason=False
    )
    # A full evaluation run: the path the quality gate uses, and the one DeepEval reports usage for.
    from deepeval import evaluate
    from deepeval.evaluate.configs import AsyncConfig, DisplayConfig

    evaluate(
        test_cases=[case],
        metrics=[deepeval_metric],
        async_config=AsyncConfig(run_async=False),
        display_config=DisplayConfig(
            show_indicator=False, print_results=False, inspect_after_run=False
        ),
    )
    from deepeval.telemetry import client as deepeval_telemetry

    deepeval_telemetry.flush()
    ragas_result = asyncio.run(
        Faithfulness(llm=judge.ragas).ascore(
            user_input=case.input,
            response=case.actual_output,
            retrieved_contexts=case.retrieval_context,
        )
    )
    # Give the libraries' background uploaders a chance to try (the control must see them).
    time.sleep(12)
    print(
        json.dumps(
            {
                "denied": sorted(set(log.denied)),
                "deepeval": deepeval_metric.score,
                "ragas": ragas_result.value,
            }
        ),
        flush=True,
    )
    os._exit(0)  # exit inside the guard: no upload at interpreter shutdown can slip out
