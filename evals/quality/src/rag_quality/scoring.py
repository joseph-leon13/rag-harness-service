"""Score a run's cases with DeepEval and RAGAS through ONE judge, recording errors, never zeros.

Every metric is built with the judge from `judges.build_judge` (`model=` for DeepEval, `llm=` for
RAGAS); nothing here names a default model. A judge call whose reply does not parse becomes an
error row for that case and metric. It is never counted as a score.

RAGAS: Faithfulness, ContextPrecision and ContextRecall take only an LLM in ragas 0.4.4, so no
embeddings are built or used. RAGAS AnswerRelevancy needs embeddings and is skipped (the reason is
recorded in the summary); DeepEval's AnswerRelevancy runs on the judge alone.

JSON compliance = judge replies that parsed / (parsed + unparseable). DeepEval is counted per
judge reply (each reply is parsed against its schema). RAGAS hides its parsing inside instructor,
so it is counted per metric call: a call that raised counts as not parsed. Judge calls that failed
before a reply (network, HTTP) are errors on the case but not counted against compliance for
DeepEval.
"""

import asyncio
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase
from ragas.metrics.collections import ContextPrecision, ContextRecall, Faithfulness

from rag_quality.artifacts import QualityCase, RunArtifacts
from rag_quality.judges import Judge

DEEPEVAL_METRIC_CLASSES = {
    "faithfulness": FaithfulnessMetric,
    "answer_relevancy": AnswerRelevancyMetric,
    "contextual_precision": ContextualPrecisionMetric,
    "contextual_recall": ContextualRecallMetric,
}
SKIPPED_METRICS = {
    "ragas.answer_relevancy": "needs embeddings; none are built (no default embedding is allowed)",
}


@dataclass
class ScoreRow:
    query_id: str
    library: str
    metric: str
    score: float | None
    success: bool | None
    error: str | None
    judge_alias: str


@dataclass
class ComplianceMeter:
    parsed: int = 0
    unparseable: int = 0

    @property
    def rate(self) -> float | None:
        return compliance_rate(self.parsed, self.unparseable)


@dataclass
class ScoreReport:
    rows: list[ScoreRow] = field(default_factory=list)
    compliance: dict[str, ComplianceMeter] = field(
        default_factory=lambda: {"deepeval": ComplianceMeter(), "ragas": ComplianceMeter()}
    )


def compliance_rate(parsed: int, unparseable: int) -> float | None:
    """Share of judge replies that parsed; None when there were no replies to judge."""
    total = parsed + unparseable
    return None if total == 0 else parsed / total


def build_deepeval_metrics(judge: Judge) -> dict[str, Any]:
    """Fresh DeepEval metrics, each given our judge explicitly (metrics keep per-case state)."""
    return {
        name: metric_class(model=judge.deepeval, async_mode=False, include_reason=False)
        for name, metric_class in DEEPEVAL_METRIC_CLASSES.items()
    }


def build_ragas_metrics(judge: Judge) -> dict[str, Any]:
    return {
        "faithfulness": Faithfulness(llm=judge.ragas),
        "context_precision": ContextPrecision(llm=judge.ragas),
        "context_recall": ContextRecall(llm=judge.ragas),
    }


def meter_deepeval_parsing(judge: Judge, meter: ComplianceMeter) -> None:
    """Count every reply the DeepEval judge parses, and every one it cannot."""
    original = judge.deepeval._parse

    def counted(content: str | None, schema: Any) -> Any:
        try:
            value = original(content, schema)
        except Exception:
            meter.unparseable += 1
            raise
        meter.parsed += 1
        return value

    judge.deepeval._parse = counted


def _describe(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"[:500]


def _valid(score: Any) -> bool:
    return isinstance(score, int | float) and not math.isnan(score)


def _score_deepeval(case: QualityCase, judge: Judge, rows: list[ScoreRow]) -> None:
    test_case = LLMTestCase(
        input=case.question,
        actual_output=case.answer,
        expected_output=case.reference,
        retrieval_context=case.contexts,
    )
    for name, metric in build_deepeval_metrics(judge).items():
        try:
            metric.measure(test_case, _show_indicator=False)
            if not _valid(metric.score):
                raise ValueError("the metric returned no score")
            row = ScoreRow(
                case.query_id,
                "deepeval",
                name,
                float(metric.score),
                bool(metric.is_successful()),
                None,
                judge.alias,
            )
        except Exception as error:
            row = ScoreRow(
                case.query_id, "deepeval", name, None, None, _describe(error), judge.alias
            )
        rows.append(row)


async def _score_ragas(
    cases: list[QualityCase], judge: Judge, rows: list[ScoreRow], meter: ComplianceMeter
) -> None:
    metrics = build_ragas_metrics(judge)
    for case in cases:
        arguments = {
            "faithfulness": {
                "user_input": case.question,
                "response": case.answer,
                "retrieved_contexts": case.contexts,
            },
            "context_precision": {
                "user_input": case.question,
                "reference": case.reference,
                "retrieved_contexts": case.contexts,
            },
            "context_recall": {
                "user_input": case.question,
                "reference": case.reference,
                "retrieved_contexts": case.contexts,
            },
        }
        for name, metric in metrics.items():
            try:
                result = await metric.ascore(**arguments[name])
                if not _valid(result.value):
                    raise ValueError("the metric returned no score")
                meter.parsed += 1
                row = ScoreRow(
                    case.query_id, "ragas", name, float(result.value), None, None, judge.alias
                )
            except Exception as error:
                meter.unparseable += 1
                row = ScoreRow(
                    case.query_id, "ragas", name, None, None, _describe(error), judge.alias
                )
            rows.append(row)


def score_cases(cases: list[QualityCase], judge: Judge) -> ScoreReport:
    report = ScoreReport()
    meter_deepeval_parsing(judge, report.compliance["deepeval"])
    for case in cases:
        _score_deepeval(case, judge, report.rows)
    asyncio.run(_score_ragas(cases, judge, report.rows, report.compliance["ragas"]))
    return report


def summarize(report: ScoreReport, run: RunArtifacts, judge_alias: str) -> dict[str, Any]:
    scores: dict[str, list[float]] = defaultdict(list)
    errors: dict[str, int] = defaultdict(int)
    for row in report.rows:
        key = f"{row.library}.{row.metric}"
        if row.score is None:
            errors[key] += 1
        else:
            scores[key].append(row.score)
    metrics = {
        key: {
            "mean": (sum(scores[key]) / len(scores[key])) if scores[key] else None,
            "scored": len(scores[key]),
            "errored": errors[key],
        }
        for key in sorted(set(scores) | set(errors))
    }
    parsed = sum(meter.parsed for meter in report.compliance.values())
    unparseable = sum(meter.unparseable for meter in report.compliance.values())
    return {
        "judge_alias": judge_alias,
        "run_dir": str(run.run_dir),
        "counts": run.counts.as_dict(),
        "metrics": metrics,
        "skipped_metrics": SKIPPED_METRICS,
        "json_compliance": {
            **{
                name: {**asdict(meter), "rate": meter.rate}
                for name, meter in report.compliance.items()
            },
            "overall": compliance_rate(parsed, unparseable),
        },
        "library_versions": {name: metadata.version(name) for name in ("deepeval", "ragas")},
    }


def write_outputs(report: ScoreReport, summary: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "scores.jsonl").open("w", encoding="utf-8") as handle:
        for row in report.rows:
            handle.write(json.dumps(asdict(row)) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def score_run(run: RunArtifacts, judge: Judge, out_dir: Path) -> dict[str, Any]:
    report = score_cases(run.cases, judge)
    summary = summarize(report, run, judge.alias)
    write_outputs(report, summary, out_dir)
    return summary
