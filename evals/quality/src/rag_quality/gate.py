"""The answer-quality gate: committed thresholds against a scored run's summary."""

from pathlib import Path
from typing import Any

import yaml

DEFAULT_THRESHOLDS = Path(__file__).resolve().parents[2] / "thresholds.yaml"


def load_thresholds(path: Path = DEFAULT_THRESHOLDS) -> dict[str, Any]:
    thresholds = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("deepeval_min_mean", "min_json_compliance", "max_error_rate"):
        if key not in thresholds:
            raise ValueError(f"{path} is missing {key}")
    return thresholds


def check_gate(summary: dict[str, Any], thresholds: dict[str, Any]) -> list[str]:
    """Reasons the run fails the gate; empty when it passes. A metric with no scored case, or no
    judge replies at all, fails: absence of evidence is not a pass. A metric whose error share
    (errored / (scored + errored), any cause: parse, timeout, 5xx, metric error) exceeds
    `max_error_rate` also fails, so a mean over a few survivors cannot pass."""
    failures: list[str] = []
    for name, minimum in thresholds["deepeval_min_mean"].items():
        entry = summary["metrics"].get(f"deepeval.{name}")
        if entry is None or entry["mean"] is None:
            failures.append(f"deepeval.{name}: no scored cases")
        elif entry["errored"] / (entry["scored"] + entry["errored"]) > thresholds["max_error_rate"]:
            failures.append(
                f"deepeval.{name}: {entry['errored']} of {entry['scored'] + entry['errored']} "
                f"cases errored, above max_error_rate {thresholds['max_error_rate']}"
            )
        elif entry["mean"] < minimum:
            failures.append(f"deepeval.{name}: mean {entry['mean']:.3f} < minimum {minimum}")
    rate = summary["json_compliance"]["overall"]
    minimum_rate = thresholds["min_json_compliance"]
    if rate is None:
        failures.append("json_compliance: no judge replies")
    elif rate < minimum_rate:
        failures.append(f"json_compliance: {rate:.3f} < minimum {minimum_rate}")
    return failures
