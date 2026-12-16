# rag-harness-quality

Model-judged answer-quality scoring (DeepEval and RAGAS) over the service's run artifacts.

**Why a separate project.** It has its own `pyproject.toml` and `uv.lock`, so the two libraries
never touch the service's lock or production image. Those libraries:

- pin `click` and `rich` below the service's versions;
- bring a large data stack;
- install a pytest plugin that would load in every test run.

This project reads run artifacts and never imports the service; a test enforces that.

```bash
cd evals/quality
uv sync
uv run pytest
```

## Scoring a run

Input is a run directory written by the service's `rag-eval run --e2e` (`manifest.json`,
`summary.json`, `items.jsonl` or `items.jsonl.gz`). Each item's first e2e attempt becomes one case.
Refusal cases (reference null), items with no e2e attempts, attempts with no answer and attempts
with no retrieved contexts (the answer is the canned insufficient-context reply) are skipped and
counted. A missing required field fails with the file and line.

```bash
export QUALITY_GATEWAY_URL=http://localhost:4000/v1   # the Gateway's OpenAI-compatible root
export QUALITY_GATEWAY_KEY_FILE=/path/to/key          # a path; the key is never an argument
export QUALITY_JUDGE_ALIAS=judge
uv run rag-quality score RUN_DIR --out OUT_DIR
```

It writes `OUT_DIR/scores.jsonl` (one row per case per metric: score, success, error, judge alias)
and `OUT_DIR/summary.json` (per-metric mean, scored and errored counts, JSON-compliance rate,
counts, library versions).

- **DeepEval** (all with `model=` our judge): Faithfulness, AnswerRelevancy, ContextualPrecision,
  ContextualRecall.
- **RAGAS** (all with `llm=` our judge): Faithfulness, ContextPrecision, ContextRecall. None of
  these needs embeddings, so none are built. RAGAS AnswerRelevancy needs embeddings and is skipped
  (recorded in `skipped_metrics`).
- A judge reply that does not parse is an error row with no score. It is never counted as 0.
- JSON compliance = replies that parsed / all replies (DeepEval per reply; RAGAS per metric call,
  since it parses inside its own client).

**The gate.** `thresholds.yaml` holds a minimum mean per DeepEval metric and a minimum
JSON-compliance rate, and a maximum error share per metric (`max_error_rate`, errors of any cause
over all cases). The numbers are provisional. A metric with no scored case, or too many errored
cases, fails.

```bash
QUALITY_RUN_DIR=RUN_DIR uv run pytest -m quality tests/test_answer_quality_gate.py
```

Without `-m quality` and `QUALITY_RUN_DIR` the gate test is skipped. The gate logic itself is tested
in `tests/test_answer_quality.py` against a fake judge.

## Nothing leaves the machine

Both libraries send anonymous usage events by default, and both fall back to a hosted model (OpenAI)
when a metric is not given a judge. Four things prevent that:

- **`local_only.apply(build_dir)`** sets the off-switches before either library is imported. Two of
  them have traps (and DeepEval's own pytest plugin is switched off, because it would import
  DeepEval before those switches are set):
  - RAGAS needs exactly `RAGAS_DO_NOT_TRACK=true` (`1` does not work).
  - DeepEval must not read `.env` files from the working directory.

  It keeps every file either library writes inside one build directory. It also refuses to run if
  a variable would route data to a hosted service: `CONFIDENT_API_KEY`, `OPENAI_*`, DeepEval's
  `USE_*_MODEL` switches, or LangSmith tracing.
- **`egress_guard`** is a tripwire for the tests. It refuses Python-level name lookups and
  connections to anything but loopback (and hosts it is given), and records each attempt. That
  covers `requests`, httpx and the OpenAI SDK, which is how both libraries send their usage events.
  A positive-control test runs both libraries with their telemetry switches on and checks that the
  guard refuses both vendors' hosts, so the guard, not just the switches, is what keeps data in.

  It does not cover:
  - UDP sent on an unconnected socket;
  - networking done in C (for example grpcio's own resolver);
  - child processes.

  A real scoring run should also have operating-system egress limits: a container that can reach
  only the Gateway.
- **`judges.build_judge`** is the one place a judge is built. It refuses to build:
  - without an explicit Gateway URL, or without its key;
  - with a URL on a hosted provider's domain (OpenAI, Anthropic, Google and similar);
  - with an alias that looks like a hosted model name.

  A metric built without a judge would still fall back to OpenAI inside the library. What stops it
  is the refusal of `OPENAI_*` variables and the guard. So build every metric with `model=` from
  this factory.

  Both libraries ask the Gateway for JSON matching the metric's schema (`response_format`
  json_schema), so a small local model is constrained to valid output.
- **The probe** (`tests/egress_probe.py`) runs one DeepEval and one RAGAS metric end to end against
  a loopback fake judge, in a fresh interpreter.

Pins: `deepeval==4.3.7`, `ragas==0.4.4` (not 0.4.3 or earlier, which have an SSRF advisory).
`pip-audit` reported no known vulnerabilities in the lock on 2026-12-16.
