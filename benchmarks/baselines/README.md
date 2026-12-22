# Baselines

Frozen `rag-eval` runs that later changes are compared against (`rag-eval compare`, `rag-eval gate`).
Each directory holds the run's `manifest.json` (dataset hash, config, the models that served it,
the commit), `items.jsonl.gz` (one line per query) and `summary.json`.

| Baseline | What it is |
| --- | --- |
| `ci-tiny` | The committed `tiny` fixture with a deterministic hashing embedder. A test re-runs it on every build and fails if a metric moves or a hidden document leaks. |
| `ci-hybrid` | The default hybrid search on the synthetic multi-tenant set (seed 1, test split), embedded by the fake model server. The same check on every build. The vectors are not a model's, so its scores are not a quality result. |
| `dense-scifact` | The dense-only "before" baseline on BEIR SciFact (test split). |
| `dense-synthetic-tech` | The dense-only "before" baseline on the synthetic multi-tenant set (seed 1, test split). |
| `lexical-scifact` | Keyword-only (BM25) on SciFact (test split): the BM25 sanity check. |
| `lexical-synthetic-tech` | Keyword-only on the synthetic multi-tenant set (seed 1, test split). |
| `hybrid-scifact` | Hybrid (dense + BM25, RRF) on SciFact (test split): the "after" of the registered decision. |
| `hybrid-synthetic-tech` | Hybrid on the synthetic multi-tenant set (seed 1, test split); not in the registered decision. |
| `dense-`, `lexical-`, `hybrid-nfcorpus` | The same three configs on BEIR NFCorpus (test split), run to check the decision on another domain. |
| `dense-`, `lexical-`, `hybrid-fiqa` | The same on BEIR FiQA (test split). Hybrid is **worse** than dense here. |

## Dense-only baseline, 2026-12-16

Retrieval as the service does it today: dense vectors only, no keyword search, no reranking.

- Commit `2192e58`, memory backend, config `benchmarks/configs/baseline_dense.yaml`.
- Embedding alias `embed`, served by `openai/bge-m3` (deployment `embed-local-1`).

These are development figures from a local model, not published benchmark results.

| Dataset | Queries | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | Hidden leaks | Permission violations |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SciFact | 300 | 0.644 | 0.771 | 0.894 | 0.610 | 0 | 0 |
| Synthetic (tech) | 54 | 0.920 | 1.000 | 1.000 | 0.894 | 0 | 0 |

How to read these numbers:

- **SciFact.** The published BM25 (keyword search) reference on SciFact is 0.665 nDCG@10, so
  dense-only retrieval sits slightly below keyword search on this dataset.
- **Synthetic set.** Retrieval metrics cover only the 24 questions that have an answer the asker
  may see. The other 30 must be refused (hidden, other tenant, reclassified, deleted or absent),
  and none of their gold documents reached the asker.

Re-run with:

```bash
uv run rag-eval run --dataset scifact --split test --config benchmarks/configs/baseline_dense.yaml
uv run rag-eval synth generate --seed 1 --out .cache/rag-eval/datasets/synthetic-tech
uv run rag-eval run --dataset synthetic-tech --split test --config benchmarks/configs/baseline_dense.yaml
```

## Keyword-only and hybrid, 2026-12-16

The same model and backend as the dense-only baseline (memory backend, embedding alias `embed`
served by `openai/bge-m3`), with the default domain profile and BM25 k1 0.9, b 0.4 (BEIR's
settings). Hybrid fuses dense and BM25 candidates by reciprocal rank fusion with rrf_k 10, tuned on
SciFact train and frozen in `benchmarks/configs/hybrid_rrf.yaml` (commit `f86b2cc`) before the test
run. The keyword-only run is commit `aa41453`, config `benchmarks/configs/lexical_only.yaml`.

| Dataset | Config | Queries | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | Hidden leaks | Permission violations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SciFact | keyword only | 300 | 0.665 | 0.788 | 0.911 | 0.633 | 0 | 0 |
| SciFact | hybrid | 300 | 0.715 | 0.837 | 0.938 | 0.680 | 0 | 0 |
| Synthetic (tech) | keyword only | 54 | 0.985 | 1.000 | 1.000 | 0.979 | 0 | 0 |
| Synthetic (tech) | hybrid | 54 | 0.985 | 1.000 | 1.000 | 0.979 | 0 | 0 |

- `rag-eval sanity` passes the keyword-only SciFact run: 0.665, in line with BEIR's published BM25
  0.665 and inside the registered band (BEIR scored whole documents in Elasticsearch; this scores
  chunks with the service's analyzer, so the exact match is partly coincidence).
- `rag-eval compare dense-scifact hybrid-scifact --rules benchmarks/decision_rules.yaml` returns
  **ADOPT**: nDCG@10 +0.071, 95% paired bootstrap CI [+0.042, +0.101].

Re-run with:

```bash
uv run rag-eval run --dataset scifact --split test --config benchmarks/configs/lexical_only.yaml
uv run rag-eval sanity RUN
uv run rag-eval run --dataset scifact --split test --config benchmarks/configs/hybrid_rrf.yaml
uv run rag-eval compare benchmarks/baselines/dense-scifact RUN --rules benchmarks/decision_rules.yaml
```

## NFCorpus and FiQA, 2026-12-21

The same three frozen configs, model and backend on two more domains. Commit `78e4019`, which
registered the BM25 bands and the reading of a bad result before either dataset was downloaded.

| Dataset | Config | Queries | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | Hidden leaks | Permission violations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NFCorpus | dense only | 323 | 0.300 | 0.148 | 0.274 | 0.503 | 0 | 0 |
| NFCorpus | keyword only | 323 | 0.316 | 0.151 | 0.249 | 0.522 | 0 | 0 |
| NFCorpus | hybrid | 323 | 0.346 | 0.169 | 0.291 | 0.563 | 0 | 0 |
| FiQA | dense only | 648 | 0.402 | 0.462 | 0.704 | 0.491 | 0 | 0 |
| FiQA | keyword only | 648 | 0.234 | 0.293 | 0.528 | 0.294 | 0 | 0 |
| FiQA | hybrid | 648 | 0.377 | 0.468 | 0.693 | 0.444 | 0 | 0 |

- `rag-eval sanity` passes both keyword-only runs (published BM25: 0.325 and 0.236).
- NFCorpus, hybrid minus dense: nDCG@10 +0.046, 95% CI [+0.033, +0.059].
- FiQA, hybrid minus dense: nDCG@10 -0.025, 95% CI [-0.038, -0.012]. `compare` returns **REJECT**.

What this means for the default:
[Evaluation](../../docs/EVALUATION.md#does-it-hold-in-other-domains).

## Before and after permission filtering, 2026-12-21

The authorization work ([ADR 0004](../../docs/adr/0004-one-compiled-visibility-predicate.md))
replaced every hand-written clearance check with one compiled filter. This checks that existing
search did not change. "Before" is commit `ebd0115`; "after" is `dc98e7b`.

**Quality.** The six SciFact and synthetic baselines (SciFact and synthetic; dense, keyword and hybrid) were re-run
on the new code with the memory backend. All 1,062 per-query results (rankings and metrics) equal
the frozen ones exactly, with zero hidden leaks and zero permission violations. The runs reused the
cached `openai/bge-m3` vectors of the original runs, so no model was called.

**Speed on Postgres.** Median retrieval time over the first 30 SciFact test queries (14,698 chunks,
hybrid), alternating old and new code:

| Round | Before | After |
| --- | --- | --- |
| 1 | 3.48 s | 3.75 s |
| 2 | 3.62 s | 3.67 s |
| 3 | 3.41 s | 3.35 s |

The differences are within the variation between rounds. The memory backend showed the same: 0.58 s
and 0.72 s before, 0.63 s and 0.65 s after, over two rounds.

What this does not show:

- These datasets carry no department, region or tag restrictions, so this is not a measurement of
  search quality on restricted documents. The leakage tests cover what a restricted document may
  reveal.
- The timings come from a laptop that was also doing other work. They support "no measurable
  slowdown", not an absolute speed.

**Why it took seconds, and the fix (same day).** The delay was older than this change. Postgres
recomputed the collection-wide keyword statistics for every matching chunk instead of once per
query. With both statistics marked `MATERIALIZED`, the median over the same 30 queries is 0.45 s and
0.47 s (two runs). All 600 SciFact results on Postgres (hybrid and keyword only) still equal the
frozen ones exactly. A test checks the query plan, because the results alone cannot show this.
