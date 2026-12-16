# Baselines

Frozen `rag-eval` runs that later changes are compared against (`rag-eval compare`, `rag-eval gate`).
Each directory holds the run's `manifest.json` (dataset hash, config, the models that served it,
the commit), `items.jsonl.gz` (one line per query) and `summary.json`.

| Baseline | What it is |
| --- | --- |
| `ci-tiny` | The committed `tiny` fixture with a deterministic hashing embedder. A test re-runs it on every build and fails if a metric moves or a hidden document leaks. |
| `dense-scifact` | The dense-only "before" baseline on BEIR SciFact (test split). |
| `dense-synthetic-tech` | The dense-only "before" baseline on the synthetic multi-tenant set (seed 1, test split). |
| `lexical-scifact` | Keyword-only (BM25) on SciFact (test split): the BM25 sanity check. |
| `lexical-synthetic-tech` | Keyword-only on the synthetic multi-tenant set (seed 1, test split). |
| `hybrid-scifact` | Hybrid (dense + BM25, RRF) on SciFact (test split): the "after" of the registered decision. |
| `hybrid-synthetic-tech` | Hybrid on the synthetic multi-tenant set (seed 1, test split); not in the registered decision. |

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
