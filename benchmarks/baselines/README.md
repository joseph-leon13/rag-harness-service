# Baselines

Frozen `rag-eval` runs that later changes are compared against (`rag-eval compare`, `rag-eval gate`).
Each directory holds the run's `manifest.json` (dataset hash, config, the models that served it,
the commit), `items.jsonl.gz` (one line per query) and `summary.json`.

| Baseline | What it is |
| --- | --- |
| `ci-tiny` | The committed `tiny` fixture with a deterministic hashing embedder. A test re-runs it on every build and fails if a metric moves or a hidden document leaks. |
| `dense-scifact` | The dense-only "before" baseline on BEIR SciFact (test split). |
| `dense-synthetic-tech` | The dense-only "before" baseline on the synthetic multi-tenant set (seed 1, test split). |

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
