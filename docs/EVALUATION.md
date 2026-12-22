# Evaluation

How the numbers in the README were made, their limits, and how to run your own.

## Results in detail

Retrieval before and after hybrid search, measured with `rag-eval` on the service's own retrieval
(memory backend, embedding alias `embed` served by `openai/bge-m3`). These are development figures
from a local model, not published benchmark results.

The table is in the [README](../README.md#results).

Hidden-document leaks and permission violations were zero in every run. Adding the permission filter
later changed none of the 1,062 per-query results and caused no measurable slowdown on Postgres
([details and limits](../benchmarks/baselines/README.md#before-and-after-permission-filtering-2026-12-21)).

- **The decision was registered first.** `benchmarks/decision_rules.yaml` (adopt if nDCG@10 rises
  by at least 0.01 with a confidence interval above zero, no dataset drops by more than 0.02, and
  zero leaks; thresholds still provisional) was committed before any hybrid run. SciFact is the
  registered dataset; the rules returned **ADOPT**.
- **The keyword leg behaves like standard BM25.** Keyword-only SciFact scores 0.665, in line with
  the published BEIR BM25 figure (0.665) and inside the pre-registered band [0.615, 0.715]. The
  exact match is partly coincidence: BEIR scored whole documents in Elasticsearch, while this
  scores chunks with the service's own analyzer.
- **Tuning used the train split only.** rrf_k was chosen from {10, 20, 40, 60, 100} on SciFact
  train (best 10) and frozen in `benchmarks/configs/hybrid_rrf.yaml` before the single test run.

What did not help, or is not settled:

- **Some queries got worse.** On SciFact, hybrid lowered nDCG@10 on 37 of 300 queries and raised
  it on 75 (188 unchanged). On 15 of the 37, dense-only had the right answer at rank 1; the worst
  fell from 1.0 to 0.39. Fusion can lift a keyword match above the right answer.
- **Tuning moved little.** Train nDCG@10 ranged from 0.731 to 0.742 across rrf_k; the best value
  is the smallest in the grid, and the grid was not extended below 10. candidate_k had no effect,
  because each leg already fetches 200 candidates.
- **The synthetic set is near its ceiling.** Keyword-only already matches hybrid there, and 24
  answerable questions give a wide interval; it is not part of the registered decision.
- **The SciFact decision does not hold everywhere.** See the next section.

- **These runs used the in-memory backend.** The Postgres keyword search is a separate
  implementation; its contract tests check its scores against the same reference within 1e-9
  relative, and an eval test checks its metrics against the memory backend within 1e-9, both on
  small fixtures. These figures were not produced on Postgres. The dense baseline predates the
  chunking change; default chunking is byte-identical (a golden test pins it), so the comparison is
  like for like.

### Does it hold in other domains?

NFCorpus (medical) and FiQA (finance) were run after the decision, to check it. The BM25 bands,
the frozen settings and what a bad result would mean were committed in `decision_rules.yaml`
before either dataset was downloaded. Test split only, no tuning.

- **NFCorpus: yes.** nDCG@10 rose by 0.046, with an interval above zero (136 questions better, 61
  worse). `compare` prints INCONCLUSIVE because only SciFact is a registered decision dataset.
- **FiQA: no.** nDCG@10 fell by 0.025, more than the 0.02 the rules allow, and the interval is
  wholly below zero (129 better, 221 worse). `compare` prints **REJECT**. The right document was
  first for 40.6% of questions with dense search and 33.6% with hybrid. Recall@10 did not change
  measurably: the answers are still found, but ranked lower.
- **The keyword leg is not broken.** Keyword-only scored 0.316 on NFCorpus and 0.234 on FiQA,
  against published BEIR BM25 figures of 0.325 and 0.236; both are inside their bands.
- **Likely reason (not tested):** FiQA questions are everyday language and share few exact terms
  with their answers. Keyword search is far weaker than dense there, and rank fusion gives both
  lists equal weight.
- **What was not done.** No setting was changed after seeing these results; that would be tuning on
  the test split. Weighting the lists per collection, or choosing the mode on FiQA's dev split, are
  the next experiments.

Hybrid stays the default: it won on two of three datasets, and the mean change in nDCG@10 across
the three is +0.031. That is a judgement, not a pass: conversational content like FiQA is better
served by dense-only.

Hybrid is **on by default** with the measured fusion (rrf_k 10, 200 candidates per leg).
`RETRIEVAL_LEXICAL_ENABLED=false` restores dense-only retrieval exactly. The frozen runs are in
`benchmarks/baselines/`.

## Benchmarks (`rag-eval`)

`rag-eval` measures retrieval on a dataset and writes run artifacts. It runs the service's own
retrieval: the same `redact_pii`, the same indexing function the ingestion service uses, the same
`retrieve_with_diagnostics`. A config without a `retrieval:` section measures dense-only retrieval
(the dense baseline, not the service default); `benchmarks/configs/lexical_only.yaml` and
`hybrid_rrf.yaml` measure keyword-only and hybrid retrieval with a domain profile. A keyword or
hybrid run fails when a configured leg returns nothing for every query, and records each leg's
yield in its summary. It needs no FastAPI and never imports the API container.

```bash
cp .env.example .env.eval     # then set GATEWAY_BASE_URL, GATEWAY_API_KEY (the eval host's own
                              # scoped key), EMBEDDING_ALIAS and, for Postgres, DATABASE_URL
uv run rag-eval doctor                                  # env, database guard, Gateway verify
uv run rag-eval datasets list
uv run rag-eval datasets fetch scifact                  # public BEIR archive, md5-checked
uv run rag-eval run --dataset scifact --split test --config benchmarks/configs/baseline_dense.yaml
uv run rag-eval run --dataset scifact --split train --config benchmarks/configs/hybrid_rrf.yaml \
    --set retrieval.rrf_k=20                            # tuning override, recorded in the manifest
uv run rag-eval sanity RUN                              # keyword-only run vs the BM25 band; full
                                                        # decision-split runs only
uv run rag-eval compare RUN_A RUN_B                     # exit 0; 2 when the runs are not comparable
uv run rag-eval freeze RUN --name my-baseline           # copies into benchmarks/baselines/
uv run rag-eval gate --baseline benchmarks/baselines/my-baseline \
    --config benchmarks/configs/baseline_dense.yaml     # exit 1 when a metric or a hard-zero moved
uv run rag-eval synth generate --seed 1 --out .cache/rag-eval/datasets/synthetic-tech
```

Runs, the dataset cache and the embedding cache (`embeddings.sqlite`) live in `.cache/rag-eval/`,
which is gitignored. The cache key includes the model name the Gateway reports on a probe call at
the start of a run, so repointing an alias never reuses old vectors; if the Gateway does not name
its model, the cache is refused. Every run records the models that served it. The default backend
is memory; `--backend postgres` refuses any database whose name does not end in `_eval`, and any
`DATABASE_URL` whose query string has a parameter other than `sslmode` or `connect_timeout`. Tenants
the runner writes are named `eval-{dataset}-{fingerprint}-{tenant_key}`, and every runner write
path refuses a tenant without the `eval-` prefix before writing anything. The fingerprint includes
the model name the Gateway reports on a probe call (made on every run, with or without the cache),
so an alias repointed at another model gets a new index; a Gateway that does not name its model
fails the run.

Exit codes: `0` ok; `1` a gate failed or a `doctor` check failed (Gateway, database); `2` refused
(runs not comparable, a missing or invalid env file or config, a guard, a locked embedding cache;
`doctor` returns 2 for a missing or invalid env file).

`benchmarks/baselines/ci-tiny/` was produced on the committed `tiny` fixture with a deterministic
hashing embedder; a test reruns it and fails the build if the metrics move or a hidden document
leaks. `benchmarks/baselines/ci-hybrid/` does the same for the default hybrid search on 54
multi-tenant questions, embedded by the fake model server; its scores say nothing about a real
model. Numbers from a local-model run are development plumbing figures, not benchmark results.

Answer mode: `rag-eval run ... --e2e [--repeats N] [--chat-alias A]` also asks the real `RagService`
(memory checkpointer, human review off, `origin="eval"`, a fresh thread per attempt) each question
that has an expected answer, and classifies the answers deterministically. The summary gets the
per-outcome counts, the all-N-correct rate and the leak count; an answer that reveals a hidden value
counts toward the hard-zero `hidden_leaks`. The chat alias's serving model is recorded in the
manifest. An e2e run file holds question and passage text, so it stays in `.cache/rag-eval/`
(gitignored) and `freeze` refuses it without `--include-answer-text`.

## Answer-quality scoring

Model-judged scores (DeepEval and RAGAS) live in a separate project, `evals/quality/`, with its own
`pyproject.toml` and lock. Neither library touches the service's dependencies, and the project
never imports the service: it scores run artifacts. Both libraries send usage events and fall back
to hosted models by default. There:

- the telemetry is switched off;
- every judge must be an explicit Gateway alias;
- the tests run under a tripwire that refuses Python-level connections to anything but loopback,
  and prove it catches both libraries when their switches are on.

The tripwire does not replace operating-system egress limits for a real scoring run. See
[evals/quality/README.md](../evals/quality/README.md).
