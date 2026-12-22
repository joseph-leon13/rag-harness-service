# Configuration

Every setting, the runtime flags, and how to set the human-review threshold.

## Settings

Settings come from environment variables and `.env`. Names are case-insensitive. No credential
has a default. Outside `ENVIRONMENT=development`, `JWT_SECRET` must be a non-default secret of
at least 32 characters.

| Variable | Default | Meaning |
|---|---|---|
| `ENVIRONMENT` | `development` | `development`, `staging` or `production`. |
| `LOG_LEVEL` | `INFO` | Python logging level. |
| `JWT_SECRET` | none | HS256 signing secret. Unset in development means every token is rejected. |
| `JWT_AUDIENCE` / `JWT_ISSUER` | none | Checked when set. |
| `JWT_LEEWAY_SECONDS` | `30` | Clock-skew allowance (0-300). |
| `ADMIN_ROLE` | `admin` | Token role claim that grants the policy's `admin` role. |
| `AUTHZ_POLICY` | `builtin:default` | Authorization policy: a built-in name or a path to a policy YAML (roles, their actions, visibility rules). An invalid policy stops startup. |
| `GATEWAY_BASE_URL` | none | OpenAI-compatible base of the Gateway, e.g. `http://gateway:4000/v1` (set with `GATEWAY_API_KEY`; plain http only for loopback or a single-label host name). Required to start the service. |
| `GATEWAY_API_KEY` | none | Scoped virtual key (env or the `gateway_api_key` secret file). |
| removed names | refused | `AWS_PARTITION`, `GATEWAY_BACKEND`, `BEDROCK_ENDPOINT_URL`, `BEDROCK_USE_FIPS`, `LITELLM_BASE_URL`/`LITELLM_API_KEY`, `MODEL_CATALOG_*` and `ENABLE_REDUCTO`/`REDUCTO_API_KEY` stop startup when set and non-empty, so a stale `.env` cannot look as if it still works. The FIPS and partition ones point at [ADR 0003](adr/0003-fips-and-govcloud-not-configured-here.md). `AWS_REGION` is ignored. |
| `LANGSMITH_TRACING`, `LANGCHAIN_TRACING_V2` and similar | refused | Not settings: a truthy value stops startup, because ambient LangChain tracing would send every prompt (which holds tenant documents) to a third party. Tracing is forced off for the process. |
| `CHAT_ALIAS_FAST` | `fast` | Alias for compaction. |
| `CHAT_ALIAS_SYNTHESIS` | `smart` | Default alias for answers. |
| `EMBEDDING_ALIAS` | `embed` | Alias for embeddings. |
| `EMBEDDING_DIMENSIONS` | none | Vector width the Gateway returns (1 to 16000); sent with each call when set, and every response is checked against it. |
| `EMBEDDING_QUERY_PREFIX` / `EMBEDDING_DOCUMENT_PREFIX` | empty | Text prepended to queries and to documents, for models that need it (at most 512 characters; double-quote a value to carry `\n`). |
| `CHAT_ALIASES_ALLOWED` | none | Comma-separated extra chat aliases a request may name. The three configured chat roles are always allowed. |
| `EVAL_JUDGE_ALIAS` | none | Chat alias for the LLM judge; use a stronger model than the one being judged. |
| `MODEL_TIMEOUT_SECONDS` | `60` | Read timeout per model call. |
| `MODEL_MAX_ATTEMPTS` | `3` | Total attempts per model call. |
| `RETRIEVAL_TOP_K` | `5` | Chunks retrieved per question. |
| `RETRIEVAL_LEXICAL_ENABLED` | `true` | Hybrid retrieval (dense + BM25, RRF fusion). `false` restores dense-only retrieval exactly; with it off, the fusion, BM25 and candidate settings are ignored (dense-only uses the baseline values). |
| `RETRIEVAL_RRF_K` / `RETRIEVAL_CANDIDATE_K` | `10` / `200` | RRF constant and candidates per leg: the measured setting. Used only while a second leg is on. |
| `DOMAIN_PROFILE` | `default` | Keyword analysis (vocabulary, identifiers, chunking hints): a built-in profile name or a path to a profile YAML. |
| `RETRIEVAL_BM25_K1` / `RETRIEVAL_BM25_B` | `0.9` / `0.4` | BM25 constants (the BEIR/Anserini defaults). |
| `RETRIEVAL_IDENTIFIER_ENABLED` | `false` | A third leg that matches part numbers and similar identifiers exactly. Not measured, so off. |
| `RETRIEVAL_NEAR_DUPLICATE_COSINE` | none | Drop a chunk at least this similar (0.5 to 1) to a better one. |
| `RETRIEVAL_MAX_CHUNKS_PER_DOC` | none | Cap on chunks from one document (1 to 50). |
| `RETRIEVAL_MMR_LAMBDA` | none | Maximal marginal relevance: 1 is pure relevance, 0 is pure variety. |
| `ENABLE_HITL_LOW_CONFIDENCE` | `true` | Deploy-time killswitch for the approval step. |
| `HITL_MIN_CONFIDENCE` | `0.35` | Cosine threshold below which a human reviews. [Calibrate it](#calibrating-the-review-threshold). |
| `COMPACTION_TRIGGER_PAIRS` / `COMPACTION_KEEP_PAIRS` | `8` / `4` | History compaction; never splits a human/AI pair. |
| `MAX_UPLOAD_BYTES` | `20971520` | Larger uploads are `413`. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Chunking, in characters. |
| `EMBED_BATCH_SIZE` / `EMBED_CONCURRENCY` | `32` / `4` | Embedding batches and parallelism. |
| `EVAL_MAX_SAMPLES` | `50` | Cap per `/evals/run` request. |
| `BREAKER_FAILURE_THRESHOLD` / `BREAKER_RESET_SECONDS` | `5` / `30` | Circuit breaker per model alias. |
| `STORAGE_BACKEND` / `CHECKPOINTER` | `memory` / `memory` | `memory` or `postgres`. Production refuses memory unless `ALLOW_EPHEMERAL_STORAGE=true`. |
| `ALLOW_EPHEMERAL_STORAGE` | `false` | Allow memory backends in production (data lost on restart). |
| `DATABASE_URL` | none | `postgresql://user@host:port/db`; required for the postgres backends. No password in the URL outside development. |
| `DATABASE_PASSWORD` | none | Env or the `database_password` secret file. |
| `RAG_SECRETS_DIR` | none | Process variable (not a setting): directory of secret files. The image sets `/run/secrets`. |
| `DB_POOL_MIN_SIZE` / `DB_POOL_MAX_SIZE` | `1` / `10` | Application pool. |
| `CHECKPOINT_POOL_MIN_SIZE` / `CHECKPOINT_POOL_MAX_SIZE` | `1` / `10` | Checkpointer pool (its own connections). |
| `DB_POOL_TIMEOUT_SECONDS` | `10` | Wait for a pooled connection. |
| `DB_STATEMENT_TIMEOUT_MS` | `30000` | Per-statement timeout on app connections. |
| `INGEST_MAX_ACTIVE_JOBS_PER_TENANT` | `4` | More active jobs for a tenant are `429`. |
| `INGEST_MAX_CONCURRENT_JOBS` | `2` | Concurrent ingest jobs per process. |
| `INGEST_JOB_LEASE_SECONDS` / `INGEST_HEARTBEAT_SECONDS` | `300` / `30` | Job lease and heartbeat; the lease must be at least 3x the heartbeat. |
| `INGEST_RETRY_MAX_ATTEMPTS` | `3` | Attempts per run of a job; 1 means no retry. |
| `INGEST_RETRY_BASE_SECONDS` / `INGEST_RETRY_MAX_SECONDS` | `5` / `60` | Retry backoff: the first delay, doubling, and its cap. |
| `INGEST_MAX_RECOVERIES` / `INGEST_RECOVERY_BATCH` | `2` / `10` | How often a stale job may be claimed again, and how many one pass claims. |
| `TELEMETRY_OTLP_ENDPOINT` | none | OTLP/HTTP collector; nothing is exported without it (see [Telemetry](TELEMETRY.md)). |
| `TELEMETRY_SERVICE_NAME` | `rag-harness-service` | Service name on traces and metrics. |
| `MIGRATION_DATABASE_URL` / `MIGRATION_DATABASE_PASSWORD` | none | `rag-migrate` only: owner connection (password also via the `migration_database_password` secret file). |

The alias, the dimensions and both prefixes together form the **embedding identity** stored with
every chunk: change any of them and existing chunks are stale until re-ingested (see [Known gaps](KNOWN-GAPS.md)).

`.env.example` lists every variable with an empty value. `Settings` sets `env_ignore_empty=True`,
so an unedited copy loads and every empty variable falls back to its default (a test covers it).

## Runtime flags

An operator with the `platform_admin` role can switch these at runtime with `PUT /flags/{name}`. All
default to on, and they apply to every tenant. A name outside this list cannot be read or set.

| Flag | Switches |
| --- | --- |
| `hitl_low_confidence` | Human review of low-confidence questions |
| `history_compaction` | Summarizing long conversations |
| `llm_judge` | The model judge in `POST /evals/run` |
| `retrieval_lexical` | Keyword search |
| `retrieval_identifier` | Identifier search |
| `retrieval_diversity` | Near-duplicate removal, the per-document cap and MMR |

The three retrieval flags can only turn a stage off: a stage runs when both its setting and its flag
are on.

## Calibrating the review threshold

`HITL_MIN_CONFIDENCE` is a cosine-similarity threshold on the top retrieved chunk. **Score
distributions differ between embedding models and between versions of the same model.** A value
tuned for one model is meaningless for another: too high and nearly every question is paused for
review, too low and genuinely unsupported answers are never reviewed. The default `0.35` was
chosen for the test embeddings, not for any production model. Before relying on the approval
step, measure the score distribution of known-good and known-bad questions on your embedding
model and set the threshold from that. Re-measure whenever the embedding model or its version
changes. Under hybrid retrieval the confidence is still the dense cosine, but it is the maximum
over the FUSED top-k, which can be lower than the dense-only top-1 (fusion can push the best
dense chunk out of the top-k). A threshold calibrated on dense-only retrieval may therefore pause
more turns; recalibrate it on hybrid. `ENABLE_HITL_LOW_CONFIDENCE=false` or the `hitl_low_confidence` flag turns the step off.
