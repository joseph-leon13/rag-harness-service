# Phase 1 of 3: corrected foundation of the RAG service

Work only in this project (uv, python 3.12, own git repo). Do not commit. Format with `uv run ruff format`; verify with `uv run pytest` and report the real output.

## Purpose

Rebuild a FastAPI + LangGraph multi-tenant RAG service from this spec (no source to copy). It must run on commercial AWS and on AWS GovCloud Bedrock (FIPS) through an alias-based model gateway.

## Package layout

Src layout, package `rag_harness_service`; run with `uv run uvicorn rag_harness_service.main:app`.

- `core/`: config, exceptions, observability, resilience, security/auth
- `models/`
- `schemas/`: common, rag, feedback, evals
- `api/`: deps, `v1/` (rag, feedback, eval controllers, router)
- `services/`: rag, ingestion, eval, feedback
- `repositories/`: ABCs plus in-memory impls for vector, feedback, jobs, trace, and a checkpoint factory
- `gateway/`: router (alias to model-id catalogs for commercial and aws-us-gov; backends litellm | bedrock_direct) and client (cached chat/embedding model factories)
- `harness/`: graph, state, agents, prompts/*.md, skills/*.md with a loader that sanitizes names, a tools registry with per-tool required clearance, memory (compaction, episodic)
- `pipelines/ingestion/`: parsers (local txt/md/csv/json/pdf; optional Reducto, blocked on aws-us-gov) and chunking

Dependencies: fastapi, uvicorn, pydantic-settings, langgraph, langchain-core/openai/aws/text-splitters, pypdf, httpx, python-multipart, numpy, PyJWT. Dev: pytest, pytest-asyncio, ruff.

## Required behavior and fixes (every item needs a test)

1. Vector search sorts by SCORE descending (the prior design sorted by Document and raised TypeError with 2+ results). Filter tenant and classification BEFORE ranking.
2. Upsert/delete-by-doc_id is scoped by tenant_id; one tenant's doc_id never touches another's chunks.
3. Replace the LLM supervisor with explicit deterministic edges: compact_history -> retrieve -> (confidence gate) -> synthesize -> END. Empty retrieval must NOT loop: after one retrieval attempt go to synthesis, which answers "Insufficient context in indexed documents." Add a graph recursion test.
4. HITL low confidence: separate retrieve node and approval node so the search does not run twice on resume; honor approved=False (stop with a declined status, no answer); honor edited_question. Config killswitch ENABLE_HITL_LOW_CONFIDENCE and threshold HITL_MIN_CONFIDENCE (document that the threshold must be calibrated per embedding model).
5. Identity: do NOT trust X-Tenant-Id / X-Clearance headers. Verify a bearer JWT (HS256 secret from env for dev; an IdentityProvider interface so OIDC/JWKS can be added); claims give tenant_id, user_id, clearance levels, roles. Missing or invalid token -> 401. Startup refuses a default or empty secret outside ENVIRONMENT=development. No default credentials anywhere.
6. Thread isolation: thread ids are bound to the (tenant, user) pair internally (originally tenant-prefixed only; tightened after review); /resume, /rewind and /threads/{id}/checkpoints take the authenticated identity and return 404 for another tenant's thread, or another user's thread in the same tenant. Test cross-tenant access.
7. Feature flags: allowlist of known flag names; the toggle endpoint requires the admin role; flags read from a pluggable store interface (in-memory default). Circuit breaker gets a proper half-open probe state.
8. Streaming (SSE): emit token events ONLY from the synthesis node (filter on metadata langgraph_node); emit an `interrupt` event carrying the payload when the graph interrupts; emit an `error` event on failure. Test with fake models.
9. execution_modes and other per-turn fields are per turn, not accumulated across a thread.
10. Ingestion: doc_id defaults to a content hash or uuid, never the temp file stem; classification validated against an enum and must not exceed the uploader's clearance; blocking parse and IO via asyncio.to_thread; embeddings batched with a concurrency semaphore; ingest returns a job id; a jobs repository records queued/running/failed/completed with the error; GET /rag/ingest/{job_id} (tenant-scoped).
11. Gateway: chat and embedding clients cached (lru_cache keyed on alias + temperature); GovCloud uses botocore use_fips_endpoint via client config, not a hard-coded URL, with an optional endpoint override in config; model-id catalogs overridable by env/YAML, with the ids marked UNVERIFIED in a comment (owner must check list-foundation-models). Unknown alias -> 422.
12. Safety: PII redaction with a Luhn check for card numbers (no masking of arbitrary long numbers), applied to question and context; retrieved context wrapped in an explicit untrusted-data block in the prompt; deterministic citation check that every [doc_id] cited in the answer is among the retrieved ids, returning `citations_verified` plus the list of unknown citations.
13. Observability: log_span stays, and every answered query persists a trace record (trace_id, tenant, thread, question, retrieved ids, answer, model alias, prompt/skill version, execution modes) through a TraceRepository (in-memory now) so feedback can join to it. Feedback verifies the trace belongs to the caller's tenant; corrected answers enter a `pending_review` candidate state, never straight into the eval set.
14. Eval: run with HITL disabled and unique uuid thread ids; add retrieval-only metrics (precision/recall) as a separate cheap function needing no LLM; the LLM judge is optional and configurable to a different, stronger model alias. /evals/run requires the admin role and caps sample count.
15. Compaction: keep behavior (summarize old turns with the fast model) but never split a human/AI pair.

## Notes

- Persistence is in-memory behind repository ABCs in this phase. Phase 2 adds Postgres/pgvector and a Postgres checkpointer, so design the ABCs and the checkpointer factory (selected by config) for that.
- Use a fake chat model and fake deterministic embeddings in tests: no network, no AWS.
- README with how to run, env vars (`.env.example` with no secrets), and a list of known gaps.
- Pin langgraph to a version that supports interrupt() and the `__interrupt__` key in ainvoke output, and state the version you verified against.
- Report honestly any spec item you could not meet.

## Later phases

- Phase 2: Postgres/pgvector repositories, Postgres checkpointer, durable trace/feedback/job stores, shared flag store, closed feedback-to-eval flywheel with a human review step.
- Phase 3: retrieval quality (hybrid BM25 + vector, reranker, per-embedding-model threshold calibration) and a retrieval-only eval CLI used as the regression gate.
