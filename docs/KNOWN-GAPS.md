# Known gaps

Everything known to be missing, limited or surprising.

## Persistence and platform

- The default backend is in-memory (lost on restart); use `STORAGE_BACKEND=postgres` and
  `CHECKPOINTER=postgres` for durability.
- Vector search is exact (filter, then rank) with no ANN index: correct at expected tenant
  sizes, but a scale path (HNSW/IVFFlat with partial indexes or partitioning) is future work,
  because approximate indexes filter after the index scan.
- Per-thread locks are per process: run one app replica (or use sticky routing) until a
  cross-replica lease/fencing design exists.
- An interrupted ingest job resumes only after its lease expires (up to
  `INGEST_JOB_LEASE_SECONDS` after a restart), and a resumed job uses the submitter's roles,
  clearance and attributes from submit time, not the current ones, until the submitting token
  expires. Resumed jobs hold their bytes in memory while
  they wait for an ingest slot.
- A job has no retry fields: its attempt count and next retry time are only in the log and in a
  failed job's error. Storing them on the job (and a `retrying` status) needs a schema migration;
  it is planned for when a job-status reader needs them.
- An upload that has not committed yet still applies when it finishes, even after a later delete,
  reclassification or newer upload of the same document. A pending admin upload can lower a
  classification that was set after it was submitted
  ([ADR 0005](adr/0005-transactions-isolation-and-at-least-once-ingest.md)).
- The eval dataset is written (with a human review step) but no eval run reads it yet.
- Episodic memory is recorded but not injected into prompts.
- No OIDC/JWKS identity provider yet; only HS256. No rate limiting.
- No FIPS or GovCloud claim is made for any traffic or container ([ADR 0003](adr/0003-fips-and-govcloud-not-configured-here.md)).

## Retrieval

- A replacement that commits while a search is running can mix two versions of the document in one
  result, and the classification recorded for that answer can then be too low. No text the caller
  may not read was found to leak. Three tests marked as expected failures pin it (ADR 0005).
- Hybrid search is the default although it lowered ranking quality on one of three public datasets
  (FiQA, nDCG@10 -0.025). Nothing detects such a collection, and the choice is per deployment, not
  per collection ([Evaluation](EVALUATION.md#does-it-hold-in-other-domains)).
- All figures come from a local embedding model; no cloud model has been run.
- Documents ingested before profile-aware ingestion have no keyword postings and no analyzer
  stamp. Dense retrieval still finds them; keyword search does not until they are re-ingested. The
  `retrieval_stale_analyzer` mode and warning fire only when the lexical leg returns nothing for
  the whole query, so in a mixed corpus the old documents are silently dense-only.

## Authorization (known, not fixed)

- An explicit `doc_id` taken by a document the caller cannot read answers `409`, which reveals that
  the id exists in the tenant, and a user can occupy an explicit `doc_id` (for example a high-clearance user) so that other
  users cannot use it. The default `doc_id` includes the user, so it has neither problem.
- Job status is tenant-wide: any user of a tenant who holds a job id can read its classification,
  attributes, source name and error. Job ids are random, but they are not scoped to the submitter.
- Authorization is not constant-time.
- Attribute changes on a principal take effect when a new token is issued.
- No database-level (row-level security) enforcement of attribute policy: the database enforces the
  tenant only.
- Stored thread text (checkpoints) is not scrubbed when a document is deleted, reclassified or a
  clearance is lowered; the thread is refused with `409 THREAD_STALE`, but the text stays at rest.
- Feature flags apply to every tenant (operator-only); there are no per-tenant overrides.
- Card redaction is a heuristic. It redacts any run of adjacent digit groups (13 to 19 digits)
  that passes the Luhn check, taking the union of overlapping candidates, so it can over-redact
  long lists of short numbers by chance and it cannot catch obfuscated or spelled-out numbers.
  It is not a substitute for not sending card data to the service.
- `GET /health` discloses the environment without a token. The default `ENVIRONMENT`
  is `development`; set it explicitly in every deployment.
- Checkpoints persist with no retention policy, including the up-to-50 `eval-<uuid>` threads each
  eval run creates.
- Row-level security is ENABLED, not FORCED. It protects tenants only while the startup role check
  holds, which is why the app refuses to start as an owner, superuser or BYPASSRLS role.
- If the `vector` extension is missing, startup reports "could not connect within Ns" (the
  pool's configure step fails) rather than the precise reason. A deployment that uses Postgres
  only for the checkpointer (`CHECKPOINTER=postgres`, `STORAGE_BACKEND=memory`) still needs the
  `rag` schema migrated and the `vector` extension, because startup runs the same role and
  schema verification.
- Text that cannot be stored is only partly covered. NUL (U+0000) is rejected or stripped at every
  edge and by a guard on every repository method. Lone UTF-16 surrogates (for example the JSON
  escape `\ud800` in an uploaded `.json` file, a JWT `sub`, or an unknown JSON key) are not
  handled: Postgres rejects them where the in-memory backend accepts them, so such input can fail
  a job or return a `500`.
- The NUL guard wraps only plain public coroutine methods defined on a repository class
  (async generators, sync methods and classmethods are skipped), and its source-scan gate uses the
  same rule. The LangGraph checkpointer is outside the guard: graph-state strings are safe only
  because each source is sanitized separately, so a new state field filled from a new external
  source must be sanitized by its author.
- Migration `0002` drops the old two-argument stale-job sweep function. An older app build running
  against a newer schema fails its sweep every tick (`UndefinedFunction`), so stuck jobs would
  fill the per-tenant cap and tenants would get `429`. Deploy the new image before, or together
  with, the migration.
- The stale-job sweep is the one cross-tenant write the app role can make. Its lease floor
  (30 seconds) is about the heartbeat interval, so a job that is heartbeated every 30 seconds can
  occasionally be old enough to be swept by a compromised app role; row-level security protects
  against a forgotten tenant predicate, not against a compromised app role.
- The `global_tx` source-scan gate matches the function name, not a direct
  `db.pool.connection()` call. Row-level security still fails closed for such a call.
- `GET /feedback/candidates` loads every pending candidate in the tenant and filters in Python:
  fine at expected sizes, unbounded in principle.
- The database bootstrap script passes role passwords as `psql -v` arguments, visible to `ps`
  inside the container during first initialization only.

## Model gateway and configuration

- Changing the embedding identity (alias, dimensions or either prefix) leaves old vectors from
  another space; search only compares vectors with the same identity, so queries answer
  "insufficient context" (flagged with the `retrieval_stale_embeddings` execution mode) until
  documents are re-ingested.
- The local profile has run end to end against real models (ADR 0002 checklist, 2026-12-14). Two
  items are still open: proof that offline mode makes no outbound request, and the image
  signature check. The local models are development stand-ins; no quality number comes from
  them.
- The service cannot see a model swapped behind an unchanged alias on a deployed Gateway: the
  frozen-alias test covers only the repository's config. Vectors from the new model would be
  compared with the old ones under the same identity.
- A body `api_key` is accepted by this Gateway version, and an embeddings call sent to a chat alias
  is not blocked by it; the service never sends the former and its alias policy guards the latter.
- The Gateway image is pinned and its signature check has not been run; a newer security advisory
  needs a human to bump the pin.
- One app replica, so the Gateway adds no scale yet.

## Ingestion and operations

- Ingest is capped per tenant (`429`) and per process, but still shares the default thread
  executor with query-time embedding, so a burst of uploads can slow queries.
- The `MAX_UPLOAD_BYTES` cap applies after Starlette has spooled the request body. Cap request
  size at the proxy as well.
- Real Starlette client-disconnect cleanup of streams is only tested at the service-generator
  level, not through a live server.
- Unknown routes and methods use the error envelope with codes like `HTTP_404`.
