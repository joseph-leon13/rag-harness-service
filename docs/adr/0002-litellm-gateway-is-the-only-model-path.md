# ADR 0002: The LiteLLM Gateway is the only model path

Status: accepted (2026-12-08). Built and tested against a Gateway with no upstream models, then run
end to end against real local models on 2026-12-14 (see the manual checklist below; two items are
still open).

## Context

The service used to reach models in two ways at once: an internal alias router that built Amazon
Bedrock clients directly (boto3 and the ambient AWS credentials, a model catalog in code, partition
and FIPS endpoint selection), and an optional second backend that pointed at any LiteLLM-style URL.
That meant provider credentials in the app container, model ids in Python, two code paths that could
disagree, and nothing that stopped a third path from being added. Retrieval-quality work also needs
to swap models freely (a local model for development, a cloud model for published numbers) without
touching service code.

## Decision

- **One thin client.** `gateway/client.py` is the only place model clients are built. Everything
  else receives a chat model or an embeddings object through one provider protocol. It talks to one
  base URL, `GATEWAY_BASE_URL`, over the OpenAI-compatible API.
- **LiteLLM Gateway is the only path, and the service names aliases only.** Aliases (`fast`, `smart`,
  `embed`) are mapped to real models in `docker/litellm/config.yaml`. The service never sees a
  provider model id, and the Gateway holds every provider credential.
- **A scoped service key.** The app holds one virtual key (`docker/litellm/keys.yaml`, registered by
  the one-shot `gateway-bootstrap`) limited to the three aliases, the three routes the service uses
  (`/v1/chat/completions`, `/v1/embeddings`, `/v1/models`) and a budget. The master key is mounted
  only into `gateway` and `gateway-bootstrap`, never into the app.
- **Digest-pinned image.** The Gateway image is pinned by tag and by multi-arch index digest. The
  Python `litellm` package is deliberately not a dependency.
- **Its own Postgres.** The Gateway has a dedicated database (`gateway-db`) on a network that only
  it and the Gateway share. It cannot reach the tenant database and the app cannot reach it.
- **Local models are the default profile.** `docker/litellm/config.yaml` points all three aliases at
  OpenAI-compatible servers on the host. The cloud configuration,
  `docker/litellm/config.bedrock.example.yaml`, is an untested example that nothing mounts.
- **The app starts only after verification.** `models.verify` reads the Gateway's readiness
  endpoint (version present, database connected) and lists the models the key can see; every
  configured alias must be present exactly. A missing URL or key refuses startup in every
  environment, including development.

## Alternatives declined

- **Keep the internal alias router.** It works, but it is a private reimplementation of what a
  gateway does (aliases, budgets, key scoping, provider adapters) and it keeps provider credentials
  and model ids inside the service.
- **Call providers directly.** One SDK per provider in the app, credentials in the app, and no
  single place to enforce which models and routes are allowed.
- **LiteLLM in process (its SDK or its `Router`).** The same provider adapters without a separate
  service, but the credentials and model ids move back into the app, and there is no shared key,
  budget or spend log across processes. It removes the boundary this decision exists to create.
- **Discover the model catalog from the Gateway at startup.** It would keep per-call model lookups
  in the service, but the catalog it rebuilds is the one being deleted, and it depends on
  `/model/info`, which the service's scoped key cannot read (403, checked on 2026-12-14).
- **A different gateway.** LiteLLM was chosen because it covers local OpenAI-compatible servers and
  cloud providers behind one API, with virtual keys and budgets. This is a judgment about fit, not a
  comparison that was run; the seam is one client and one URL, so replacing the Gateway later is a
  contained change.
- **PydanticAI or another SDK layer.** Parked. It would add a second abstraction between the
  harness and the model without removing the need for a gateway.

## Consequences

- **Embedding identity covers the whole spec.** The identity stored with every chunk and compared at
  search is the alias plus the dimensions plus a hash of the document prefix and a hash of the query
  prefix. Changing any of them makes stored chunks stale: search answers "insufficient context" and logs the
  `retrieval_stale_embeddings` mode until documents are re-ingested. This is deliberate. The
  alternative is silently comparing vectors from different spaces. A model swapped behind an
  unchanged alias and spec is not visible to the service (see the residuals); the repository config
  has a test that pins the `embed` alias so it is not repointed in place. Add a new alias and
  re-ingest instead.
- **The image pin needs a human.** The pin goes stale. There is no automation: when bumping, resolve
  the new digest, verify its signature, and re-read LiteLLM's published security advisories so the
  version is at or above every patched floor. The pin comment in `docker-compose.yml` records what
  was resolved and when.
- **Ambient tracing is refused at startup.** With `LANGSMITH_TRACING` (or one of the other
  LangChain tracing variables) set, LangChain would send every model call's prompt, which here
  contains tenant documents, to a third party. The service refuses to start when one of those
  variables has an enabling value, and forces tracing off for the process.
- **The import allowlist is a tripwire, not a proof.** Tests scan `src/` and fail when new code
  imports a provider SDK, a network client outside the allowed modules, a provider hostname, or a
  new dependency, and an import-linter contract mirrors the SDK rule. A contributor who reaches for
  a second path by accident fails a named test. Someone who edits the gate files, assembles an
  import or a URL at runtime, or ships a compromised dependency is not stopped by it. The physical
  guarantees carry the real weight: no provider credentials exist in the app container, only the
  `gateway` service mounts them, and the app's key is scoped.
- **Failures are classified.** The client maps upstream failures to the kinds `server`, `throttled`,
  `timeout`, `rejected`, `malformed`, `unknown` and `unreachable`, makes at most `MODEL_MAX_ATTEMPTS`
  attempts per call (one retry layer: the Gateway does not retry), and surfaces every failure as one
  `502` error code with the kind in the logs. Classification uses status codes, not message text.
- **One trace id.** Each model call carries the request's trace id in the `x-litellm-trace-id`
  header, equal to the id stored with the trace. Resume and replay check the stored alias against
  the current allowed set, so a stored thread cannot reach an alias the policy no longer allows.
- **TLS.** Compose runs the Gateway over plain `http` on a private network. The settings refuse plain `http`
  to anything but a loopback address or a single-label host name, in every environment. The preflight check uses
  httpx with the certifi bundle; the SDK calls use the operating system trust store. A deployment
  with a private CA must configure both.
- **One app replica.** The Gateway adds no scale: per-thread locks are still per process.

## Residuals

Not mitigated, or only partly:

- **The Gateway holds every provider credential.** It is the highest-value target in the stack. The
  app and bootstrap containers hold none, but anyone who controls the Gateway controls them all.
- **A body `api_key` is accepted** by this Gateway version when a request carries one. Body
  `api_base`, `base_url`, `user_config` and `model_list` are rejected with 401. The service never
  sends any of these fields (a request-shape test pins that), so this only matters to an attacker
  who already controls the app's requests.
- **An embeddings call sent to a chat alias is not blocked by the Gateway.** It reaches the upstream.
  The reverse (a chat call to an embedding alias) is a 400. The service's own alias policy, which
  sends embedding calls only to the configured embedding alias, is the guard.
- **Out-of-band repointing.** The frozen-alias test covers the repository config only. Someone who
  edits a deployed Gateway config so `embed` points at another model is not detected.
- **An unauthenticated OpenAI-compatible server** reachable from the app container would not need a
  credential. Only network policy closes that, and the Compose network does not.
- **No FIPS claim** for any of this (see ADR 0003).

## Verified live, 2026-12-08

A Gateway (LiteLLM v1.112.3, the pinned digest) was booted with no upstream models and exercised:

- readiness reported healthy with the database connected and the version in the body;
- 265 Gateway migrations applied under `read_only`, `cap_drop: ALL`, `no-new-privileges` and a
  non-root user;
- bootstrap registered the scoped keys and was idempotent on a second run;
- the scoped key was refused on admin routes, on unlisted routes and for raw (non-alias) model names;
- a chat call to an embedding alias returned 400;
- body `api_base` and `user_config` were refused with 401;
- no secret appeared in `docker compose config`, `docker inspect` or the logs.

These checks need no upstream model and are repeatable with `pytest -m gateway`. The recorded
statuses are in `tests/fixtures/gateway/observed.json`.

## Manual upstream checklist

Only a run with real models can prove these. Items 1 to 5 and 8 were run on 2026-12-14 against
the local profile: Gateway v1.112.3 (the pinned digest), `Qwen3.8-27B-NVFP4` on vLLM for `fast` and
`smart`, BGE-M3 (`bge-m3`) for `embed`, reached from the Gateway container through a tunnel bound to
the Docker bridge address. The run ingested one document and asked one question, plain and
streamed, through the app with the scoped service key.

1. **Passed.** `fast` and `smart` both answer; the served name is `Qwen3.8-27B-NVFP4`, as the
   config says. The RAG answer was correct, cited the ingested document and verified its citation.
2. **Passed.** `embed` returns 1024-wide vectors, served as `bge-m3`.
3. **Rejected.** The Gateway refuses a `dimensions` parameter for this model with a 400
   (`UnsupportedParamsError`) before it reaches the upstream. With this profile,
   `EMBEDDING_DIMENSIONS` must stay unset (the default), which sends no `dimensions` at all.
4. **Passed.** The stream is SSE: `token` events carrying `{"text": ...}`, then one `final` event
   with the full response. The Gateway's spend log records `session_id` equal to the `trace_id` the
   service returned, for both the chat and the embedding call of each query; an ingest job's
   embedding calls carry the job id.
5. **Passed.** A key over its budget gets HTTP **422** with error `type` `budget_exceeded`. The
   client classifies any 4xx other than 408 and 429 as rejected, so it is not retried.
6. **Not run.** `LITELLM_OFFLINE_MODE` is set; proving no egress needs a capture of the container's
   traffic.
7. Image signature, keyless. **Not run** (`cosign` was not installed on the test machine).

   ```bash
   cosign verify \
     --certificate-identity https://github.com/BerriAI/project-releaser/.github/workflows/release.yml@refs/heads/main \
     --certificate-oidc-issuer https://token.actions.githubusercontent.com \
     'ghcr.io/berriai/litellm@sha256:316c6ca078b508527a05db43293262aef49b13b1e018259c7628bfc9f5c25799'
   ```

8. **Passed.** The Gateway container reaches the inference servers through `host.docker.internal`
   on ports bound to the Docker bridge address; a server published only on the host's `127.0.0.1`
   is not reachable (see [Running it](../RUNNING.md)). The Gateway also ran for days under its read-only root
   posture and served these calls.
