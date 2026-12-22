# rag-harness-service

[![CI](https://github.com/joseph-leon13/rag-harness-service/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/joseph-leon13/rag-harness-service/actions/workflows/ci.yml)

**Permission-aware retrieval, built carefully and measured honestly.** People ask questions about
documents and get cited answers from the ones they may read. A document they may not read never
influences a score, a citation, a count or an error message.

It is a portfolio project, not a product or a hosted service: FastAPI in front, a LangGraph harness
behind it, Postgres with pgvector for storage, and one LiteLLM Gateway for every model call.

## Try it without any accounts

With Docker (Compose v2.24.4 or newer) and [uv](https://docs.astral.sh/uv/); no API key or GPU:

```bash
uv run python scripts/demo.py          # build, start, ingest, ask as two users
uv run python scripts/demo.py --down   # remove the demo's containers and volumes
```

**The models are fake.** A deterministic stand-in behind the real Gateway quotes whatever passages
were retrieved, so this shows the plumbing and the permissions, not answer quality. One user gets
the restricted documents in the answer and citations; for the other they leave no trace, and
fetching one returns the same `404` as a missing document. The demo is a separate Compose project
(`rag-harness-demo`, app on `127.0.0.1:58100`) that shares only the `secrets/` directory with your
normal stack.

To use real models, or to run the app without Docker, see [Running it](docs/RUNNING.md).

## How it works

```mermaid
flowchart LR
    C[Client] -->|bearer token| API[FastAPI /api/v1]
    API --> H[LangGraph harness]
    API --> I[Ingest jobs]
    H --> R[Retrieval pipeline]
    H --> M[LiteLLM Gateway]
    R --> M
    I --> M
    R --> DB[(Postgres + pgvector<br/>row-level security)]
    I --> DB
    M --> B[Local, cloud or fake models]
    API -.->|traces, metrics| O[OpenTelemetry collector]
    M -.-> O
```

### One question

```mermaid
sequenceDiagram
    participant U as User
    participant A as API
    participant H as Harness
    participant D as Postgres
    participant G as Gateway
    U->>A: POST /rag/query (token)
    A->>A: identity and permissions from the token
    A->>H: question + identity
    H->>G: embed the redacted question
    H->>D: dense search and keyword search
    D-->>H: only rows this user may read
    H->>H: fuse the two rankings
    alt best similarity below the threshold
        H-->>U: awaiting_approval (the user approves, edits or declines)
    else
        H->>G: question + passages, marked as untrusted data
        G-->>H: answer
        H->>H: check every citation against the passages
        H-->>U: answered, with citations
    end
```

### One document

```mermaid
flowchart LR
    U[Upload] --> J[Store job + bytes] --> A[202 with job id]
    J --> P[Parse, chunk, embed]
    P --> T[One transaction:<br/>document, chunks, keyword rows,<br/>job completed]
    T --> X[Delete upload]
    P -.->|transient failure| P
    J -.->|process died, lease expired| R[Another worker<br/>claims the job] -.-> P
```

A document write is all or nothing, and it completes its job in the same transaction. A crash
therefore never leaves half a document, and a job whose document was committed never runs again, so
it cannot undo a later delete or a stricter classification
([ADR 0005](docs/adr/0005-transactions-isolation-and-at-least-once-ingest.md)).

### Permissions

```mermaid
flowchart TB
    T[Verified token:<br/>tenant, clearance, roles, attributes] --> S[One visibility rule,<br/>compiled from the policy file]
    S --> D[Dense search]
    S --> K[Keyword search]
    S --> P[Parent text]
    S --> G[Document reads and counts]
    S --> C[Conversation sources,<br/>checked again every turn]
    D & K & P & G --> R[(Postgres: row-level security<br/>refuses other tenants)]
```

- **Filter first, then rank.** The rule runs inside each query, so a hidden document never reaches a
  score, a count or a citation.
- **The database backs it up.** Every access sets the tenant for row-level security, so another
  tenant's rows stay hidden even if application code is wrong.
- **Hidden looks the same as missing.** A document you may not read, someone else's conversation and
  another tenant's job return the same `404` as one that does not exist; a test enumerates every
  operation that takes an id. The two exceptions are under [Known gaps](#known-gaps).
- **Old answers lose access too.** If you can no longer read a source of a conversation, continuing
  it answers `409 THREAD_STALE`.

The design, how it is tested and what was declined:
[ADR 0004](docs/adr/0004-one-compiled-visibility-predicate.md).

### Models

```mermaid
flowchart LR
    A[App<br/>key limited to 3 aliases,<br/>3 routes and a budget] -->|fast, smart, embed| G[LiteLLM Gateway<br/>model ids, provider credentials]
    G --> L[Local models<br/>default profile]
    G -.-> C[Cloud models<br/>example, untested]
    G --> F[Fake models<br/>demo and CI]
```

The service knows aliases, never model names or provider credentials. Changing the model is a
Gateway configuration change; a test checks that no code has to change
([ADR 0002](docs/adr/0002-litellm-gateway-is-the-only-model-path.md)).

## Results

Search quality before and after adding keyword search, measured with `rag-eval` on the service's own
retrieval. **These are development figures**: the embeddings came from a local model
(`openai/bge-m3`), and no cloud model has been measured.

| Dataset (test split) | Queries | Dense only | Keyword only (BM25) | Hybrid (RRF) | Hybrid minus dense, 95% CI |
| --- | --- | --- | --- | --- | --- |
| SciFact, nDCG@10 | 300 | 0.644 | 0.665 | **0.715** | +0.071 [+0.042, +0.101] |
| SciFact, Recall@10 | 300 | 0.771 | 0.788 | **0.837** | +0.066 [+0.035, +0.102] |
| NFCorpus, nDCG@10 | 323 | 0.300 | 0.316 | **0.346** | +0.046 [+0.033, +0.059] |
| NFCorpus, Recall@10 | 323 | 0.148 | 0.151 | **0.169** | +0.021 [+0.008, +0.033] |
| FiQA, nDCG@10 | 648 | **0.402** | 0.234 | 0.377 | -0.025 [-0.038, -0.012] |
| FiQA, Recall@10 | 648 | 0.462 | 0.293 | **0.468** | +0.006 [-0.011, +0.022] |
| Synthetic multi-tenant, nDCG@10 | 24 of 54 | 0.920 | 0.985 | **0.985** | +0.065 [+0.008, +0.129] |

SciFact is scientific claims, NFCorpus medical, FiQA finance. The synthetic row scores the 24
questions that have an answer the asker may see; the other 30 must be refused. Hidden-document
leaks and permission violations were zero in every run.

- **The decision rule came first.** The conditions for adopting hybrid search were committed before
  any hybrid run, and tuning used SciFact's training split only.
- **Hybrid does not win everywhere.** NFCorpus and FiQA were run later, with the same settings and
  the pass criteria committed first. Hybrid helped on NFCorpus and **failed the rule on FiQA**,
  where keyword search alone is weak and pulls right answers down the list. It stays the default
  because it won on two of three, but measure your own documents:
  `RETRIEVAL_LEXICAL_ENABLED=false` turns it off.
- **Some questions got worse even where it won.** On SciFact, hybrid lowered nDCG@10 on 37 of 300
  questions and raised it on 75.
- **The synthetic set is small** and near its ceiling.
- **Permission filtering cost nothing measurable** in quality or speed
  ([details and limits](benchmarks/baselines/README.md#before-and-after-permission-filtering-2026-12-21)).

CI re-runs two small frozen benchmarks on every push and fails if a metric moves or a hidden
document leaks. How the numbers were made, and how to make your own:
[Evaluation](docs/EVALUATION.md).

## Decisions

| ADR | Decision |
| --- | --- |
| [0001](docs/adr/0001-alembic-and-sqlalchemy-core.md) | Alembic with hand-written, forward-only revisions owns the schema; queries stay in plain SQL |
| [0002](docs/adr/0002-litellm-gateway-is-the-only-model-path.md) | The LiteLLM Gateway is the only way to reach a model |
| [0003](docs/adr/0003-fips-and-govcloud-not-configured-here.md) | No FIPS or GovCloud claim is made |
| [0004](docs/adr/0004-one-compiled-visibility-predicate.md) | One compiled rule decides visibility everywhere |
| [0005](docs/adr/0005-transactions-isolation-and-at-least-once-ingest.md) | One transaction per document write; ingest is at least once |

### SOLID: where it was applied, and where it was not

- **Dependency inversion** carries the most weight. Services depend on repository interfaces, a
  model provider and an identity provider; one container builds the real ones.
- **Substitution is tested, not assumed.** The in-memory and Postgres repositories run the same
  contract tests, down to matching keyword scores.
- **Open for extension** where change was expected: visibility rules, roles and domain vocabulary are
  data files, and retrieval stages sit behind small interfaces.
- **Interface segregation was not applied to storage.** `VectorRepository` has 15 methods covering
  writes, search and counts. With two implementations and few callers a split was not
  worth it yet; separating reads from writes would be the first step.
- **Single responsibility is stretched** in the ingest service (job lifecycle, retry and permission
  checks) and in the in-memory repositories, which share one large file.

## Known gaps

The ones that matter most; the [full list](docs/KNOWN-GAPS.md) is longer.

- **Two answers reveal that something exists.** An explicit document id already taken by a document
  you cannot read answers `409`, and any user of a tenant who holds a job id can read its status.
- **A pending upload applies when it finishes**, even if the document was deleted or restricted
  after it was submitted.
- **A search that overlaps a document replacement** can combine text from the old and new versions.
- **One app replica.** Conversation locks are per process.
- **Exact vector search.** There is no approximate index, so very large tenants will be slow.
- **Hybrid search lowers ranking quality on some content** (FiQA, above), and nothing detects that
  for you.
- **No cloud model has been run.**
- **Development-grade sign-in.** Tokens are HS256; there is no OIDC provider and no rate limiting.

## Reference

| Document | What is in it |
| --- | --- |
| [Running it](docs/RUNNING.md) | Local and Docker setup, tokens, migrations, secrets, the Gateway, recovery, CI |
| [API](docs/API.md) | Routes, write rules, conversations and streaming |
| [Configuration](docs/CONFIGURATION.md) | Every setting, runtime flags, calibrating the review threshold |
| [Security](docs/SECURITY.md) | What is enforced, and where |
| [Telemetry](docs/TELEMETRY.md) | Traces, metrics, and how content is kept out of them |
| [Evaluation](docs/EVALUATION.md) | Results in detail, `rag-eval`, answer scoring |
| [Known gaps](docs/KNOWN-GAPS.md) | Everything known to be missing or limited |

## License

MIT. See [LICENSE](LICENSE).
