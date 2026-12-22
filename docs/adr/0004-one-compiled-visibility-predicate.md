# ADR 0004: One compiled visibility predicate, one provenance check

Status: accepted (2026-12-16)

## Context

The service decided "may this caller read this document?" with a clearance comparison written by
hand in about a dozen places: SQL statements, in-memory loops, the pipeline's verify stage and the
document endpoints. Adding department, region and tags by editing every copy would work once and
drift at the next change.

Filtering search results was also not enough. A document the caller cannot read could still show
itself in other ways:

- a stored conversation kept text from a document that was later deleted or reclassified;
- the review queue judged a conversation by its last turn only;
- a hidden document and a missing one produced different error bodies;
- a tenant's admin could switch feature flags for every tenant.

## Decision

**What you may do and what you may see are separate questions.** Roles grant actions. Clearance and
attributes decide visibility. A role never widens what its holder can read, including `admin`.

**The policy is a small declarative file, loaded and checked at startup.** It has a role table and
three kinds of rule: a classification ceiling, an attribute scope (department, region) and a tag
gate. All rules must pass. There is no OR, deny rule, override or per-document list. A malformed
policy stops the service from starting.

**Each request compiles the policy into one predicate.** `PolicyEngine.scope_for(identity)` returns a
`VisibilityScope`. The same compiled tree produces the in-memory check and the SQL condition, so
the two backends evaluate one rule definition. The SQL text depends only on the policy; the
caller's values are always parameters, and column names come from a fixed list in the code.

**The filter runs before anything is ranked or counted.** Every document read made for a caller
takes a scope. On
Postgres those reads live in one module, and the condition sits inside each statement. BM25's
corpus size, average length and term frequencies come from visible rows only, because a statistic
that counts hidden documents reveals them through the scores of visible ones.

**Attributes live on the document row only.** Chunks and postings do not copy them, so
a change applies to search at once.

**Stored state carries no authority.** A conversation continues only if the caller can read, now,
every document it was built from in any turn. The list of those documents is stored in the same
checkpoint write as the answer, so an answer cannot be kept without its sources. Otherwise query,
stream, resume and rewind all answer `409 THREAD_STALE` with one fixed body. Only `SourceAuthority` creates the grant the graph runners
require. The review queue uses the same check against the reviewer's current visibility.

**Hidden looks exactly like missing.** One function builds every not-found answer, and a test compares
the two responses byte for byte.

**Platform actions are separate from tenant roles.** Feature flags apply to every tenant, so only
`platform_admin` may change them, and the policy loader refuses to give a platform action to a
tenant role.

## How it is enforced

- **Parity tests** compare the Python predicate, the SQL predicate and an independent third
  implementation over the same documents and callers.
- **Twin-world tests** run one caller against two corpora, one with extra hidden documents, and
  require the same output. On the in-memory backend that covers scores, prompts sent to the model,
  answers, approvals, conversations and the review queue. On Postgres it covers retrieval, with
  scores compared to a relative tolerance of 1e-12.
- **Source gates** fail the build on the usual ways to bypass this: a Postgres repository that reads
  a protected table outside the scoped module, a hand-built not-found answer, a graph run without a
  grant, or a role check through the old helpers. They match known patterns, so they are
  tripwires against accidents, not proof. SQL written outside the repository package, for example,
  is not scanned.

## Alternatives declined

The engines below were compared from their documentation. None was built or benchmarked here.

- **OpenFGA.** `Check` decides one object at a time. `ListObjects` returns a list of ids with a
  configurable cap and deadline, which would have to be joined back into every ranking query.
- **Cedar.** Its partial evaluation is marked experimental and yields residual policies, not SQL, so
  a translator to SQL would still have to be written and tested here.
- **Open Policy Agent.** It can turn a policy into a SQL filter, so "it cannot push filters down" is
  not the reason. It adds a second policy language and a separate process, and the in-memory
  backend would still need a matching implementation.
- **Attribute rules in row-level security.** The database would then hold a second copy of the policy,
  fed by per-transaction settings. Row-level security keeps the job it does well here: tenant
  isolation, as a second barrier under the application's filter.
- **Filtering after the search.** Simpler, but hidden documents use up the result limit and shift
  the ranking statistics, so their existence leaks.
- **User attributes in a table owned by this service.** Changes would apply on the next request, but
  it needs an admin API, an audit trail and a cache, and a stale cache is another form of stale
  authority. Attributes come from the signed token, as clearance already does.
- **Dropping unreadable history from a conversation.** The conversation would continue, but its answers
  would change with no explanation. Refusing is explicit.

## Consequences

- Changing a rule over the existing attributes means editing the policy file. Adding an attribute
  means a migration, the policy schema, the column lists in the repositories and the parity test.
  The visibility condition itself is never written by hand.
- Filtering has a cost on every read. The benchmark comparison is in the
  [baselines README](../../benchmarks/baselines/README.md).
- A caller may write only what it can read. Making an existing document visible to more people needs
  its own action (`document.widen`).

## Residuals

Accepted for this version:

- An explicit `doc_id` already taken by a document the caller cannot read answers `409`, which
  reveals that the id is used.
  Making ids unique per owner would fix it but changes what `doc_id` means in the API. The default
  id includes the user and does not have the problem.
- Response time is not constant, so timing is not covered by the "hidden looks like missing" claim.
- Visibility is checked at the start of a turn and during retrieval. A document hidden while an
  answer is being written can still appear in that answer; the next turn is refused.
- A turn answered before source lists were stored in the checkpoint, and whose trace was also lost,
  is not tracked. After a later turn, hiding its source no longer refuses the conversation.
- A change to a caller's attributes applies when a new token is issued.
- The database enforces the tenant only. A query that bypassed the scoped module would not be caught
  by row-level security on department, region or tags.
- Conversation text stays in stored checkpoints after a source is deleted. It is no longer served,
  but it is not erased.
- Feature flags are global. There are no per-tenant overrides.
- Job status is visible to anyone in the tenant who holds the job id and the right action.
