# ADR 0001: Alembic and SQLAlchemy Core for the schema

Status: accepted (2026-12-06)

## Context

The schema was built by a small numbered-SQL runner with its own ledger table and checksums. It
worked, but it was a second, private way to do what Alembic already does, and the project expects to
grow many more tables (retrieval postings, permissions, jobs). The runtime queries are different:
they are set-based and database-specific (exact vector search, advisory-lock guards, a security-definer
sweep function, per-transaction tenant settings), and every one runs inside `tenant_tx`, which sets
the tenant for row-level security.

## Decision

- **Alembic owns schema changes.** Revisions are hand-written, frozen once released, and forward-only
  (a downgrade raises). Row-level security, policies, functions and grants are raw SQL inside
  revisions, because autogenerate cannot see them.
- **SQLAlchemy Core describes the schema** (`migrations/schema.py`) so tooling can compare it with
  the database. There is **no ORM**. The repositories keep using psycopg directly.
- **One chokepoint for schema changes.** `rag-migrate` is the only entry point. It takes an advisory
  lock, applies revisions one transaction each, then sets up the LangGraph checkpointer tables. The
  app never migrates and its database role cannot create objects.
- **Gates make drift fail the build.** A committed catalog snapshot pins what revisions 0001 and
  0002 build. Alembic's own check, a structural diff of the declared schema against the migrated
  one, an RLS gate derived from the declared schema, revision-file rules, a scan for DDL outside
  `migrations/`, and two import-linter contracts (SQLAlchemy and Alembic stay inside `migrations/`;
  the app reaches only `migrations.versioning`).
- **Databases built by the earlier runner are adopted once**, after verification, by an isolated,
  removable module. Verification at runtime checks the ledger, relation names and the sweep function
  signature, not columns or grants; the full comparison runs in tests.

## Alternatives declined

- **Full ORM.** It would put a session with its own identity map and lazy loading between the code and
  the tenant-scoped transaction, which is the highest-risk place for an isolation bug, and it would
  mean rewriting working, mutation-tested repositories for no behavior change. It can be revisited
  for ordinary resource tables if the project grows them.
- **Keep the custom runner.** Lowest effort, but it is a private reimplementation with its own bugs
  to maintain.
- **Autogenerate revisions.** It cannot express RLS, policies, functions or grants, and it renders
  third-party column types that the revision import rules forbid.

## Consequences

- Migrations are forward-only; recovery is a new revision, or a restore from backup.
- Frozen revisions: editing a released one fails the frozen-hash test. A new revision's hash is added
  when it is released.
- A lexical DDL scan is a tripwire, not a proof (built-up strings can slip past it). The real guard is
  the test that the app role cannot change the schema.
- Grants or function bodies added in future revisions are not covered by an automatic gate; they need
  hand review.
- A blocking advisory lock deadlocked two first-run migrators against the checkpointer's concurrent
  index builds, so the lock is taken by polling, with a periodic warning while waiting.
