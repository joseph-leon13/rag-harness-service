# ADR 0005: One transaction per document write, at-least-once ingest

Status: accepted (2026-12-21)

## Context

One upload touches many rows: a job, the stored bytes, a document and its chunks, parents, terms and
identifiers. A conversation adds checkpoints, a trace and an episode. A process can stop between any
two writes, and two writers can reach one document at once. This records what is guaranteed, what is
not, and why.

## Decision

**A document write is one transaction.** An upsert writes the document row, removes the old chunks
and parents, and inserts the new parents, chunks, terms and identifiers before one commit. A delete
and a reclassification are one transaction each. A process killed during an upsert leaves the
previous version, or nothing for a first upload, and its locks go when the server ends the
transaction.

**Writers of one document take one advisory lock first.** It is keyed on tenant and document id and
lasts until commit. The lock is taken before the existing row is read, so the ownership check sees
what the previous writer committed. A row lock cannot do this for a document that does not exist
yet: without the advisory lock, two first uploads are both told the id is free and the second
overwrites the first. The rows themselves would still be whole, because the unique index orders the
two writers.

**The isolation level is read committed.** The code does not set it; it is the Postgres default, and
a test reads it from a live transaction. It is enough for writes because of the lock: the read that
follows the lock gets a fresh snapshot. It depends on that. At repeatable read the snapshot is taken
before the lock is granted, the check sees old data, and the write fails with a serialization error.
A deployment must not raise `default_transaction_isolation` for the application role.

**A single search statement sees one version. A whole retrieval does not.** Each search leg, the
parent-text lookup and the stale counts are separate transactions. A replacement that commits between
them can produce one result that mixes two versions:

- the dense and keyword legs return chunks of different versions, and fusion merges them by chunk id;
- a row found in the old version is shown with the parent text of the new one;
- that new text carries the old row's classification label. The parent lookup still filters by the
  caller's visibility, so the caller may read it, but the classification recorded for the answer can
  be too low.

This is accepted for now and pinned by tests that are expected to fail.

**Ingest is at least once, up to the document commit.** The steps are separate transactions, in
this order:

1. create the job row;
2. store the upload bytes;
3. mark the job running;
4. parse, chunk and embed, with no transaction open;
5. upsert the document and mark the job completed;
6. delete the upload.

A job whose lease lapses is claimed again and re-run from the stored bytes, a limited number of
times. A job with no stored bytes is failed, and so is one out of attempts. Both apply only to a job
that stored nothing.

**The document write completes its job in the same transaction.** After the ownership check and the
document rows, an update marks the job completed, only while it is queued or running. If it matches
no row, the job has already finished and the whole transaction rolls back. So a committed document is
never written again by its job: not after a crash, not by a retry whose commit reply was lost, and
not by a second worker that claimed the job when a lease lapsed. A finished job also never changes
status, so a late "running" write cannot reopen it. When a run is refused this way, or when a write
fails, the job is read before anything is reported: a completed job is never reported failed. The
sweep deletes the upload of a finished job if the process stopped before step 6.

The job row is locked last, by that update, and held only until the commit. No deadlock can follow:
the other writers of job rows (heartbeat, claim, sweep, status writes) never take a document lock, so
nothing that holds a job row can be waiting for what this transaction holds. Claim skips locked rows.
A heartbeat or sweep that reaches the row waits for the commit, then sees the new status.

Embedding calls cannot join the transaction. They are calls to another service that cannot be rolled
back, and holding a connection and the document lock across them would block other writers, whose
wait counts against the statement timeout. So a re-run pays for the embeddings again.

**Checkpoints and application tables are not atomic with each other.** The checkpointer has its own
connection pool. One checkpoint write stores its values and its row together. The trace, and then the
episode, are saved after the graph has returned, each in its own transaction. If either
fails, the answer and its source list stay in the conversation, but the caller gets an error. If the
trace was not saved there is nothing to attach feedback to or to review; if only the episode failed,
the trace exists but the caller never receives its id. The sources still gate the thread, because they are in the
checkpoint (ADR 0004).

## How it is enforced

Tests in `tests/pg/`, on real Postgres:

- a separate process is killed with SIGKILL inside an open upsert, on a first upload and on a
  replacement, before and after the keyword rows;
- two writers are interleaved by holding the first before commit and waiting until the server shows
  the second blocked;
- a process stops after the document commit; recovery runs after the document was deleted, replaced
  or reclassified, after the submitter's authorization expired, or with no recovery attempts left;
- a slow worker and a second one meet on one job, and the heartbeat, claim and sweep run while the
  write is open;
- the reply to the commit is lost.

The repository contract (an upsert with a job, and finished jobs keeping their status) runs on both
backends. The first three groups have mutants that must be caught: no transaction, no lock, repeatable
read, or a job completed in a second transaction.

## Alternatives declined

None of these was built.

- **Serializable isolation.** It would replace a lock with aborts that every writer must retry. It
  also does not help retrieval, which spans several transactions.
- **One transaction for all of retrieval.** It would fix the mixed versions, at repeatable read. It
  means passing one connection through every repository call of the pipeline. This is the likely fix
  if mixed results matter.
- **Outbox.** It makes "change a row and publish a message" atomic. The job row is already the queue
  and the database is the only store written, so there is nothing to publish.
- **An exactly-once queue.** Delivery can be deduplicated, but the embedding call and the commit still
  cannot be one step. Idempotent handling is needed either way.
- **Saving the trace in the checkpoint transaction.** The saver owns its connection and its
  statements. Joining them would mean wrapping or forking the library's internals.

## Known limits

- An upload that was accepted but has not committed yet still applies when it finishes, even after a
  later delete, reclassification or newer upload of the same document. It can bring a deleted
  document back, and a pending admin upload can lower a classification that was set after it was
  submitted.
- So uploads of one document apply in the order they finish, not the order they were submitted.
- A worker whose heartbeats stop for longer than the lease can run alongside the one that claimed its
  job. Only the first to commit writes; the other pays for its embeddings and writes nothing.
- Turns of one conversation are serialized within one process only.
