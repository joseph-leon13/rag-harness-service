# Security notes

What is enforced, and where. What is not covered is in [Known gaps](KNOWN-GAPS.md).

- Retrieval filters by tenant and by the caller's readable classifications **before** ranking.
- Retrieved text is redacted (card numbers pass a Luhn check; email and SSN) and wrapped in an
  explicit untrusted-data block in the prompt. Every `[doc_id]` the model cites is checked
  against the retrieved ids; the response reports `citations_verified` and the unknown ones.
  A `[1]`-style reference counts as unknown. That is conservative and deliberate.
- Re-ingesting an existing (tenant, `doc_id`) is guarded, both as a fast pre-check at submit and
  atomically under the repository lock: a caller who cannot read the existing document gets `409`
  (`doc_id is not available`, nothing about its classification); a caller who can read it may not
  lower its classification unless they hold the admin role (`403 DECLASSIFICATION_FORBIDDEN`).
  The default `doc_id` hashes tenant, user and the bytes, so the same user uploading identical
  bytes under a lower label is caught by the same rule. Identical bytes from another user get
  another id and are a separate document, so they are not caught.
- Documents have an owner (the first uploader). Replace, delete and reclassify are allowed for
  the owner or an admin; anyone else gets `403 DOCUMENT_OWNER_REQUIRED`. Reads stay governed by
  the visibility policy (classification plus the department, region and tag attributes), which
  lives only on the document row so a change applies to search immediately.
- Feedback is verified against the caller's own traces. A corrected answer is stored as
  `pending_review` and reaches the eval set only when an admin approves it (the review is a
  single compare-and-set, so it can be resolved once); the approval and the eval example are one
  transaction.
- Eval runs force HITL off and use a fresh `eval-<uuid>` thread per sample.
- The model path is one seam (`gateway/client.py`) against one Gateway URL with one scoped key;
  the environment cannot redirect it (a hostile-environment test pins that). Static gates fail the
  build when new code imports a provider SDK or a network client outside the allowed modules, names
  a provider hostname, or adds a provider dependency. That is a tripwire against accidents, not a
  proof: it does not stop someone who edits the gates or builds an import at runtime. What carries
  the weight is physical: the app container holds no provider credential.
- The Gateway holds every provider credential, so it is the highest-value target in the stack. Its
  published port is loopback-only, its admin UI and docs routes are off, and the app's key cannot
  call admin routes.
- The Postgres checkpointer uses a strict msgpack serializer, and the image also sets
  `LANGGRAPH_STRICT_MSGPACK=true`. Graph state is kept to safe types so strict mode is safe.
