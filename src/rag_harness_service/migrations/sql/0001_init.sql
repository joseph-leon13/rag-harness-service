-- 0001_init: Phase 2 schema. Applied by rag-migrate as the schema OWNER role, one transaction.
-- Never edit once applied anywhere; add 0002_*.sql (the runner refuses a changed checksum).
DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector') THEN
    RAISE EXCEPTION 'extension "vector" missing: a superuser must CREATE EXTENSION vector here';
  END IF;
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rag_runtime') THEN
    RAISE EXCEPTION 'role "rag_runtime" missing: create it in the database bootstrap';
  END IF;
END $$;

CREATE SCHEMA IF NOT EXISTS langgraph;
GRANT USAGE ON SCHEMA rag, langgraph TO rag_runtime;

CREATE TABLE rag.documents (
  tenant_id text NOT NULL,
  doc_id text NOT NULL,
  owner_user_id text NOT NULL,
  classification text NOT NULL
    CHECK (classification IN ('public','internal','confidential','restricted')),
  source_name text NOT NULL,
  embedding_model text NOT NULL CHECK (embedding_model <> ''),
  embedding_dim integer NOT NULL CHECK (embedding_dim BETWEEN 1 AND 16000),
  chunk_count integer NOT NULL CHECK (chunk_count >= 1),
  created_at timestamptz NOT NULL,
  updated_at timestamptz NOT NULL,
  PRIMARY KEY (tenant_id, doc_id)
);

-- Untyped vector: the dimension is per row (enforced by the CHECK). Classification lives ONLY on
-- documents; embedding model/dim are immutable per document version, so denormalising them is safe.
CREATE TABLE rag.chunks (
  tenant_id text NOT NULL,
  doc_id text NOT NULL,
  chunk_id text COLLATE "C" NOT NULL,          -- tie-break order must equal Python str order
  text text NOT NULL,
  embedding vector NOT NULL,
  embedding_model text NOT NULL,
  embedding_dim integer NOT NULL,
  metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
  PRIMARY KEY (tenant_id, doc_id, chunk_id),
  FOREIGN KEY (tenant_id, doc_id) REFERENCES rag.documents (tenant_id, doc_id) ON DELETE CASCADE,
  CHECK (vector_dims(embedding) = embedding_dim)
);
CREATE INDEX chunks_search_idx ON rag.chunks (tenant_id, embedding_model, embedding_dim);
-- NO hnsw/ivfflat index: search is exact (filter-before-rank). A gate test enforces this.

CREATE TABLE rag.ingest_jobs (
  tenant_id text NOT NULL,
  job_id text NOT NULL,
  user_id text NOT NULL,
  doc_id text NOT NULL,
  source_name text NOT NULL,
  classification text NOT NULL
    CHECK (classification IN ('public','internal','confidential','restricted')),
  status text NOT NULL CHECK (status IN ('queued','running','failed','completed')),
  error text,
  chunk_count integer,
  created_at timestamptz NOT NULL,
  updated_at timestamptz NOT NULL,
  lease_at timestamptz NOT NULL DEFAULT now(),   -- DB clock only
  PRIMARY KEY (tenant_id, job_id)
);
CREATE INDEX ingest_jobs_active_idx ON rag.ingest_jobs (tenant_id) WHERE status IN ('queued','running');
CREATE INDEX ingest_jobs_lease_idx ON rag.ingest_jobs (lease_at) WHERE status IN ('queued','running');

CREATE TABLE rag.traces (
  tenant_id text NOT NULL,
  trace_id text COLLATE "C" NOT NULL,
  user_id text NOT NULL,
  thread_id text NOT NULL,
  question text NOT NULL,
  effective_question text NOT NULL,
  retrieved_doc_ids text[] NOT NULL,
  retrieved_chunk_ids text[] NOT NULL,
  answer text NOT NULL,
  model_alias text NOT NULL,
  model_id text,
  prompt_version text NOT NULL,
  skill_name text,
  skill_version text,
  execution_modes text[] NOT NULL,
  citations_verified boolean NOT NULL,
  unknown_citations text[] NOT NULL,
  origin text NOT NULL CHECK (origin IN ('api','eval')),
  max_classification text
    CHECK (max_classification IN ('public','internal','confidential','restricted')),
  created_at timestamptz NOT NULL,
  PRIMARY KEY (tenant_id, trace_id)
);
CREATE INDEX traces_thread_idx ON rag.traces (tenant_id, thread_id, created_at, trace_id);

CREATE TABLE rag.feedback (
  seq bigint GENERATED ALWAYS AS IDENTITY,
  tenant_id text NOT NULL,
  feedback_id text NOT NULL,
  user_id text NOT NULL,
  trace_id text NOT NULL,
  rating text NOT NULL CHECK (rating IN ('up','down')),
  comment text,
  corrected_answer text,
  candidate_state text CHECK (candidate_state IN ('pending_review','approved','rejected')),
  reviewed_by text,
  reviewed_at timestamptz,
  created_at timestamptz NOT NULL,
  PRIMARY KEY (tenant_id, feedback_id)
);
CREATE INDEX feedback_state_idx ON rag.feedback (tenant_id, candidate_state, seq);

CREATE TABLE rag.eval_examples (
  seq bigint GENERATED ALWAYS AS IDENTITY,
  tenant_id text NOT NULL,
  example_id text NOT NULL,
  question text NOT NULL,
  relevant_doc_ids text[] NOT NULL,
  reference_answer text,
  source_feedback_id text,
  created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (tenant_id, example_id)
);
CREATE UNIQUE INDEX eval_examples_source_uq ON rag.eval_examples (tenant_id, source_feedback_id)
  WHERE source_feedback_id IS NOT NULL;

CREATE TABLE rag.episodes (
  seq bigint GENERATED ALWAYS AS IDENTITY,
  tenant_id text NOT NULL,
  user_id text NOT NULL,
  thread_id text NOT NULL,
  trace_id text NOT NULL,
  question text NOT NULL,
  answer text NOT NULL,
  created_at timestamptz NOT NULL,
  PRIMARY KEY (tenant_id, user_id, trace_id)
);
CREATE INDEX episodes_recent_idx ON rag.episodes (tenant_id, user_id, seq DESC);

-- Global, not tenant data: no RLS (allowlisted in the RLS gate test).
CREATE TABLE rag.feature_flags (
  name text PRIMARY KEY,
  enabled boolean NOT NULL,
  updated_by text,
  updated_at timestamptz NOT NULL DEFAULT now()
);

-- Row-level security: ENABLE (not FORCE). The app role is never owner/superuser/BYPASSRLS
-- (asserted at startup); the owner role bypasses, which is what lets the SECURITY DEFINER sweep work.
DO $$
DECLARE t text;
BEGIN
  FOREACH t IN ARRAY ARRAY['documents','chunks','ingest_jobs','traces','feedback','eval_examples','episodes']
  LOOP
    EXECUTE format('ALTER TABLE rag.%I ENABLE ROW LEVEL SECURITY', t);
    EXECUTE format('CREATE POLICY tenant_isolation ON rag.%I '
                   'USING (tenant_id = current_setting(''app.tenant_id'', true)) '
                   'WITH CHECK (tenant_id = current_setting(''app.tenant_id'', true))', t);
  END LOOP;
END $$;

-- The ONLY cross-tenant operation: runs as the owner (bypasses RLS), callable by the runtime role.
CREATE FUNCTION rag.fail_stale_ingest_jobs(p_lease_seconds double precision, p_error text)
RETURNS integer LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE n integer;
BEGIN
  UPDATE rag.ingest_jobs
     SET status = 'failed', error = p_error, updated_at = now(), lease_at = now()
   WHERE status IN ('queued','running')
     AND lease_at <= now() - make_interval(secs => p_lease_seconds);
  GET DIAGNOSTICS n = ROW_COUNT;
  RETURN n;
END $$;
REVOKE ALL ON FUNCTION rag.fail_stale_ingest_jobs(double precision, text) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION rag.fail_stale_ingest_jobs(double precision, text) TO rag_runtime;

-- Least-privilege DML per table (traces and eval examples are append-only for the app).
GRANT SELECT, INSERT, UPDATE, DELETE ON rag.documents, rag.chunks TO rag_runtime;
GRANT SELECT, INSERT, UPDATE ON rag.ingest_jobs, rag.feedback, rag.feature_flags TO rag_runtime;
GRANT SELECT, INSERT ON rag.traces, rag.eval_examples TO rag_runtime;
GRANT SELECT, INSERT, DELETE ON rag.episodes TO rag_runtime;
GRANT SELECT ON rag.schema_migrations TO rag_runtime;
GRANT USAGE ON ALL SEQUENCES IN SCHEMA rag TO rag_runtime;
