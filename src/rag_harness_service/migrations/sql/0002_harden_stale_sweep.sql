-- 0002_harden_stale_sweep: the stale-job sweep is the ONE place rag_runtime writes across tenants,
-- so the caller may no longer choose either parameter that makes it dangerous:
--   * the lease is floored at 30 seconds (a 0 or negative lease would fail every live job), and
--   * the error text is the constant the service uses (MUST equal INGEST_INTERRUPTED_ERROR in
--     repositories/base.py; a test compares them), never caller-supplied text.
-- The old (double precision, text) function is dropped: nothing else may call it.
DROP FUNCTION rag.fail_stale_ingest_jobs(double precision, text);

CREATE FUNCTION rag.fail_stale_ingest_jobs(p_lease_seconds double precision)
RETURNS integer LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE
  n integer;
  v_lease double precision;
BEGIN
  -- NULL and NaN fall back to the floor too (greatest() ignores NULL; NaN would sort above 30).
  v_lease := greatest(coalesce(nullif(p_lease_seconds, 'NaN'::double precision), 30), 30);
  UPDATE rag.ingest_jobs
     SET status = 'failed',
         error = 'INGEST_INTERRUPTED: the service stopped before this job finished; submit the document again',
         updated_at = pg_catalog.now(),
         lease_at = pg_catalog.now()
   WHERE status IN ('queued','running')
     AND lease_at <= pg_catalog.now() - pg_catalog.make_interval(secs => v_lease);
  GET DIAGNOSTICS n = ROW_COUNT;
  RETURN n;
END $$;
REVOKE ALL ON FUNCTION rag.fail_stale_ingest_jobs(double precision) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION rag.fail_stale_ingest_jobs(double precision) TO rag_runtime;
