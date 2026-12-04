#!/usr/bin/env bash
# Database bootstrap: runs as the Postgres superuser, ONLY on an empty data volume (first initdb).
# Extension creation needs a superuser (pgvector is not a trusted extension), so it lives here and
# not in the migrations. Passwords come from Compose secret files, never from the environment.
set -euo pipefail
owner_pw="$(cat /run/secrets/rag_owner_password)"
app_pw="$(cat /run/secrets/rag_app_password)"
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname postgres \
  -v owner_pw="$owner_pw" -v app_pw="$app_pw" <<'SQL'
CREATE ROLE rag_runtime NOLOGIN;
CREATE ROLE rag_owner LOGIN PASSWORD :'owner_pw' NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS;
CREATE ROLE rag_app LOGIN PASSWORD :'app_pw' NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS IN ROLE rag_runtime;
CREATE DATABASE rag OWNER rag_owner;
CREATE DATABASE rag_test OWNER rag_owner;
\connect rag
CREATE EXTENSION IF NOT EXISTS vector;
REVOKE ALL ON DATABASE rag FROM PUBLIC;
GRANT CONNECT ON DATABASE rag TO rag_runtime;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
\connect rag_test
CREATE EXTENSION IF NOT EXISTS vector;
REVOKE ALL ON DATABASE rag_test FROM PUBLIC;
GRANT CONNECT ON DATABASE rag_test TO rag_runtime;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
SQL
