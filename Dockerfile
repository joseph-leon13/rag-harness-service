# syntax=docker/dockerfile:1.7
# rag-harness-service image: multi-stage uv build, non-root runtime, root-owned read-only venv.
# Secrets are NEVER baked in: the app reads /run/secrets (Compose secret files) at start.

# Python 3.12.16 on Debian trixie; multi-arch INDEX digest resolved 2026-12-04 with
# `docker buildx imagetools inspect python:3.12-slim-trixie`. Re-resolve to bump.
ARG PYTHON_IMAGE=python:3.12-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

# uv 0.13.13, multi-arch index digest resolved 2026-12-04 (ghcr.io/astral-sh/uv:0.13.13).
FROM ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af AS uv

FROM ${PYTHON_IMAGE} AS builder
COPY --from=uv /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    UV_NO_DEV=1 \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app
# Dependencies first: this layer is rebuilt only when pyproject.toml or uv.lock change.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-install-project --no-editable
# Then the project itself (a wheel build: migrations/versions/*.py and prompts/*.md ship as package data).
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-editable

FROM ${PYTHON_IMAGE} AS runtime
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid 10001 --no-create-home --home-dir /nonexistent \
    --shell /usr/sbin/nologin app
# Root-owned (COPY default): the app user can read and run the code but cannot modify it.
COPY --from=builder /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LANGGRAPH_STRICT_MSGPACK=true \
    LANGSMITH_TRACING=false \
    LANGCHAIN_TRACING_V2=false \
    RAG_SECRETS_DIR=/run/secrets
WORKDIR /app
USER 10001:10001
EXPOSE 8000
# /health does not touch the database; Compose uses /ready for the app service.
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=4)"]
# Graceful shutdown (20 s) must stay below the Compose stop_grace_period (30 s).
CMD ["uvicorn", "rag_harness_service.main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--timeout-graceful-shutdown", "20", "--no-server-header"]
