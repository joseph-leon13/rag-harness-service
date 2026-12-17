"""Shared helpers for the API tests (importable; fixtures live in conftest.py)."""

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import httpx
from fastapi import FastAPI
from httpx import AsyncClient

from tests.fakes import FakeModelProvider, ScriptedChatModel, auth_header

if TYPE_CHECKING:
    from rag_harness_service.container import Container

# The HITL fixture pair: cosine("alpha zeta eta theta", "alpha beta gamma delta") = 0.25 < 0.35.
LOW_CONFIDENCE_DOC = b"alpha beta gamma delta"
LOW_CONFIDENCE_QUESTION = "alpha zeta eta theta"
HIGH_CONFIDENCE_DOC = b"the retention policy keeps invoices for seven years"
HIGH_CONFIDENCE_QUESTION = "how long does the retention policy keep invoices"


@dataclass
class ApiRig:
    app: FastAPI
    client: AsyncClient
    models: FakeModelProvider
    chat: ScriptedChatModel

    @property
    def container(self) -> "Container":
        return self.app.state.container

    async def ingest(
        self,
        content: bytes,
        *,
        headers: dict[str, str] | None = None,
        filename: str = "doc.txt",
        classification: str = "internal",
        doc_id: str | None = None,
        department: str | None = None,
        region: str | None = None,
        tags: list[str] | None = None,
    ) -> httpx.Response:
        data: dict[str, Any] = {"classification": classification}
        if doc_id is not None:
            data["doc_id"] = doc_id
        if department is not None:
            data["department"] = department
        if region is not None:
            data["region"] = region
        if tags is not None:
            data["tags"] = tags
        response = await self.client.post(
            "/api/v1/rag/ingest",
            headers=headers or auth_header(),
            files={"file": (filename, content, "text/plain")},
            data=data,
        )
        await self.container.ingestion.wait_idle()
        return response

    async def seed(self, content: bytes, *, headers: dict[str, str] | None = None) -> str:
        response = await self.ingest(content, headers=headers)
        assert response.status_code == 202, response.text
        return response.json()["doc_id"]


def parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    """Strict SSE parse: every frame is `event:` + one `data:` line + blank line."""
    frames: list[tuple[str, dict[str, Any]]] = []
    assert body.endswith("\n\n"), "stream must end on a blank line"
    for raw in body.split("\n\n")[:-1]:
        lines = raw.split("\n")
        assert len(lines) == 2, f"frame must be event + data lines, got {lines!r}"
        assert lines[0].startswith("event: ") and lines[1].startswith("data: ")
        frames.append((lines[0][len("event: ") :], json.loads(lines[1][len("data: ") :])))
    return frames
