"""A deterministic stand-in for the Gateway on the eval host: hashing embeddings that, like the
real Gateway, name the model that served every call (the response headers the runner records)."""

from rag_harness_service.gateway.served_models import (
    MODEL_GROUP_HEADER,
    MODEL_ID_HEADER,
    MODEL_NAME_HEADER,
    note_response,
)
from tests.fakes import FakeModelProvider, HashingEmbeddings

FAKE_HEADERS = {
    MODEL_GROUP_HEADER: "embed",
    MODEL_ID_HEADER: "embed-fake-1",
    MODEL_NAME_HEADER: "fake/hashing-256",
}


class ServedHashingEmbeddings(HashingEmbeddings):
    """Records every text it embeds, and reports the (fake) serving model per call."""

    def __init__(self, dim: int = 256, headers: dict[str, str] | None = None) -> None:
        super().__init__(dim)
        self.headers = FAKE_HEADERS if headers is None else headers
        self.documents: list[str] = []
        self.queries: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.documents.extend(texts)
        note_response(200, self.headers)
        return super().embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        note_response(200, self.headers)
        return super().embed_query(text)


def served_provider(
    headers: dict[str, str] | None = None, dim: int = 256
) -> tuple[FakeModelProvider, ServedHashingEmbeddings]:
    embeddings = ServedHashingEmbeddings(dim=dim, headers=headers)
    return FakeModelProvider(embeddings=embeddings), embeddings
