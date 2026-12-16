"""The default profile reproduces the committed ingest baseline byte for byte."""

import hashlib

import pytest

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.domain_profile.loader import load_profile
from rag_harness_service.pipelines.ingestion.chunkers import chunker_for
from rag_harness_service.pipelines.ingestion.indexing import build_document_index
from tests.data.test_data_ingest_baseline_golden import DOCUMENTS, documents, load_golden
from tests.fakes import HashingEmbeddings, make_settings

CONFIGS = ("default", "small", "tiny")


def _settings_for(config: dict[str, int]):
    return make_settings(chunk_size=config["chunk_size"], chunk_overlap=config["chunk_overlap"])


def _fingerprint(chunk_id: str, text: str) -> dict[str, object]:
    return {
        "chunk_id": chunk_id,
        "length": len(text),
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


@pytest.mark.parametrize("config_name", CONFIGS)
async def test_default_profile_indexes_exactly_the_golden_chunks(config_name: str) -> None:
    golden = load_golden()
    settings = _settings_for(golden["configs"][config_name])
    profile = load_profile(
        "builtin:default", chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )
    for doc_id, text in documents().items():
        records, parents, version = await build_document_index(
            tenant_id="t",
            doc_id=doc_id,
            text=text,
            media_type="text/plain",
            classification=Classification.PUBLIC,
            base_metadata={},
            chunker=chunker_for(profile, settings),
            analyzer=None,
            embeddings=HashingEmbeddings(),
            embedding_alias="embed",
            embedding_model="embed",
            batch_size=16,
            concurrency=2,
        )
        assert [_fingerprint(r.chunk_id, r.text) for r in records] == golden["documents"][doc_id][
            "chunks"
        ][config_name]
        assert parents == []
        assert all(r.parent_id is None for r in records)
        assert version == profile.chunker_version


def test_the_golden_covers_every_document() -> None:
    assert set(load_golden()["documents"]) == set(DOCUMENTS)


def test_no_profile_chunks_like_the_default_profile() -> None:
    settings = make_settings()
    profile = load_profile(
        "builtin:default", chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )
    for text in documents().values():
        assert (
            chunker_for(None, settings).plan(text, media_type="text/plain").chunks
            == chunker_for(profile, settings).plan(text, media_type="text/plain").chunks
        )
