"""get_visible_document and visible_doc_ids on both backends: hidden looks exactly like missing."""

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import ChunkRecord
from tests.authzhelpers import scope_for

MODEL = "m1"


def chunk(tenant: str, doc: str, classification: Classification) -> ChunkRecord:
    return ChunkRecord(
        tenant_id=tenant,
        doc_id=doc,
        chunk_id=f"{doc}#00000",
        text=doc,
        embedding=(1.0, 0.0),
        classification=classification,
        embedding_model=MODEL,
    )


async def seed(repos) -> None:
    for tenant, doc, level in (
        ("t1", "pub", Classification.PUBLIC),
        ("t1", "int", Classification.INTERNAL),
        ("t1", "res", Classification.RESTRICTED),
        ("t2", "other", Classification.PUBLIC),
    ):
        await repos.vectors.upsert_document(
            tenant, doc, [chunk(tenant, doc, level)], owner_user_id="o", source_name=f"{doc}.txt"
        )


async def test_get_visible_document_returns_only_what_the_scope_allows(repos) -> None:
    await seed(repos)
    scope = scope_for("t1", Classification.INTERNAL)
    assert (await repos.vectors.get_visible_document("t1", "pub", scope=scope)).doc_id == "pub"
    assert (await repos.vectors.get_visible_document("t1", "int", scope=scope)).doc_id == "int"


async def test_a_hidden_document_a_missing_one_and_another_tenants_are_all_none(repos) -> None:
    await seed(repos)
    scope = scope_for("t1", Classification.INTERNAL)
    for doc in ("res", "nope", "other"):
        assert await repos.vectors.get_visible_document("t1", doc, scope=scope) is None


async def test_visible_doc_ids_is_the_readable_existing_subset(repos) -> None:
    await seed(repos)
    scope = scope_for("t1", Classification.INTERNAL)
    asked = ["pub", "int", "res", "nope", "other", "pub"]
    assert await repos.vectors.visible_doc_ids("t1", asked, scope=scope) == frozenset(
        {"pub", "int"}
    )
    assert await repos.vectors.visible_doc_ids("t1", [], scope=scope) == frozenset()
    top = scope_for("t1", Classification.RESTRICTED)
    assert await repos.vectors.visible_doc_ids("t1", asked, scope=top) == frozenset(
        {"pub", "int", "res"}
    )
