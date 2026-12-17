"""Characterization of who can see what today, frozen as a golden BEFORE any authorization change.

One tenant holds a document for every (classification x owner) pair, plus two extra documents that
make the stale counts non-zero (one embedded by another model, one indexed without an analyzer
stamp). A second tenant holds a document with the same identifiers and wording that must never
appear for anyone in the first. Sixteen principals (clearance x admin role or none x the owner id
`u1` or `u2`) are checked against all of it:

- `get` visibility of every document through the document service;
- per question: the dense, lexical and identifier legs (members, order, native scores rounded to
  12 places) and the full hybrid pipeline result, over the memory backend;
- parent-block availability and the stale-embedding and stale-analyzer counts;
- API outcomes (status and the full JSON body, `details` included) of GET, PATCH, DELETE and
  re-ingest of every document as every principal, each operation on a freshly seeded app.

The bodies where a hidden document and a missing one differ (DELETE and PATCH) are recorded in the
separate `known_divergences` section, with a test that they diverge today, so fixing them shows up
as a deliberate diff of that section alone.

A mismatch means visible behavior changed. If that is intended, regenerate with
`RAG_REGEN_GOLDEN=1` and review the diff by hand.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest
from httpx import Response

from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.gateway.embeddings import embedding_identity
from rag_harness_service.models.domain import ChunkRecord, ParentBlock
from rag_harness_service.pipelines.ingestion.indexing import index_document
from rag_harness_service.retrieval.config import RetrievalConfig
from rag_harness_service.retrieval.contracts import RetrievalRequest
from rag_harness_service.retrieval.lexical.analyzer import ProfileAnalyzer
from rag_harness_service.retrieval.stages.legs import DenseLeg, IdentifierLeg, LexicalLeg
from rag_harness_service.retrieval.stages.query import QueryStage
from tests.api import conftest as api_conftest
from tests.api.apihelpers import ApiRig
from tests.api.conftest import RigFactory
from tests.authzhelpers import scope_allowing
from tests.fakes import auth_header
from tests.retrievalhelpers import Env, build_env

GOLDEN_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "authz" / "visibility_golden.json"
TENANT = "t0"
OTHER_TENANT = "t1"
make_rig = api_conftest.make_rig  # the app-rig fixture, registered here under its own name
LEVELS = tuple(Classification)
OWNERS = ("u1", "u2")
ADMIN_ROLE = "admin"
DOCS = "/api/v1/rag/documents"
INGEST = "/api/v1/rag/ingest"
MISSING_ID = "no-such-document"
OTHER_TENANT_PARENTED = "parented-other-tenant"
STALE_MODEL = "another-embedding-model"
STALE_EMBEDDING_DOC = "stale-embedding"  # confidential, owner u1
STALE_ANALYZER_DOC = "stale-analyzer"  # internal, owner u2
CONFIG = RetrievalConfig(lexical=True, identifier=True, rrf_k=10)
LIMIT = 50
QUESTIONS = (
    "restart the gateway worker",  # the shared wording: dense and lexical hit everything
    "ERR-4031",  # an identifier carried by every document, tenant t1's included
    "E1002 gateway worker",  # an identifier of one clearance level plus the shared wording
)
NORMALIZED = {"job_id", "created_at", "updated_at"}


def doc_id_for(level: Classification, owner: str) -> str:
    return f"{level.value}-{owner}"


def doc_text(level: Classification, owner: str) -> str:
    code = LEVELS.index(level) + 1
    return (
        f"Procedure for the {level.value} gateway worker owned by {owner}: restart the gateway "
        f"worker after the timeout. Known fault ERR-4031. Part E100{code} was replaced."
    )


def base_documents() -> list[tuple[str, Classification, str]]:
    return [(doc_id_for(level, owner), level, owner) for level in LEVELS for owner in OWNERS]


def principals() -> list[dict[str, Any]]:
    return [
        {
            "name": f"{level.value}-{'admin' if admin else 'plain'}-{user}",
            "user_id": user,
            "clearance": level.value,
            "roles": [ADMIN_ROLE] if admin else [],
        }
        for level in LEVELS
        for admin in (True, False)
        for user in OWNERS
    ]


def identity_of(who: dict[str, Any], tenant: str = TENANT) -> Identity:
    return Identity(
        tenant_id=tenant,
        user_id=who["user_id"],
        clearance=Classification(who["clearance"]),
        roles=frozenset(who["roles"]),
    )


def headers_of(who: dict[str, Any]) -> dict[str, str]:
    return auth_header(
        tenant_id=TENANT, user_id=who["user_id"], clearance=who["clearance"], roles=who["roles"]
    )


def scrub(value: Any) -> Any:
    """Replace the values that change on every run (ids and timestamps) with their key name."""
    if isinstance(value, dict):
        return {k: f"<{k}>" if k in NORMALIZED else scrub(v) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(item) for item in value]
    return value


def outcome(response: Response) -> dict[str, Any]:
    body = scrub(response.json()) if response.content else None
    return {"status": response.status_code, "body": body}


# --- retrieval side ---


async def build_retrieval_env() -> Env:
    env = build_env()
    for doc_id, level, owner in base_documents():
        await ingest_as(env, TENANT, doc_id, level, owner)
    await ingest_as(env, OTHER_TENANT, "other-tenant-restricted", Classification.RESTRICTED, "u1")
    for doc_id, level, owner in base_documents():
        await upsert_parented(env, TENANT, f"parented-{doc_id}", level, owner)
    await upsert_parented(env, OTHER_TENANT, OTHER_TENANT_PARENTED, Classification.PUBLIC, "u1")
    settings = env.deps.settings
    await index_document(
        settings=settings,
        models=env.deps.models,
        vectors=env.vectors,
        tenant_id=TENANT,
        doc_id=STALE_EMBEDDING_DOC,
        text=doc_text(Classification.CONFIDENTIAL, "u1"),
        source_name=f"{STALE_EMBEDDING_DOC}.txt",
        classification=Classification.CONFIDENTIAL,
        owner_user_id="u1",
        metadata={},
        embedding_model=STALE_MODEL,
        profile=env.deps.profile,
    )
    await index_document(
        settings=settings,
        models=env.deps.models,
        vectors=env.vectors,
        tenant_id=TENANT,
        doc_id=STALE_ANALYZER_DOC,
        text=doc_text(Classification.INTERNAL, "u2"),
        source_name=f"{STALE_ANALYZER_DOC}.txt",
        classification=Classification.INTERNAL,
        owner_user_id="u2",
        metadata={},
        embedding_model=embedding_identity(settings.embedding_spec),
        profile=None,  # no analyzer stamp: counted by the stale-analyzer count
    )
    return env


async def upsert_parented(
    env: Env, tenant: str, doc_id: str, level: Classification, owner: str
) -> None:
    """A one-chunk document whose chunk points at a stored parent block (the plain-text chunker
    makes none, so the parent-block lookup is only exercised with rows built here)."""
    analyzer = ProfileAnalyzer.from_loaded(env.deps.profile)
    text = doc_text(level, owner)
    terms, term_count = analyzer.term_frequencies(text)
    chunk = ChunkRecord(
        tenant_id=tenant,
        doc_id=doc_id,
        chunk_id=f"{doc_id}#00000",
        text=text,
        embedding=tuple(env.embeddings._vec(text)),
        classification=level,
        embedding_model=embedding_identity(env.deps.settings.embedding_spec),
        analyzer_version=analyzer.version,
        terms=terms,
        term_count=term_count,
        identifiers=analyzer.identifiers(text),
        parent_id="p1",
    )
    await env.vectors.upsert_document(
        tenant,
        doc_id,
        [chunk],
        owner_user_id=owner,
        source_name=f"{doc_id}.txt",
        parents=[ParentBlock("p1", f"parent block of {doc_id}")],
    )


async def ingest_as(env: Env, tenant: str, doc_id: str, level: Classification, owner: str) -> None:
    seeder = Identity(tenant_id=tenant, user_id=owner, clearance=Classification.RESTRICTED)
    await env.ingestion.submit(
        seeder,
        filename=f"{doc_id}.txt",
        content=doc_text(level, owner).encode(),
        classification=level,
        doc_id=doc_id,
    )
    await env.ingestion.wait_idle()


def leg_record(candidates: list[Any]) -> dict[str, Any]:
    (leg,) = {name for c in candidates for name in c.leg_scores} or {None}
    record = {
        "chunk_ids": [c.chunk.chunk_id for c in candidates],
        "doc_ids": [c.chunk.doc_id for c in candidates],
        "scores": [round(c.leg_scores[leg], 12) for c in candidates],
    }
    if leg != "dense":  # the dense leg's native score IS the cosine
        record["dense_scores"] = [round(c.dense_score, 12) for c in candidates]
    return record


async def retrieval_record(env: Env, who: dict[str, Any]) -> dict[str, Any]:
    allowed = identity_of(who).readable_classifications()
    record: dict[str, Any] = {}
    for question in QUESTIONS:
        request = RetrievalRequest(
            tenant_id=TENANT,
            scope=scope_allowing(TENANT, allowed),
            question=question,
            top_k=5,
            config=CONFIG,
        )
        query = await QueryStage(env.deps).process(request)
        per_leg: dict[str, Any] = {}
        for generator in (DenseLeg(env.deps), LexicalLeg(env.deps), IdentifierLeg(env.deps)):
            found = await generator.generate(request, query, limit=LIMIT)
            per_leg[generator.name] = (
                leg_record(found) if found else {"chunk_ids": [], "doc_ids": [], "scores": []}
            )
        hybrid = await env.run(question, CONFIG, top_k=5, allowed=allowed, tenant=TENANT)
        record[question] = {
            "legs": per_leg,
            "hybrid": {
                "chunk_ids": [c["chunk_id"] for c in hybrid.chunks],
                "doc_ids": [c["doc_id"] for c in hybrid.chunks],
                "scores": [round(c["score"], 12) for c in hybrid.chunks],
                "confidence": round(hybrid.confidence, 12),
                "stale_embedding_chunks": hybrid.diagnostics.stale_embedding_chunks,
                "stale_analyzer_chunks": hybrid.diagnostics.stale_analyzer_chunks,
                "permission_violations": hybrid.diagnostics.permission_violations,
            },
        }
    return record


async def parent_and_stale_record(env: Env, who: dict[str, Any]) -> dict[str, Any]:
    allowed = identity_of(who).readable_classifications()
    request = RetrievalRequest(
        tenant_id=TENANT,
        scope=scope_allowing(TENANT, frozenset(Classification)),
        question=QUESTIONS[0],
        top_k=5,
        config=CONFIG,
    )
    query = await QueryStage(env.deps).process(request)
    keys: set[tuple[str, str]] = set()
    for hit in await env.vectors.search(
        TENANT,
        query.embedding,
        embedding_model=query.embedding_model,
        scope=scope_allowing(TENANT, frozenset(Classification)),
        top_k=LIMIT,
    ):
        if hit.chunk.parent_id is not None:
            keys.add((hit.chunk.doc_id, hit.chunk.parent_id))
    # the other tenant's parent is asked for too (under this tenant): it must never come back
    keys.add((OTHER_TENANT_PARENTED, "p1"))
    found = await env.vectors.get_parent_blocks(
        TENANT, sorted(keys), scope=scope_allowing(TENANT, allowed)
    )
    return {
        "parent_keys_asked": len(keys),
        "parent_blocks_available": sorted(
            [doc, parent, hashlib.sha256(text.encode()).hexdigest()]
            for (doc, parent), text in found.items()
        ),
        "stale_embedding_chunks": await env.vectors.count_stale_embeddings(
            TENANT,
            embedding_model=query.embedding_model,
            embedding_dim=len(query.embedding),
            scope=scope_allowing(TENANT, allowed),
        ),
        "stale_analyzer_chunks": await env.vectors.count_stale_analyzer(
            TENANT,
            analyzer_version=query.analyzer_version,
            embedding_model=query.embedding_model,
            embedding_dim=len(query.embedding),
            scope=scope_allowing(TENANT, allowed),
        ),
    }


# --- API side ---


async def seeded_rig(rig_factory: RigFactory) -> ApiRig:
    rig = await rig_factory()
    for doc_id, level, owner in base_documents():
        await seed_api_doc(rig, TENANT, doc_id, level, owner)
    await seed_api_doc(
        rig, OTHER_TENANT, "other-tenant-restricted", Classification.RESTRICTED, "u1"
    )
    return rig


async def seed_api_doc(
    rig: ApiRig, tenant: str, doc_id: str, level: Classification, owner: str
) -> None:
    seeder = Identity(tenant_id=tenant, user_id=owner, clearance=Classification.RESTRICTED)
    await rig.container.ingestion.submit(
        seeder,
        filename=f"{doc_id}.txt",
        content=doc_text(level, owner).encode(),
        classification=level,
        doc_id=doc_id,
    )
    await rig.container.ingestion.wait_idle()


async def api_get(rig: ApiRig, who: dict[str, Any], doc_id: str) -> dict[str, Any]:
    return outcome(await rig.client.get(f"{DOCS}/{doc_id}", headers=headers_of(who)))


async def api_patch(rig: ApiRig, who: dict[str, Any], doc_id: str) -> dict[str, Any]:
    response = await rig.client.patch(
        f"{DOCS}/{doc_id}", headers=headers_of(who), json={"classification": "internal"}
    )
    return outcome(response)


async def api_delete(rig: ApiRig, who: dict[str, Any], doc_id: str) -> dict[str, Any]:
    return outcome(await rig.client.delete(f"{DOCS}/{doc_id}", headers=headers_of(who)))


async def api_reingest(
    rig: ApiRig, who: dict[str, Any], doc_id: str, level: Classification, owner: str
) -> dict[str, Any]:
    """Replace `doc_id` with the text of (level, owner) at classification `level`."""
    response = await rig.client.post(
        INGEST,
        headers=headers_of(who),
        files={"file": (f"{doc_id}.txt", doc_text(level, owner).encode(), "text/plain")},
        data={"classification": level.value, "doc_id": doc_id},
    )
    record: dict[str, Any] = {"submit": outcome(response)}
    await rig.container.ingestion.wait_idle()
    if response.status_code == 202:
        job = await rig.client.get(f"{INGEST}/{response.json()['job_id']}", headers=headers_of(who))
        record["job"] = outcome(job)
    return record


async def api_record(rig_factory: RigFactory, who: dict[str, Any]) -> dict[str, Any]:
    docs = base_documents()
    targets = [d for d, _, _ in docs] + ["other-tenant-restricted", MISSING_ID]
    record: dict[str, Any] = {"GET": {}, "PATCH": {}, "DELETE": {}, "REINGEST": {}}
    rig = await seeded_rig(rig_factory)
    for doc_id in targets:
        record["GET"][doc_id] = await api_get(rig, who, doc_id)
    rig = await seeded_rig(rig_factory)
    for doc_id in targets:
        record["PATCH"][doc_id] = await api_patch(rig, who, doc_id)
    rig = await seeded_rig(rig_factory)
    for doc_id in targets:
        record["DELETE"][doc_id] = await api_delete(rig, who, doc_id)
    # Documents are independent, so one app serves a whole variant: the same level, then the
    # lowest level (the one a reader below the document can still submit, to meet the 409), each
    # also against an id that does not exist.
    for variant, level_for in (("same_level", None), ("as_public", Classification.PUBLIC)):
        rig = await seeded_rig(rig_factory)
        record["REINGEST"][variant] = {}
        for doc_id, level, owner in docs:
            record["REINGEST"][variant][doc_id] = await api_reingest(
                rig, who, doc_id, level_for or level, owner
            )
        record["REINGEST"][variant][MISSING_ID] = await api_reingest(
            rig, who, MISSING_ID, level_for or Classification.PUBLIC, "u1"
        )
    return record


async def service_visibility(rig: ApiRig, who: dict[str, Any]) -> dict[str, bool]:
    from rag_harness_service.core.exceptions import DocumentNotFoundError

    visible: dict[str, bool] = {}
    targets = [d for d, _, _ in base_documents()] + ["other-tenant-restricted", MISSING_ID]
    for doc_id in targets:
        try:
            await rig.container.documents.get(identity_of(who), doc_id)
            visible[doc_id] = True
        except DocumentNotFoundError:
            visible[doc_id] = False
    return visible


async def divergences(rig_factory: RigFactory) -> dict[str, Any]:
    """A reader who cannot see the restricted document, against a missing one: only DELETE and
    PATCH answer differently (the body's `details`); GET is the control that does not."""
    who = {"name": "probe", "user_id": "u2", "clearance": "public", "roles": []}
    hidden_id = doc_id_for(Classification.RESTRICTED, "u1")
    rig = await seeded_rig(rig_factory)
    out: dict[str, Any] = {}
    for operation, call in (("GET", api_get), ("PATCH", api_patch), ("DELETE", api_delete)):
        rig = await seeded_rig(rig_factory)
        hidden = await call(rig, who, hidden_id)
        missing = await call(rig, who, MISSING_ID)
        out[operation] = {"hidden": hidden, "missing": missing}
    return out


# --- the golden ---


async def build_snapshot(rig_factory: RigFactory) -> dict[str, Any]:
    env = await build_retrieval_env()
    rig = await seeded_rig(rig_factory)
    people = principals()
    runs = []
    for who in people:
        runs.append(
            {
                "principal": who,
                "service_get_visible": await service_visibility(rig, who),
                "retrieval": await retrieval_record(env, who),
                "parents_and_stale": await parent_and_stale_record(env, who),
                "api": await api_record(rig_factory, who),
            }
        )
    return {
        "tenant": TENANT,
        "documents": {d: {"classification": c.value, "owner": o} for d, c, o in base_documents()},
        "questions": list(QUESTIONS),
        "principals": runs,
        "known_divergences": await divergences(rig_factory),
    }


def render(value: Any, level: int = 0, *, inline_from: int = 5) -> str:
    """Stable JSON, one line per leaf record below `inline_from` levels: a small diff per change
    without the whitespace that would triple the size."""
    if level >= inline_from or not isinstance(value, dict | list) or not value:
        return json.dumps(value, sort_keys=True)
    pad, inner = " " * level, " " * (level + 1)
    if isinstance(value, dict):
        items = [
            f"{inner}{json.dumps(k)}: {render(v, level + 1, inline_from=inline_from)}"
            for k, v in sorted(value.items())
        ]
        return "{\n" + ",\n".join(items) + f"\n{pad}}}"
    items = [f"{inner}{render(v, level + 1, inline_from=inline_from)}" for v in value]
    return "[\n" + ",\n".join(items) + f"\n{pad}]"


def load_golden() -> dict[str, Any]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


async def test_visibility_matches_the_committed_golden(make_rig: RigFactory) -> None:  # noqa: F811
    actual = json.loads(json.dumps(await build_snapshot(make_rig)))
    if os.environ.get("RAG_REGEN_GOLDEN") == "1":
        GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN_PATH.write_text(render(actual) + "\n", "utf-8")
    expected = load_golden()

    assert actual["known_divergences"] == expected["known_divergences"]
    assert len(actual["principals"]) == len(expected["principals"]) == 16
    for want, got in zip(expected["principals"], actual["principals"], strict=True):
        assert got == want, f"visible behavior changed for principal {want['principal']['name']}"
    assert actual == expected


# --- the golden must pin something ---


def test_the_golden_exercises_every_dimension() -> None:
    golden = load_golden()
    by_name = {run["principal"]["name"]: run for run in golden["principals"]}
    assert len(by_name) == 16

    public = by_name["public-plain-u2"]
    top = by_name["restricted-plain-u2"]
    assert public["service_get_visible"]["public-u1"] is True
    assert public["service_get_visible"]["restricted-u1"] is False
    assert top["service_get_visible"]["restricted-u1"] is True
    for run in golden["principals"]:  # the other tenant's document and a missing one: never
        assert run["service_get_visible"]["other-tenant-restricted"] is False
        assert run["service_get_visible"][MISSING_ID] is False
        for question in QUESTIONS:
            seen = run["retrieval"][question]
            for leg in ("dense", "lexical", "identifier"):
                assert not any(d.startswith("other-tenant") for d in seen["legs"][leg]["doc_ids"])
            assert not any(d.startswith("other-tenant") for d in seen["hybrid"]["doc_ids"])

    question = QUESTIONS[0]
    assert len(public["retrieval"][question]["legs"]["dense"]["doc_ids"]) < len(
        top["retrieval"][question]["legs"]["dense"]["doc_ids"]
    )
    for leg in ("dense", "lexical", "identifier"):
        assert top["retrieval"][QUESTIONS[1]]["legs"][leg]["chunk_ids"] or leg != "identifier"
    assert top["retrieval"][QUESTIONS[1]]["legs"]["identifier"]["chunk_ids"]
    assert top["retrieval"][question]["legs"]["lexical"]["chunk_ids"]
    assert top["retrieval"][question]["hybrid"]["doc_ids"]
    assert len(public["retrieval"][question]["hybrid"]["doc_ids"]) <= 5
    for run in golden["principals"]:  # nothing above the clearance, in any leg or the hybrid
        ceiling = LEVELS.index(Classification(run["principal"]["clearance"]))
        for seen in run["retrieval"].values():
            returned = [d for leg in seen["legs"].values() for d in leg["doc_ids"]]
            for doc_id in returned + seen["hybrid"]["doc_ids"]:
                level = doc_id.removeprefix("parented-").split("-")[0]
                if level in {c.value for c in LEVELS}:
                    assert LEVELS.index(Classification(level)) <= ceiling, doc_id
    # stale counts: the confidential stale-embedding document and the internal unstamped one
    assert public["parents_and_stale"]["stale_embedding_chunks"] == 0
    assert top["parents_and_stale"]["stale_embedding_chunks"] > 0
    assert public["parents_and_stale"]["stale_analyzer_chunks"] == 0
    assert top["parents_and_stale"]["stale_analyzer_chunks"] > 0
    statuses = {
        op: {rec["status"] for run in golden["principals"] for rec in run["api"][op].values()}
        for op in ("GET", "PATCH", "DELETE")
    }
    assert {200, 404} <= statuses["GET"]
    assert {200, 403, 404} <= statuses["PATCH"]
    assert {204, 403, 404} <= statuses["DELETE"]
    submits = {
        rec["submit"]["status"]
        for run in golden["principals"]
        for variant in run["api"]["REINGEST"].values()
        for rec in variant.values()
    }
    assert {202, 403, 409} <= submits
    assert (
        not public["parents_and_stale"]["parent_blocks_available"]
        == top["parents_and_stale"]["parent_blocks_available"]
    )
    assert not any(
        row[0] == OTHER_TENANT_PARENTED
        for run in golden["principals"]
        for row in run["parents_and_stale"]["parent_blocks_available"]
    )
    jobs = {
        rec["job"]["body"]["status"]
        for run in golden["principals"]
        for variant in run["api"]["REINGEST"].values()
        for rec in variant.values()
        if "job" in rec
    }
    assert jobs == {"completed"}  # a refusal is always at submit time, never in the job


@pytest.mark.parametrize("operation", ["PATCH", "DELETE"])
def test_a_hidden_document_still_answers_differently_from_a_missing_one(operation: str) -> None:
    """The existing oracle: today the hidden body has empty `details`, the missing one names the
    document. The fix makes them equal; this test then fails, and the diff of `known_divergences`
    is the reviewed record of that change."""
    pair = load_golden()["known_divergences"][operation]

    assert pair["hidden"]["status"] == pair["missing"]["status"] == 404
    assert pair["hidden"]["body"]["error"]["code"] == pair["missing"]["body"]["error"]["code"]
    assert pair["hidden"]["body"]["error"]["details"] == {}
    assert pair["missing"]["body"]["error"]["details"] == {"doc_id": MISSING_ID}
    assert pair["hidden"] != pair["missing"]


def test_get_is_the_control_that_does_not_diverge() -> None:
    pair = load_golden()["known_divergences"]["GET"]

    assert pair["hidden"]["status"] == pair["missing"]["status"] == 404
    assert pair["hidden"]["body"]["error"]["details"] == {
        "doc_id": doc_id_for(Classification.RESTRICTED, "u1")
    }
    assert pair["missing"]["body"]["error"]["details"] == {"doc_id": MISSING_ID}
    assert pair["hidden"]["body"]["error"]["message"] == pair["missing"]["body"]["error"]["message"]
