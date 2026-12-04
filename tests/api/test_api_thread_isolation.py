"""Spec item 6: another tenant's thread is a 404 on every thread route (R4)."""

from pathlib import Path

from tests.api.apihelpers import (
    HIGH_CONFIDENCE_DOC,
    HIGH_CONFIDENCE_QUESTION,
    LOW_CONFIDENCE_DOC,
    LOW_CONFIDENCE_QUESTION,
    ApiRig,
)
from tests.fakes import ScriptedChatModel, auth_header

SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "rag_harness_service"
A = {"tenant_id": "tenant-a"}
B = {"tenant_id": "tenant-b"}


async def ask(rig: ApiRig, question: str, thread_id: str, **who: str):
    return await rig.client.post(
        "/api/v1/rag/query",
        headers=auth_header(**who),
        json={"question": question, "thread_id": thread_id},
    )


async def test_foreign_tenant_gets_404_on_resume_rewind_and_checkpoints(rig: ApiRig) -> None:
    await rig.seed(LOW_CONFIDENCE_DOC, headers=auth_header(**A))
    first = await ask(rig, LOW_CONFIDENCE_QUESTION, "shared-thread", **A)
    assert first.json()["status"] == "awaiting_approval"

    resume = await rig.client.post(
        "/api/v1/rag/threads/shared-thread/resume",
        headers=auth_header(**B),
        json={"approved": True},
    )
    rewind = await rig.client.post(
        "/api/v1/rag/threads/shared-thread/rewind",
        headers=auth_header(**B),
        json={"checkpoint_id": "anything"},
    )
    checkpoints = await rig.client.get(
        "/api/v1/rag/threads/shared-thread/checkpoints", headers=auth_header(**B)
    )
    for response in (resume, rewind, checkpoints):
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "THREAD_NOT_FOUND"
    # the owner's thread is untouched by B's attempts
    still = await rig.client.get(
        "/api/v1/rag/threads/shared-thread/checkpoints", headers=auth_header(**A)
    )
    assert still.status_code == 200 and still.json()["checkpoints"]


async def test_unknown_thread_is_indistinguishable_from_foreign_thread(rig: ApiRig) -> None:
    response = await rig.client.get(
        "/api/v1/rag/threads/never-existed/checkpoints", headers=auth_header(**A)
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "THREAD_NOT_FOUND"


async def test_foreign_checkpoint_id_is_not_reachable(rig: ApiRig) -> None:
    """B holds a real thread of its own with the same external id; A's checkpoint id is
    looked up inside B's thread only, so it does not exist there."""
    await rig.seed(HIGH_CONFIDENCE_DOC, headers=auth_header(**A))
    await ask(rig, HIGH_CONFIDENCE_QUESTION, "t1", **A)
    a_checkpoint = (
        await rig.client.get("/api/v1/rag/threads/t1/checkpoints", headers=auth_header(**A))
    ).json()["checkpoints"][0]["checkpoint_id"]

    await rig.seed(HIGH_CONFIDENCE_DOC, headers=auth_header(**B))
    await ask(rig, HIGH_CONFIDENCE_QUESTION, "t1", **B)
    stolen = await rig.client.post(
        "/api/v1/rag/threads/t1/rewind",
        headers=auth_header(**B),
        json={"checkpoint_id": a_checkpoint},
    )
    assert stolen.status_code in (404, 409)  # never a replay of A's state
    assert stolen.json()["error"]["code"] != "INTERNAL_ERROR"


async def test_same_thread_id_in_another_tenant_sees_no_history(make_rig) -> None:
    chat = ScriptedChatModel()
    rig = await make_rig(chat=chat)
    await rig.seed(HIGH_CONFIDENCE_DOC, headers=auth_header(**A))
    await rig.seed(HIGH_CONFIDENCE_DOC, headers=auth_header(**B))
    a_question = HIGH_CONFIDENCE_QUESTION + " (tenant a marker zzqa)"
    assert (await ask(rig, a_question, "t1", **A)).json()["status"] == "answered"
    calls_before = len(chat.calls)

    b_reply = await ask(rig, HIGH_CONFIDENCE_QUESTION, "t1", **B)
    assert b_reply.json()["status"] == "answered"
    b_prompts = chat.calls[calls_before:]
    assert b_prompts, "tenant b's turn must have reached the model"
    assert all("zzqa" not in str(m.content) for call in b_prompts for m in call)

    b_checkpoints = (
        await rig.client.get("/api/v1/rag/threads/t1/checkpoints", headers=auth_header(**B))
    ).json()
    assert b_checkpoints["thread_id"] == "t1"  # external id, never tenant-prefixed
    assert all("zzqa" not in (c["question"] or "") for c in b_checkpoints["checkpoints"])
    assert "tenant-" not in str(b_checkpoints)


async def test_same_tenant_other_user_gets_404_and_sees_no_history(make_rig) -> None:
    chat = ScriptedChatModel()
    rig = await make_rig(chat=chat)
    owner = {"tenant_id": "tenant-a", "user_id": "alice"}
    peer = {"tenant_id": "tenant-a", "user_id": "bob"}
    await rig.seed(LOW_CONFIDENCE_DOC, headers=auth_header(**owner))
    assert (await ask(rig, LOW_CONFIDENCE_QUESTION, "pair", **owner)).json()[
        "status"
    ] == "awaiting_approval"

    resume = await rig.client.post(
        "/api/v1/rag/threads/pair/resume", headers=auth_header(**peer), json={"approved": True}
    )
    rewind = await rig.client.post(
        "/api/v1/rag/threads/pair/rewind",
        headers=auth_header(**peer),
        json={"checkpoint_id": "anything"},
    )
    checkpoints = await rig.client.get(
        "/api/v1/rag/threads/pair/checkpoints", headers=auth_header(**peer)
    )
    for response in (resume, rewind, checkpoints):
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "THREAD_NOT_FOUND"
    mine = await rig.client.get(
        "/api/v1/rag/threads/pair/checkpoints", headers=auth_header(**owner)
    )
    assert mine.status_code == 200 and mine.json()["checkpoints"]

    # the peer querying the same external id starts a fresh thread with no history
    calls_before = len(chat.calls)
    await ask(rig, HIGH_CONFIDENCE_QUESTION + " peer", "pair", **peer)
    prompts = chat.calls[calls_before:]
    assert all(LOW_CONFIDENCE_QUESTION not in str(m.content) for call in prompts for m in call)
    peer_cps = (
        await rig.client.get("/api/v1/rag/threads/pair/checkpoints", headers=auth_header(**peer))
    ).json()
    assert peer_cps["thread_id"] == "pair"
    assert all(
        LOW_CONFIDENCE_QUESTION not in (c["question"] or "") for c in peer_cps["checkpoints"]
    )


async def test_owner_can_resume_and_foreign_resume_leaves_it_pending(rig: ApiRig) -> None:
    await rig.seed(LOW_CONFIDENCE_DOC, headers=auth_header(**A))
    await ask(rig, LOW_CONFIDENCE_QUESTION, "pending", **A)
    await rig.client.post(
        "/api/v1/rag/threads/pending/resume", headers=auth_header(**B), json={"approved": False}
    )
    owner = await rig.client.post(
        "/api/v1/rag/threads/pending/resume", headers=auth_header(**A), json={"approved": False}
    )
    assert owner.status_code == 200
    assert owner.json()["status"] == "declined"
    assert owner.json()["answer"] is None


async def test_invalid_thread_id_is_a_422_not_a_prefix_spoof(rig: ApiRig) -> None:
    response = await rig.client.get(
        "/api/v1/rag/threads/tenant-a:t1/checkpoints", headers=auth_header(**B)
    )
    assert response.status_code == 422


def test_graph_config_is_built_only_in_harness_context() -> None:
    """Chokepoint gate: the word appears in exactly one source file."""
    offenders = sorted(
        str(path.relative_to(SRC_ROOT))
        for path in SRC_ROOT.rglob("*.py")
        if "configurable" in path.read_text(encoding="utf-8")
    )
    assert offenders == ["harness/context.py"]
