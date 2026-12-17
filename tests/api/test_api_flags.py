"""Spec item 7 over HTTP: allowlisted flags, platform-only toggle, effect on the next query."""

from tests.api.apihelpers import LOW_CONFIDENCE_DOC, LOW_CONFIDENCE_QUESTION, ApiRig
from tests.fakes import auth_header

PLATFORM_ADMIN = auth_header(roles=["platform_admin"])
URL = "/api/v1/flags"


async def test_list_flags_defaults_all_on(rig: ApiRig) -> None:
    response = await rig.client.get(URL, headers=auth_header())
    assert response.json() == {
        "flags": {
            "hitl_low_confidence": True,
            "history_compaction": True,
            "llm_judge": True,
            "retrieval_lexical": True,
            "retrieval_identifier": True,
            "retrieval_diversity": True,
        }
    }


async def test_a_caller_without_the_platform_action_cannot_toggle(rig: ApiRig) -> None:
    response = await rig.client.put(
        f"{URL}/hitl_low_confidence", headers=auth_header(), json={"enabled": False}
    )
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "FORBIDDEN"
    flags = (await rig.client.get(URL, headers=auth_header())).json()["flags"]
    assert flags["hitl_low_confidence"] is True


async def test_a_tenant_admin_cannot_toggle(rig: ApiRig) -> None:
    response = await rig.client.put(
        f"{URL}/llm_judge", headers=auth_header(roles=["admin"]), json={"enabled": False}
    )
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "FORBIDDEN"
    flags = (await rig.client.get(URL, headers=auth_header())).json()["flags"]
    assert flags["llm_judge"] is True


async def test_an_editor_cannot_toggle(rig: ApiRig) -> None:
    response = await rig.client.put(
        f"{URL}/llm_judge", headers=auth_header(roles=["editor"]), json={"enabled": False}
    )
    assert response.status_code == 403


async def test_a_platform_admin_can_read_the_flags(rig: ApiRig) -> None:
    assert (await rig.client.get(URL, headers=PLATFORM_ADMIN)).status_code == 200


async def test_unknown_flag_is_404_for_platform_admin(rig: ApiRig) -> None:
    response = await rig.client.put(
        f"{URL}/not_a_flag", headers=PLATFORM_ADMIN, json={"enabled": True}
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "UNKNOWN_FLAG"


async def test_a_caller_who_may_not_write_gets_403_before_flag_lookup(rig: ApiRig) -> None:
    response = await rig.client.put(
        f"{URL}/not_a_flag", headers=auth_header(), json={"enabled": True}
    )
    assert (
        response.status_code == 403
    )  # flag existence is not probeable by callers who may not write


async def test_toggle_requires_a_strict_boolean(rig: ApiRig) -> None:
    for payload in ({"enabled": "false"}, {"enabled": 0}, {}, {"enabled": True, "extra": 1}):
        response = await rig.client.put(f"{URL}/llm_judge", headers=PLATFORM_ADMIN, json=payload)
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "VALIDATION_ERROR"


async def test_toggle_requires_authentication(rig: ApiRig) -> None:
    response = await rig.client.put(f"{URL}/llm_judge", json={"enabled": False})
    assert response.status_code == 401


async def test_platform_admin_toggle_returns_snapshot_and_persists(rig: ApiRig) -> None:
    response = await rig.client.put(
        f"{URL}/llm_judge", headers=PLATFORM_ADMIN, json={"enabled": False}
    )
    assert response.status_code == 200
    assert response.json()["flags"]["llm_judge"] is False
    assert (await rig.client.get(URL, headers=auth_header())).json()["flags"]["llm_judge"] is False


async def test_platform_admin_toggle_disables_hitl_for_the_next_query(rig: ApiRig) -> None:
    await rig.seed(LOW_CONFIDENCE_DOC)
    before = await rig.client.post(
        "/api/v1/rag/query",
        headers=auth_header(),
        json={"question": LOW_CONFIDENCE_QUESTION, "thread_id": "before"},
    )
    assert before.json()["status"] == "awaiting_approval"
    assert before.json()["interrupt"]["kind"] == "low_confidence_review"

    toggled = await rig.client.put(
        f"{URL}/hitl_low_confidence", headers=PLATFORM_ADMIN, json={"enabled": False}
    )
    assert toggled.status_code == 200

    after = await rig.client.post(
        "/api/v1/rag/query",
        headers=auth_header(),
        json={"question": LOW_CONFIDENCE_QUESTION, "thread_id": "after"},
    )
    assert after.json()["status"] == "answered"
    assert after.json()["interrupt"] is None
