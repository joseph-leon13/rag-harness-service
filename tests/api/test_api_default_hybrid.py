"""A default-settings turn on the memory backend runs hybrid retrieval (the service default)."""

from tests.api.apihelpers import HIGH_CONFIDENCE_DOC, HIGH_CONFIDENCE_QUESTION, ApiRig
from tests.fakes import auth_header


async def test_a_default_settings_turn_runs_hybrid_retrieval(rig: ApiRig) -> None:
    assert rig.container.settings.retrieval_lexical_enabled is True
    await rig.seed(HIGH_CONFIDENCE_DOC)

    response = await rig.client.post(
        "/api/v1/rag/query", headers=auth_header(), json={"question": HIGH_CONFIDENCE_QUESTION}
    )

    body = response.json()
    assert response.status_code == 200 and body["status"] == "answered"
    assert "retrieval_hybrid" in body["execution_modes"]
    assert "retrieval_degraded" not in body["execution_modes"]
    assert body["retrieved_doc_ids"]
