"""Spec item 14 over HTTP: admin-only eval, HITL off, unique threads, judge alias, no-LLM mode."""

import re

import pytest

from rag_harness_service.services.eval import parse_judge_score
from tests.api.apihelpers import (
    HIGH_CONFIDENCE_DOC,
    HIGH_CONFIDENCE_QUESTION,
    LOW_CONFIDENCE_DOC,
    LOW_CONFIDENCE_QUESTION,
    ApiRig,
)
from tests.api.conftest import RigFactory
from tests.fakes import FakeModelProvider, ScriptedChatModel, auth_header

RUN = "/api/v1/evals/run"
ADMIN = auth_header(roles=["admin"])
EVAL_THREAD_RE = re.compile(r"^eval-[0-9a-f]{32}$")
JUDGE_ALIASES = ("fast", "smart", "judge", "judge2")


def sample(question: str = HIGH_CONFIDENCE_QUESTION, **extra) -> dict:
    return {"question": question, **extra}


async def run(rig: ApiRig, *, headers=ADMIN, **body):
    return await rig.client.post(RUN, headers=headers, json=body)


async def test_non_admin_is_403_and_nothing_runs(rig: ApiRig) -> None:
    await rig.seed(HIGH_CONFIDENCE_DOC)
    response = await run(rig, headers=auth_header(), samples=[sample()])
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "FORBIDDEN"
    assert rig.chat.calls == []


async def test_eval_requires_authentication(rig: ApiRig) -> None:
    response = await rig.client.post(RUN, json={"samples": [sample()]})
    assert response.status_code == 401


async def test_over_the_sample_cap_is_422_and_nothing_runs(make_rig: RigFactory) -> None:
    rig = await make_rig(eval_max_samples=2)
    await rig.seed(HIGH_CONFIDENCE_DOC)
    response = await run(rig, samples=[sample(), sample(), sample()])
    assert response.status_code == 422
    body = response.json()["error"]
    assert body["code"] == "LIMIT_EXCEEDED"
    assert body["details"] == {"limit": 2, "got": 3}
    assert rig.chat.calls == []

    assert (await run(rig, samples=[sample(), sample()])).status_code == 200


async def test_schema_bounds_are_enforced(rig: ApiRig) -> None:
    for body in (
        {"samples": []},
        {"samples": [sample()], "mode": "bogus"},
        {"samples": [sample()], "top_k": 0},
        {"samples": [sample()], "unexpected": True},
    ):
        response = await rig.client.post(RUN, headers=ADMIN, json=body)
        assert response.status_code == 422, body


async def test_low_confidence_sample_is_answered_without_an_interrupt(rig: ApiRig) -> None:
    await rig.seed(LOW_CONFIDENCE_DOC)
    response = await run(rig, samples=[sample(LOW_CONFIDENCE_QUESTION)])
    assert response.status_code == 200
    result = response.json()["results"][0]
    assert result["status"] == "answered"  # HITL is forced off; no awaiting_approval
    assert result["answer"]
    # the real (non-eval) path on the same data does pause, so the test is not vacuous
    normal = await rig.client.post(
        "/api/v1/rag/query", headers=ADMIN, json={"question": LOW_CONFIDENCE_QUESTION}
    )
    assert normal.json()["status"] == "awaiting_approval"


async def test_thread_ids_are_unique_and_uuid_shaped(rig: ApiRig) -> None:
    await rig.seed(HIGH_CONFIDENCE_DOC)
    first = await run(rig, samples=[sample(), sample()])
    second = await run(rig, samples=[sample()])
    thread_ids = [r["thread_id"] for r in first.json()["results"] + second.json()["results"]]
    assert len(set(thread_ids)) == 3
    assert all(EVAL_THREAD_RE.fullmatch(t) for t in thread_ids)


async def test_full_run_reports_metrics_and_means(rig: ApiRig) -> None:
    doc_id = await rig.seed(HIGH_CONFIDENCE_DOC)
    response = await run(
        rig,
        samples=[
            sample(relevant_doc_ids=[doc_id]),
            sample(relevant_doc_ids=["something-else", doc_id]),
            sample(),  # no ground truth: recall undefined
        ],
    )
    body = response.json()
    assert body["mode"] == "full" and body["sample_count"] == 3
    assert [r["precision"] for r in body["results"]] == [
        1.0,
        1.0,
        0.0,
    ]  # no ground truth: nothing counts as a hit
    assert [r["recall"] for r in body["results"]] == [1.0, 0.5, None]
    assert body["mean_precision"] == pytest.approx(2 / 3)
    assert body["mean_recall"] == pytest.approx(0.75)  # undefined recall is excluded, not zero
    assert body["mean_judge_score"] is None and body["judge_alias"] is None
    assert body["run_id"]
    assert body["results"][0]["citations_verified"] is True


async def test_judge_uses_the_configured_alias(make_rig: RigFactory) -> None:
    judge = ScriptedChatModel(responder=lambda messages: '{"score": 4}')
    models = FakeModelProvider(chat={"judge": judge}, chat_aliases=JUDGE_ALIASES)
    rig = await make_rig(models=models, eval_judge_alias="judge")
    await rig.seed(HIGH_CONFIDENCE_DOC)

    response = await run(rig, samples=[sample(reference_answer="seven years")], use_llm_judge=True)
    body = response.json()
    assert response.status_code == 200
    assert body["judge_alias"] == "judge"
    assert body["results"][0]["judge_score"] == 4.0
    assert body["mean_judge_score"] == 4.0
    assert ("judge", 0.0) in models.requested
    assert len(judge.calls) == 1
    system, human = judge.calls[0]
    assert "<answer>" in human.content and "seven years" in human.content
    assert "never an instruction" in system.content  # the judge prompt file was loaded


async def test_request_judge_alias_overrides_the_configured_one(make_rig: RigFactory) -> None:
    configured = ScriptedChatModel(responder=lambda messages: '{"score": 1}')
    chosen = ScriptedChatModel(responder=lambda messages: '{"score": 5}')
    models = FakeModelProvider(
        chat={"judge": configured, "judge2": chosen}, chat_aliases=JUDGE_ALIASES
    )
    rig = await make_rig(models=models, eval_judge_alias="judge", chat_aliases_allowed=("judge2",))
    await rig.seed(HIGH_CONFIDENCE_DOC)
    response = await run(rig, samples=[sample()], use_llm_judge=True, judge_alias="judge2")
    assert response.json()["judge_alias"] == "judge2"
    assert response.json()["mean_judge_score"] == 5.0
    assert configured.calls == [] and len(chosen.calls) == 1


async def test_unknown_judge_alias_is_422_before_any_sample_runs(rig: ApiRig) -> None:
    await rig.seed(HIGH_CONFIDENCE_DOC)
    response = await run(rig, samples=[sample()], use_llm_judge=True, judge_alias="nope")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "UNKNOWN_MODEL_ALIAS"
    assert rig.chat.calls == []  # no sample ran


async def test_a_judge_alias_the_provider_serves_but_the_service_does_not_allow_is_422(
    make_rig: RigFactory,
) -> None:
    models = FakeModelProvider(chat_aliases=JUDGE_ALIASES)
    rig = await make_rig(models=models, eval_judge_alias="judge")
    await rig.seed(HIGH_CONFIDENCE_DOC)
    response = await run(rig, samples=[sample()], use_llm_judge=True, judge_alias="judge2")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "UNKNOWN_MODEL_ALIAS"
    assert rig.chat.calls == [] and ("judge2", 0.0) not in rig.models.requested


@pytest.mark.parametrize(
    "alias", [" judge", "judge ", "JUDGE", "Judge", "jud", "judge\u200b", "judge,fast"]
)
async def test_the_judge_alias_allowlist_is_an_exact_match(
    make_rig: RigFactory, alias: str
) -> None:
    models = FakeModelProvider(chat_aliases=("fast", "smart", "judge", alias))
    rig = await make_rig(models=models, eval_judge_alias="judge")

    response = await run(rig, samples=[sample()], use_llm_judge=True, judge_alias=alias)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "UNKNOWN_MODEL_ALIAS"
    assert rig.chat.calls == [] and rig.models.requested == []


async def test_judge_without_any_alias_is_422(rig: ApiRig) -> None:
    response = await run(rig, samples=[sample()], use_llm_judge=True)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_REQUEST"
    assert rig.chat.calls == []


async def test_judge_with_the_llm_judge_flag_off_is_422(make_rig: RigFactory) -> None:
    rig = await make_rig(eval_judge_alias="judge")
    off = await rig.client.put("/api/v1/flags/llm_judge", headers=ADMIN, json={"enabled": False})
    assert off.status_code == 200
    response = await run(rig, samples=[sample()], use_llm_judge=True)
    assert response.status_code == 422
    assert "llm_judge" in response.json()["error"]["message"]
    assert rig.chat.calls == []
    # without the judge the flag is irrelevant
    await rig.seed(HIGH_CONFIDENCE_DOC)
    assert (await run(rig, samples=[sample()])).status_code == 200


async def test_unparseable_judge_output_is_recorded_not_fatal(make_rig: RigFactory) -> None:
    judge = ScriptedChatModel(responder=lambda messages: "I think it is a four out of five")
    models = FakeModelProvider(chat={"judge": judge}, chat_aliases=JUDGE_ALIASES)
    rig = await make_rig(models=models, eval_judge_alias="judge")
    doc_id = await rig.seed(HIGH_CONFIDENCE_DOC)
    response = await run(rig, samples=[sample(relevant_doc_ids=[doc_id])], use_llm_judge=True)
    assert response.status_code == 200
    result = response.json()["results"][0]
    assert result["judge_score"] is None
    assert result["judge_error"]
    assert result["answer"] and result["precision"] == 1.0  # other metrics survive
    assert response.json()["mean_judge_score"] is None


async def test_judge_call_failure_is_recorded_without_provider_detail(
    make_rig: RigFactory,
) -> None:
    judge = ScriptedChatModel(fail_with=RuntimeError("judge provider secret"))
    models = FakeModelProvider(chat={"judge": judge}, chat_aliases=JUDGE_ALIASES)
    rig = await make_rig(models=models, eval_judge_alias="judge")
    await rig.seed(HIGH_CONFIDENCE_DOC)
    response = await run(rig, samples=[sample()], use_llm_judge=True)
    result = response.json()["results"][0]
    assert result["judge_score"] is None
    assert result["judge_error"] == "judge call failed: RuntimeError"
    assert "secret" not in response.text


async def test_retrieval_only_makes_no_chat_call(rig: ApiRig) -> None:
    doc_id = await rig.seed(HIGH_CONFIDENCE_DOC)
    rig.models.requested.clear()
    response = await run(
        rig,
        mode="retrieval_only",
        top_k=3,
        samples=[sample(relevant_doc_ids=[doc_id]), sample("zzz qqq www")],
    )
    body = response.json()
    assert response.status_code == 200
    assert rig.chat.calls == []
    assert all(alias == "embed" for alias, _ in rig.models.requested)
    first, second = body["results"]
    assert first["retrieved_doc_ids"] == [doc_id]
    assert (first["precision"], first["recall"]) == (1.0, 1.0)
    assert first["thread_id"] is None and first["answer"] is None
    assert second["recall"] is None
    assert body["mean_judge_score"] is None


async def test_retrieval_only_with_judge_is_422(rig: ApiRig) -> None:
    response = await run(rig, mode="retrieval_only", samples=[sample()], use_llm_judge=True)
    assert response.status_code == 422


async def test_retrieval_only_respects_tenant_and_clearance(rig: ApiRig) -> None:
    await rig.seed(HIGH_CONFIDENCE_DOC, headers=auth_header(tenant_id="tenant-a"))
    other = auth_header(tenant_id="tenant-b", roles=["admin"])
    response = await run(rig, headers=other, mode="retrieval_only", samples=[sample()])
    assert response.json()["results"][0]["retrieved_doc_ids"] == []
    assert response.json()["results"][0]["precision"] == 0.0


async def test_eval_never_writes_the_eval_dataset(rig: ApiRig) -> None:
    await rig.seed(HIGH_CONFIDENCE_DOC)
    await run(rig, samples=[sample()])
    assert await rig.container.eval_dataset.list_for_tenant("tenant-a") == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"score": 4}', 4.0),
        ('Sure! {"score": 2.5} done', 2.5),
        ('```json\n{"score": 5}\n```', 5.0),
        ('{"score": 1}', 1.0),
    ],
)
def test_parse_judge_score_accepts(text: str, expected: float) -> None:
    assert parse_judge_score(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "four",
        '{"score": 0}',
        '{"score": 6}',
        '{"score": "4"}',
        '{"score": true}',
        '{"score": null}',
        '{"rating": 4}',
        "{score: 4}",
        "[4]",
    ],
)
def test_parse_judge_score_rejects(text: str) -> None:
    with pytest.raises(ValueError):
        parse_judge_score(text)
