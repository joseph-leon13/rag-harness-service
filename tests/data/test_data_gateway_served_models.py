"""Which real model served each alias, recorded from the Gateway response headers."""

import asyncio

import pytest

from rag_harness_service.gateway.served_models import (
    ServedModel,
    record_served_models,
    served_model_from_headers,
)
from tests.gatewaymock import MockGateway, Reply, make_provider, skip_retry_backoff


@pytest.fixture(autouse=True)
def _no_retry_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    skip_retry_backoff(monkeypatch)


async def test_every_alias_used_in_a_record_names_its_real_model():
    provider = make_provider(MockGateway())
    with record_served_models() as record:
        await provider.embeddings("embed").aembed_query("q")
        await provider.chat("fast").ainvoke("hi")
        await asyncio.to_thread(provider.embeddings("embed").embed_query, "sync path")
    assert record.complete_models() == [
        ServedModel("embed", "embed-mock-1", "mock/embed-model"),
        ServedModel("fast", "fast-mock-1", "mock/fast-model"),
    ]


async def test_calls_in_tasks_started_inside_the_record_are_recorded():
    provider = make_provider(MockGateway())
    with record_served_models() as record:
        await asyncio.gather(
            asyncio.create_task(provider.chat("smart").ainvoke("a")),
            asyncio.create_task(provider.embeddings("embed").aembed_query("b")),
        )
    assert [m.alias for m in record.complete_models()] == ["embed", "smart"]


async def test_nothing_is_recorded_outside_a_record_and_records_do_not_leak():
    provider = make_provider(MockGateway())
    await provider.embeddings("embed").aembed_query("before")
    with record_served_models() as record:
        pass
    await provider.embeddings("embed").aembed_query("after")
    assert record.models() == []
    with pytest.raises(ValueError, match="no model response"):
        record.complete_models()


async def test_a_response_without_the_model_headers_makes_the_record_incomplete():
    gateway = MockGateway()
    gateway.script(
        "/chat/completions",
        Reply(
            json={
                "id": "c",
                "object": "chat.completion",
                "created": 1,
                "model": "fast",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "x"},
                        "finish_reason": "stop",
                    }
                ],
            }
        ),
    )
    provider = make_provider(gateway)
    with record_served_models() as record:
        await provider.embeddings("embed").aembed_query("q")
        await provider.chat("fast").ainvoke("hi")
    assert record.unattributed == 1
    with pytest.raises(ValueError, match="did not name"):
        record.complete_models()


async def test_a_failed_response_is_not_recorded():
    gateway = MockGateway()
    gateway.script("/chat/completions", Reply(400, json={"error": {}}))
    provider = make_provider(gateway)
    with record_served_models() as record:
        with pytest.raises(Exception):  # noqa: B017
            await provider.chat("fast").ainvoke("hi")
    assert record.models() == [] and record.unattributed == 0


def test_a_deployment_answering_the_same_alias_twice_is_one_entry_and_two_are_two():
    with record_served_models() as record:
        from rag_harness_service.gateway.served_models import note_response

        for model_id in ("embed-a", "embed-a", "embed-b"):
            note_response(
                200,
                {
                    "x-litellm-model-group": "embed",
                    "x-litellm-model-id": model_id,
                    "x-litellm-model-name": "openai/bge-m3",
                },
            )
    assert [m.model_id for m in record.complete_models()] == ["embed-a", "embed-b"]


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"x-litellm-model-group": "embed", "x-litellm-model-id": "e"},
        {"x-litellm-model-group": "embed", "x-litellm-model-id": "", "x-litellm-model-name": "m"},
        {
            "x-litellm-model-group": "embed",
            "x-litellm-model-id": "e",
            "x-litellm-model-name": "m\n",
        },
        {
            "x-litellm-model-group": "embed",
            "x-litellm-model-id": "e" * 201,
            "x-litellm-model-name": "m",
        },
    ],
)
def test_missing_or_unprintable_model_headers_are_not_a_served_model(headers):
    assert served_model_from_headers(headers) is None


def test_the_recorder_and_the_run_manifest_accept_the_same_values():
    from rag_harness_service.evals import schemas
    from rag_harness_service.gateway import served_models

    assert served_models._SERVED_TEXT_RE.pattern == schemas._SERVED_TEXT_RE.pattern
