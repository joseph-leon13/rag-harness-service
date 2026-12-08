"""GatewayModelProvider: caching, error handling, GovCloud FIPS through botocore, overrides."""

import pytest
from botocore.config import Config
from langchain_aws import BedrockEmbeddings, ChatBedrockConverse
from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from rag_harness_service.core.exceptions import ConfigurationError, UnknownModelAliasError
from rag_harness_service.gateway.client import GatewayModelProvider, bedrock_client_config
from rag_harness_service.gateway.types import ModelKind
from tests.fakes import ScriptedChatModel, make_settings

GOV = {"aws_partition": "aws-us-gov"}


def counting_provider(monkeypatch, **settings_overrides):
    provider = GatewayModelProvider(make_settings(**settings_overrides))
    built = []

    def fake_build(alias, temperature):
        built.append((alias, temperature))
        return ScriptedChatModel()

    monkeypatch.setattr(provider, "_build_chat", fake_build)
    return provider, built


def test_same_alias_and_temperature_returns_same_object(monkeypatch):
    provider, built = counting_provider(monkeypatch)

    first = provider.chat("smart", temperature=0.2)
    second = provider.chat("smart", temperature=0.2)

    assert first is second
    assert built == [("smart", 0.2)]


def test_temperature_is_rounded_to_three_places_for_the_cache_key(monkeypatch):
    provider, built = counting_provider(monkeypatch)

    assert provider.chat("smart", temperature=0.2) is provider.chat("smart", temperature=0.2000004)
    assert len(built) == 1


def test_different_temperature_or_alias_returns_different_object(monkeypatch):
    provider, built = counting_provider(monkeypatch)

    warm = provider.chat("smart", temperature=0.7)
    cold = provider.chat("smart")
    other = provider.chat("fast")

    assert len({id(warm), id(cold), id(other)}) == 3
    assert len(built) == 3


def test_unknown_alias_raises_and_is_not_cached(monkeypatch):
    provider, built = counting_provider(monkeypatch)

    for _ in range(2):
        with pytest.raises(UnknownModelAliasError):
            provider.chat("nope")
    assert built == []
    # The provider still works afterwards.
    assert provider.chat("smart") is provider.chat("smart")


def test_embedding_alias_as_chat_alias_is_rejected(monkeypatch):
    provider, _ = counting_provider(monkeypatch)

    with pytest.raises(UnknownModelAliasError):
        provider.chat("embed")
    with pytest.raises(UnknownModelAliasError):
        provider.embeddings("smart")


def test_embeddings_are_cached_per_alias():
    provider = GatewayModelProvider(make_settings())

    first = provider.embeddings("embed")

    assert isinstance(first, Embeddings)
    assert provider.embeddings("embed") is first


def test_the_current_provider_refuses_dimensions_instead_of_dropping_them():
    provider = GatewayModelProvider(make_settings())

    with pytest.raises(ConfigurationError, match="EMBEDDING_DIMENSIONS"):
        provider.embeddings("embed", dimensions=8)
    assert provider.embeddings("embed", dimensions=None) is provider.embeddings("embed")


def test_resolve_delegates_to_router():
    route = GatewayModelProvider(make_settings()).resolve("embed", ModelKind.EMBEDDING)

    assert route.alias == "embed" and route.kind is ModelKind.EMBEDDING


def test_client_config_enables_fips_only_for_govcloud():
    gov = bedrock_client_config(make_settings(**GOV))
    commercial = bedrock_client_config(make_settings())

    assert isinstance(gov, Config)
    assert gov.use_fips_endpoint is True
    assert commercial.use_fips_endpoint is False
    assert gov.region_name == "us-gov-west-1"
    assert gov.retries == {"mode": "standard", "total_max_attempts": 3}
    assert (gov.connect_timeout, gov.read_timeout) == (10, 60.0)


def test_govcloud_chat_client_resolves_a_fips_endpoint_offline():
    # Real ChatBedrockConverse, constructed offline: botocore's endpoint rules pick the FIPS
    # host. If this fails the region has no FIPS variant: do not paper over it (README gap).
    model = GatewayModelProvider(make_settings(**GOV)).chat("smart")

    assert isinstance(model, ChatBedrockConverse)
    assert model.client.meta.config.use_fips_endpoint is True
    assert "fips" in model.client.meta.endpoint_url


def test_govcloud_embedding_client_resolves_a_fips_endpoint_offline():
    embeddings = GatewayModelProvider(make_settings(**GOV)).embeddings("embed")

    assert isinstance(embeddings, BedrockEmbeddings)
    assert embeddings.client.meta.config.use_fips_endpoint is True
    assert "fips" in embeddings.client.meta.endpoint_url


def test_commercial_chat_client_does_not_use_fips():
    model = GatewayModelProvider(make_settings()).chat("smart")

    assert "fips" not in model.client.meta.endpoint_url
    assert not model.client.meta.config.use_fips_endpoint


def test_endpoint_override_url_is_honoured():
    url = "https://bedrock.override.example.test"
    provider = GatewayModelProvider(make_settings(**GOV, bedrock_endpoint_url=url))

    assert provider.chat("smart").client.meta.endpoint_url == url
    assert provider.embeddings("embed").client.meta.endpoint_url == url


def test_no_hard_coded_endpoint_in_gateway_sources():
    import rag_harness_service.gateway.client as client_module

    source = open(client_module.__file__, encoding="utf-8").read()

    assert "amazonaws.com" not in source


def test_litellm_backend_builds_openai_compatible_clients():
    settings = make_settings(
        gateway_backend="litellm", litellm_base_url="http://proxy.test/v1", litellm_api_key="k"
    )
    provider = GatewayModelProvider(settings)

    chat = provider.chat("smart", temperature=0.1)
    embeddings = provider.embeddings("embed")

    assert isinstance(chat, ChatOpenAI)
    assert chat.model_name == provider.resolve("smart", ModelKind.CHAT).model_id
    assert chat.temperature == 0.1
    assert isinstance(embeddings, OpenAIEmbeddings)
    assert embeddings.check_embedding_ctx_length is False
