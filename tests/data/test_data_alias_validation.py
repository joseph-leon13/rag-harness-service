"""Model aliases are validated at startup: a bad alias is a boot failure, not a 422 on requests."""

import pytest

from rag_harness_service.container import build_container, create_app
from rag_harness_service.core.exceptions import ConfigurationError
from rag_harness_service.gateway.validation import validate_model_aliases
from tests.fakes import FakeModelProvider, make_settings


def test_default_aliases_resolve_against_the_fake_provider() -> None:
    validate_model_aliases(make_settings(), FakeModelProvider())


def test_a_resolvable_judge_alias_is_accepted_and_none_is_skipped() -> None:
    validate_model_aliases(make_settings(eval_judge_alias="judge"), FakeModelProvider())
    validate_model_aliases(make_settings(eval_judge_alias=None), FakeModelProvider())


@pytest.mark.parametrize(
    ("setting", "alias", "setting_label"),
    [
        ("chat_alias_fast", "no-such-fast", "CHAT_ALIAS_FAST"),
        ("chat_alias_synthesis", "no-such-smart", "CHAT_ALIAS_SYNTHESIS"),
        ("embedding_alias", "no-such-embed", "EMBEDDING_ALIAS"),
        ("eval_judge_alias", "no-such-judge", "EVAL_JUDGE_ALIAS"),
    ],
)
def test_each_unknown_alias_is_refused_naming_the_setting_and_the_alias(
    setting: str, alias: str, setting_label: str
) -> None:
    settings = make_settings(**{setting: alias})

    with pytest.raises(ConfigurationError) as raised:
        validate_model_aliases(settings, FakeModelProvider())

    assert alias in raised.value.message
    assert setting_label in raised.value.message


def test_every_bad_alias_is_listed_together() -> None:
    settings = make_settings(
        chat_alias_fast="bad-fast",
        chat_alias_synthesis="bad-smart",
        embedding_alias="bad-embed",
        eval_judge_alias="bad-judge",
    )

    with pytest.raises(ConfigurationError) as raised:
        validate_model_aliases(settings, FakeModelProvider())

    for alias in ("bad-fast", "bad-smart", "bad-embed", "bad-judge"):
        assert alias in raised.value.message


def test_an_alias_of_the_wrong_kind_is_refused() -> None:
    # "embed" is an embedding alias: configuring it as the fast CHAT alias must not pass.
    settings = make_settings(chat_alias_fast="embed")

    with pytest.raises(ConfigurationError, match="CHAT_ALIAS_FAST='embed'"):
        validate_model_aliases(settings, FakeModelProvider())

    # ...and a chat alias is not an embedding alias.
    with pytest.raises(ConfigurationError, match="EMBEDDING_ALIAS='fast'"):
        validate_model_aliases(make_settings(embedding_alias="fast"), FakeModelProvider())


def test_create_app_and_build_container_refuse_an_unknown_alias_at_startup() -> None:
    settings = make_settings(embedding_alias="nope")

    with pytest.raises(ConfigurationError, match="nope"):
        build_container(settings, model_provider=FakeModelProvider())
    with pytest.raises(ConfigurationError, match="nope"):
        create_app(settings, model_provider=FakeModelProvider())


def test_the_real_gateway_default_aliases_resolve() -> None:
    # main.py builds the app with the real provider at import: the shipped defaults must be valid.
    from rag_harness_service.gateway.client import GatewayModelProvider

    validate_model_aliases(make_settings(), GatewayModelProvider(make_settings()))
