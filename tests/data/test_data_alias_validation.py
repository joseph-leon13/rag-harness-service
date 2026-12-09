"""Configured aliases are checked against the Gateway at startup (V6): a missing alias is a boot
failure naming the SETTING and the alias, not a 422 on a request or a failed ingest job.

The service has no catalog or alias kind of its own: the Gateway lists the aliases a key may use
(/v1/models) and the lifespan compares the configured roles against that list.
"""

import pytest

from rag_harness_service.container import create_app
from rag_harness_service.core.exceptions import ConfigurationError
from tests.fakes import make_settings
from tests.gatewaymock import DEFAULT_ALIASES, MockGateway, make_provider


async def start(gateway: MockGateway, **settings):
    app = create_app(make_settings(**settings), model_provider=make_provider(gateway, **settings))
    async with app.router.lifespan_context(app):
        pass


async def test_the_default_aliases_are_all_offered_by_a_normal_gateway():
    await start(MockGateway())


async def test_a_judge_alias_and_extra_aliases_are_checked_when_configured():
    gateway = MockGateway(aliases=(*DEFAULT_ALIASES, "judge", "extra"))

    await start(gateway, eval_judge_alias="judge", chat_aliases_allowed=("extra",))

    sent = [seen for seen in gateway.seen if seen.path == "/v1/models"]
    assert len(sent) == 1


@pytest.mark.parametrize(
    ("setting", "alias", "label"),
    [
        ("chat_alias_fast", "no-such-fast", "CHAT_ALIAS_FAST"),
        ("chat_alias_synthesis", "no-such-smart", "CHAT_ALIAS_SYNTHESIS"),
        ("embedding_alias", "no-such-embed", "EMBEDDING_ALIAS"),
        ("eval_judge_alias", "no-such-judge", "EVAL_JUDGE_ALIAS"),
        ("chat_aliases_allowed", ("no-such-extra",), "CHAT_ALIASES_ALLOWED[no-such-extra]"),
    ],
)
async def test_each_missing_alias_is_refused_naming_the_setting_and_the_alias(
    setting, alias, label
):
    with pytest.raises(ConfigurationError) as raised:
        await start(MockGateway(), **{setting: alias})

    text = raised.value.message
    shown = alias[0] if isinstance(alias, tuple) else alias
    assert f"{label}='{shown}'" in text
    assert "Offered: embed, fast, smart." in text  # what the Gateway does offer


async def test_every_missing_alias_is_listed_together():
    with pytest.raises(ConfigurationError) as raised:
        await start(
            MockGateway(),
            chat_alias_fast="bad-fast",
            chat_alias_synthesis="bad-smart",
            embedding_alias="bad-embed",
            eval_judge_alias="bad-judge",
        )

    for alias in ("bad-fast", "bad-smart", "bad-embed", "bad-judge"):
        assert alias in raised.value.message


async def test_an_alias_the_key_may_not_use_is_missing_like_any_other():
    # /v1/models lists only what the key may call: a real alias outside the key policy is absent
    with pytest.raises(ConfigurationError, match="EMBEDDING_ALIAS='embed'"):
        await start(MockGateway(aliases=("fast", "smart")))
