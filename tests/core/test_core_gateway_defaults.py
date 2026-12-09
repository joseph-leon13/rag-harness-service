"""The Settings defaults against the Gateway config: every alias the service calls by default exists
in docker/litellm/config.yaml, with the `mode` of the role it is used for (GATEWAY-PLAN D2), and
both shipped keys may use it.

The Gateway enforces the mode per alias (`enforce_supported_endpoints`), so a default that pointed
a chat role at an embedding alias would only fail at the first call; this static test fails first.
"""

from pathlib import Path

import pytest
import yaml

from rag_harness_service.core.config import Settings

ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "docker" / "litellm" / "config.yaml").read_text(encoding="utf-8"))
KEYS = yaml.safe_load((ROOT / "docker" / "litellm" / "keys.yaml").read_text(encoding="utf-8"))
MODES = {entry["model_name"]: entry["model_info"]["mode"] for entry in CONFIG["model_list"]}


def defaults() -> Settings:
    return Settings(_env_file=None)


def test_the_default_chat_roles_are_chat_aliases_of_the_config() -> None:
    settings = defaults()

    for alias in (settings.chat_alias_fast, settings.chat_alias_synthesis):
        assert MODES.get(alias) == "chat", f"{alias!r} is not a chat alias in config.yaml"


def test_the_default_embedding_alias_is_an_embedding_alias_of_the_config() -> None:
    assert defaults().embedding_alias == "embed"
    assert MODES.get("embed") == "embedding"


def test_the_required_aliases_by_setting_have_the_mode_of_their_role() -> None:
    settings = defaults()

    for setting, alias in settings.required_aliases.items():
        expected = "embedding" if setting == "EMBEDDING_ALIAS" else "chat"
        assert MODES.get(alias) == expected, f"{setting}={alias!r}"


@pytest.mark.parametrize("key", KEYS["keys"], ids=lambda key: key["name"])
def test_every_shipped_key_may_use_every_default_alias(key) -> None:
    for alias in defaults().required_aliases.values():
        assert alias in key["models"], f"key {key['name']} lacks {alias!r}"


def test_smart_may_be_the_same_model_as_fast_but_stays_its_own_alias() -> None:
    # Owner 2026-12-08: the local profile points `smart` and `fast` at one model. They are still
    # two aliases, so a later split of the roles is a Gateway config edit, not a code change.
    assert {"fast", "smart"} <= set(MODES)
    names = [entry["model_name"] for entry in CONFIG["model_list"]]
    assert len(names) == len(set(names))


def test_the_default_timeouts_leave_the_gateway_timeout_below_the_client_timeout() -> None:
    gateway_timeout = CONFIG["litellm_settings"]["request_timeout"]

    assert gateway_timeout < defaults().model_timeout_seconds
