"""M2 (KHI-1534): moving from the local models to the cloud models is a configuration change.

A PROFILE is one Gateway config file: the local default (docker/litellm/config.yaml) and the
cloud-shaped example (docker/litellm/config.bedrock.example.yaml). The service knows aliases only.
So two profiles may differ in model ids, api_base, dimensions and where credentials come from, and
in NOTHING else: not the aliases a caller can use, their kind (chat or embedding), the endpoints
each alias serves, the safety settings, or the key policy. The cloud profile has never run (no
cloud account exists); these tests prove the SHAPE, not that Bedrock answers.

`profile_differences` is the contract; the tests show it passes on the real pair and fails on each
kind of change a profile must not make.
"""

import copy
from pathlib import Path
from typing import Any

import pytest

from rag_harness_service.core.config import Settings
from tests.core.test_core_gateway_config import (
    ALLOWED_PARAMS,
    CONFIG_PATH,
    EMBEDDING_ALIAS,
    EXAMPLE_PATH,
    FROZEN_EMBEDDING_ALIASES,
    KEYS_PATH,
    embedding_fingerprint,
    lint_config,
    lint_keys,
    load,
)

PROFILES: dict[str, Path] = {"local": CONFIG_PATH, "bedrock": EXAMPLE_PATH}
SECTIONS = ("litellm_settings", "router_settings", "general_settings")
# The only litellm_params a profile may use (model ids, endpoints, dimensions, credential sources).
PROFILE_PARAMS = {"model", "api_base", "api_key", "aws_region_name", "dimensions"}
EMBEDDING = "<embedding>"


def embedding_aliases_of(config: dict[str, Any]) -> list[str]:
    return [
        entry["model_name"]
        for entry in config["model_list"]
        if entry["model_info"]["mode"] == "embedding"
    ]


def embedding_alias_of(config: dict[str, Any]) -> str:
    (name,) = embedding_aliases_of(config)
    return name


def aliases_of(config: dict[str, Any]) -> dict[str, str]:
    """alias -> mode"""
    return {e["model_name"]: e["model_info"]["mode"] for e in config["model_list"]}


def shape(config: dict[str, Any]) -> dict[str, Any]:
    """Everything a profile must keep identical. The single embedding alias is named `<embedding>`
    because a different embedding model is a different alias (embedding aliases are frozen)."""
    entries: dict[str, Any] = {}
    for entry in config["model_list"]:
        info = entry["model_info"]
        name = EMBEDDING if info["mode"] == "embedding" else entry["model_name"]
        entries[name] = {
            "supported_endpoints": info["supported_endpoints"],
            "enforce_supported_endpoints": info["enforce_supported_endpoints"],
            "model_info_fields": sorted(set(info) - {"id"}),
            "param_names_outside_the_profile_set": sorted(
                set(entry["litellm_params"]) - PROFILE_PARAMS
            ),
        }
    return {
        "top_level": sorted(config),
        "model_count": len(config["model_list"]),
        "entries": entries,
        **{section: config.get(section) for section in SECTIONS},
    }


def profile_differences(base: dict[str, Any], other: dict[str, Any]) -> list[str]:
    """What `other` changes beyond what a profile may change (empty when it changes only that)."""
    out: list[str] = []
    left, right = shape(base), shape(other)
    for field in left:
        if left[field] != right[field]:
            out.append(f"{field} differs")
    if len(embedding_aliases_of(other)) != 1:
        out.append("a profile has exactly one embedding alias")
    elif embedding_alias_of(base) == embedding_alias_of(other):
        out.append(
            "the embedding alias is the same name: another embedding model needs a new alias "
            "(ADR 0002), or the stored vectors would silently mix"
        )
    return out


def keys_for(config: dict[str, Any], keys_document: dict[str, Any]) -> dict[str, Any]:
    """The key policy of a profile: the shipped policy with the embedding alias renamed. Nothing
    else about a key (name, secret, routes, budget) depends on the profile."""
    local_embedding = embedding_alias_of(load(CONFIG_PATH))
    document = copy.deepcopy(keys_document)
    for key in document["keys"]:
        key["models"] = [
            embedding_alias_of(config) if model == local_embedding else model
            for model in key["models"]
        ]
    return document


LOCAL, BEDROCK = load(CONFIG_PATH), load(EXAMPLE_PATH)
KEYS = load(KEYS_PATH)


# ---- the real pair ----------------------------------------------------------------------------


@pytest.mark.parametrize("profile", PROFILES)
def test_every_profile_passes_the_same_config_lint(profile):
    assert lint_config(load(PROFILES[profile])) == []


def test_the_two_profiles_differ_only_in_what_a_profile_may_change():
    assert profile_differences(LOCAL, BEDROCK) == []
    assert profile_differences(BEDROCK, LOCAL) == []


def test_both_profiles_offer_the_same_chat_aliases_and_one_embedding_alias_each():
    chat = lambda config: {a for a, m in aliases_of(config).items() if m == "chat"}  # noqa: E731
    assert chat(LOCAL) == chat(BEDROCK) == {"fast", "smart"}
    for config in (LOCAL, BEDROCK):
        assert EMBEDDING_ALIAS.fullmatch(embedding_alias_of(config))
    assert embedding_alias_of(LOCAL) != embedding_alias_of(BEDROCK)


def test_a_profile_uses_only_the_allowed_litellm_params_and_each_credential_is_a_reference():
    assert PROFILE_PARAMS == ALLOWED_PARAMS  # the lint's allowlist is the profile's freedom
    for config in (LOCAL, BEDROCK):
        for entry in config["model_list"]:
            assert set(entry["litellm_params"]) <= PROFILE_PARAMS
            assert "model" in entry["litellm_params"]


def test_the_embedding_models_have_different_fingerprints_so_neither_repoints_to_the_other():
    fingerprints = {
        profile: embedding_fingerprint(
            next(e for e in load(path)["model_list"] if e["model_info"]["mode"] == "embedding")
        )
        for profile, path in PROFILES.items()
    }
    assert fingerprints["local"] != fingerprints["bedrock"]
    # the released local alias is frozen; the cloud alias becomes a row only when it is released
    assert fingerprints["local"] == FROZEN_EMBEDDING_ALIASES[embedding_alias_of(LOCAL)]
    assert embedding_alias_of(BEDROCK) not in FROZEN_EMBEDDING_ALIASES


@pytest.mark.parametrize("profile", PROFILES)
def test_the_key_policy_is_the_same_for_every_profile_up_to_the_embedding_alias_name(profile):
    config = load(PROFILES[profile])
    document = keys_for(config, KEYS)

    assert lint_keys(document, set(aliases_of(config))) == []
    assert [{k: v for k, v in key.items() if k != "models"} for key in document["keys"]] == [
        {k: v for k, v in key.items() if k != "models"} for key in KEYS["keys"]
    ]
    for key in document["keys"]:
        assert set(key["models"]) == set(aliases_of(config))  # every alias, none extra


def test_the_unrenamed_key_policy_is_refused_by_the_cloud_profile():
    # What an operator who forgets keys.yaml sees: the lint (and the bootstrap, which registers
    # the models of keys.yaml) refuse a key that lists an alias the profile does not define.
    problems = lint_keys(KEYS, set(aliases_of(BEDROCK)))
    assert problems and all("subset" in problem for problem in problems)


# ---- what a profile must NOT change -----------------------------------------------------------


def mutate(config: dict[str, Any], change) -> dict[str, Any]:
    document = copy.deepcopy(config)
    change(document)
    return document


FORBIDDEN_PROFILE_CHANGES = {
    "a safety setting": lambda d: d["general_settings"].update(store_prompts_in_spend_logs=True),
    "the request timeout": lambda d: d["litellm_settings"].update(request_timeout=30),
    "the retry count": lambda d: d["router_settings"].update(num_retries=1),
    "a chat alias is renamed": lambda d: d["model_list"][0].update(model_name="quick"),
    "a chat alias is dropped": lambda d: d["model_list"].pop(1),
    "a chat alias is added": lambda d: d["model_list"].append(
        {
            **copy.deepcopy(d["model_list"][0]),
            "model_name": "extra",
            "model_info": {**d["model_list"][0]["model_info"], "id": "extra-1"},
        }
    ),
    "a second deployment behind one alias": lambda d: d["model_list"].append(
        {
            **copy.deepcopy(d["model_list"][0]),
            "model_info": {**d["model_list"][0]["model_info"], "id": "fast-bedrock-2"},
        }
    ),
    "an endpoint list": lambda d: d["model_list"][0]["model_info"].update(
        supported_endpoints=["/v1/chat/completions", "/v1/embeddings"]
    ),
    "endpoint enforcement": lambda d: d["model_list"][0]["model_info"].update(
        enforce_supported_endpoints=False
    ),
    "a model_info field": lambda d: d["model_list"][0]["model_info"].update(note="x"),
    "a chat alias becomes an embedding alias": lambda d: d["model_list"][0]["model_info"].update(
        mode="embedding", supported_endpoints=["/v1/embeddings"]
    ),
    "a parameter outside the profile set": lambda d: d["model_list"][0]["litellm_params"].update(
        extra_headers={"a": "b"}
    ),
    "a new top-level section": lambda d: d.update(environment_variables={"X": "y"}),
}


@pytest.mark.parametrize("name", FORBIDDEN_PROFILE_CHANGES)
def test_the_contract_flags_each_change_a_profile_must_not_make(name):
    changed = mutate(BEDROCK, FORBIDDEN_PROFILE_CHANGES[name])

    assert profile_differences(LOCAL, changed), name


ALLOWED_PROFILE_CHANGES = {
    "a model id": lambda d: d["model_list"][0]["litellm_params"].update(model="openai/other"),
    "an api_base reference": lambda d: d["model_list"][0]["litellm_params"].update(
        api_base="os.environ/OTHER_BASE"
    ),
    "a credential reference": lambda d: d["model_list"][0]["litellm_params"].update(
        api_key="os.environ/OTHER_KEY"
    ),
    "the dimensions": lambda d: d["model_list"][-1]["litellm_params"].update(dimensions=512),
    "a deployment id": lambda d: d["model_list"][0]["model_info"].update(id="other-id"),
}


@pytest.mark.parametrize("name", ALLOWED_PROFILE_CHANGES)
def test_the_contract_allows_the_changes_a_profile_may_make(name):
    assert profile_differences(LOCAL, mutate(BEDROCK, ALLOWED_PROFILE_CHANGES[name])) == []


def test_a_profile_that_reuses_the_embedding_alias_for_another_model_is_refused():
    reused = mutate(
        BEDROCK,
        lambda d: d["model_list"][2].update(model_name=embedding_alias_of(LOCAL)),
    )

    problems = profile_differences(LOCAL, reused)
    assert any("same name" in problem for problem in problems)


# ---- the service side does not depend on the profile ------------------------------------------


def defaults() -> Settings:
    return Settings(_env_file=None)


def test_the_chat_alias_defaults_are_chat_aliases_of_every_profile():
    settings = defaults()
    for config in (LOCAL, BEDROCK):
        modes = aliases_of(config)
        for alias in (settings.chat_alias_fast, settings.chat_alias_synthesis):
            assert modes.get(alias) == "chat"
        if settings.eval_judge_alias:
            assert modes.get(settings.eval_judge_alias) == "chat"


@pytest.mark.parametrize("profile", PROFILES)
def test_the_only_setting_a_profile_switch_changes_is_the_embedding_identity(profile):
    config = load(PROFILES[profile])
    modes = aliases_of(config)
    settings = Settings(_env_file=None, embedding_alias=embedding_alias_of(config))

    for setting, alias in settings.required_aliases.items():
        expected = "embedding" if setting == "EMBEDDING_ALIAS" else "chat"
        assert modes.get(alias) == expected, f"{setting}={alias!r} in profile {profile}"


def test_without_the_embedding_alias_setting_the_cloud_profile_is_refused_at_the_alias_check():
    # The default EMBEDDING_ALIAS names the released local alias. Moving to the cloud profile also
    # sets EMBEDDING_ALIAS (and EMBEDDING_DIMENSIONS where the model needs one): environment only.
    missing = set(defaults().required_aliases.values()) - set(aliases_of(BEDROCK))
    assert missing == {"embed"}


def test_no_settings_default_names_a_model_a_host_or_a_provider():
    from tests.core.test_core_profile_source_gate import profile_markers

    markers = profile_markers()
    for name, field in Settings.model_fields.items():
        default = field.default
        if isinstance(default, str):
            lowered = default.lower()
            assert not any(m in lowered for m in markers), f"Settings.{name} default {default!r}"
