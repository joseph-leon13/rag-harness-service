"""Static lint of the Gateway config and key policy (ADR 0002). No containers.

`lint_config` and `lint_keys` return violation strings, so each rule has a test that feeds a bad
document and sees the violation (the mutation proof that lives inside the suite), next to the test
that the real files are clean.
"""

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from rag_harness_service.core.config import Settings
from rag_harness_service.gateway.bootstrap import ALLOWED_ROUTES, load_policy

ROOT = Path(__file__).resolve().parents[2]
LITELLM_DIR = ROOT / "docker" / "litellm"
CONFIG_PATH = LITELLM_DIR / "config.yaml"
EXAMPLE_PATH = LITELLM_DIR / "config.bedrock.example.yaml"
KEYS_PATH = LITELLM_DIR / "keys.yaml"
COMPOSE_PATH = ROOT / "docker-compose.yml"

# Embedding aliases are FROZEN once released (ADR 0002): repointing one silently mixes vector
# spaces under one stored identity. A new embedding model is a new alias, a re-ingest and a
# new row here.
FROZEN_EMBEDDING_ALIASES = {
    "embed": "a39069eebdd55dc423a0699feaba71435cf48dbb4a82546f69c82a890b870002",
}

ENV_REF = re.compile(r"os\.environ/([A-Z][A-Z0-9_]*)")
CHAT_ENDPOINTS = ["/v1/chat/completions"]
EMBEDDING_ENDPOINTS = ["/v1/embeddings"]
ALLOWED_PARAMS = {"model", "api_base", "api_key", "aws_region_name", "dimensions"}
REFERENCE_ONLY_PARAMS = {"api_base", "api_key", "aws_region_name"}
ALLOWED_TOP_LEVEL = {"model_list", "litellm_settings", "router_settings", "general_settings"}
ALLOWED_LITELLM_SETTINGS = {
    "request_timeout",
    "num_retries",
    "set_verbose",
    "json_logs",
    "callbacks",
    "turn_off_message_logging",
}
ALLOWED_ROUTER_SETTINGS = {"num_retries"}
ALLOWED_GENERAL_SETTINGS = {
    "master_key",
    "allow_client_side_credentials",
    "store_model_in_db",
    "store_prompts_in_spend_logs",
    "disable_error_logs",
    "maximum_spend_logs_retention_period",
    "allow_public_health_readiness_details",
    "include_call_id_in_error_body",
}
# Named on purpose, so a violation message says which risky switch was added.
FORBIDDEN_GENERAL_SETTINGS = {
    "public_routes",
    "admin_only_routes",
    "allowed_routes",
    "forward_client_headers_to_llm_api",
    "allow_requests_on_db_unavailable",
    "disable_custom_api_keys",
    "allow_user_auth",
    "database_url",
    "salt_key",
}
# Alias names that LangChain's ChatOpenAI treats as OpenAI models (ADR 0002).
OPENAI_LOOKING = re.compile(r"(gpt-|o\d|chatgpt|text-embedding)")
EMBEDDING_ALIAS = re.compile(r"embed(-[a-z0-9][a-z0-9.-]*)?")
CHAT_ALIAS = re.compile(r"[a-z][a-z0-9.-]*")
LITERAL_CREDENTIAL = re.compile(r"(\bsk-[A-Za-z0-9]|AKIA[0-9A-Z]{8}|AIza[0-9A-Za-z_-]{8}|Bearer )")


def load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def env_references(document: Any) -> set[str]:
    if isinstance(document, str):
        return set(ENV_REF.findall(document))
    if isinstance(document, dict):
        return set().union(*(env_references(value) for value in document.values()), set())
    if isinstance(document, list):
        return set().union(*(env_references(item) for item in document), set())
    return set()


def outside(actual: Any, allowed: set[str]) -> list[str]:
    return sorted(set(actual) - allowed)


def string_leaves(document: Any) -> list[str]:
    if isinstance(document, str):
        return [document]
    if isinstance(document, dict):
        return [leaf for value in document.values() for leaf in string_leaves(value)]
    if isinstance(document, list):
        return [leaf for item in document for leaf in string_leaves(item)]
    return []


def embedding_fingerprint(entry: dict[str, Any]) -> str:
    """sha256 of the canonical JSON of what makes an embedding alias mean one specific model."""
    params = entry["litellm_params"]
    canonical = {
        "alias": entry["model_name"],
        "model": params.get("model"),
        "api_base": params.get("api_base"),
        "dimensions": params.get("dimensions"),
        "other_params": sorted(set(params) - {"model", "api_base", "dimensions"}),
    }
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()


def lint_deployment(entry: Any, seen_ids: set[str]) -> list[str]:
    if not isinstance(entry, dict):
        return ["a model_list entry is not a mapping"]
    name = entry.get("model_name")
    where = f"model {name!r}"
    out: list[str] = []
    info, params = entry.get("model_info"), entry.get("litellm_params")
    if not isinstance(name, str) or not name:
        return ["a model_list entry has no model_name"]
    if not isinstance(info, dict) or not isinstance(params, dict):
        return [f"{where}: model_info and litellm_params must be mappings"]
    if not info.get("id") or info["id"] in seen_ids:
        out.append(f"{where}: model_info.id missing or duplicated")
    seen_ids.add(str(info.get("id")))
    mode = info.get("mode")
    if mode not in ("chat", "embedding"):
        out.append(f"{where}: mode must be chat or embedding")
    if info.get("enforce_supported_endpoints") is not True:
        out.append(f"{where}: enforce_supported_endpoints must be true")
    expected = CHAT_ENDPOINTS if mode == "chat" else EMBEDDING_ENDPOINTS
    if info.get("supported_endpoints") != expected:
        out.append(f"{where}: supported_endpoints must be exactly {expected}")
    if set(info) - {"id", "mode", "supported_endpoints", "enforce_supported_endpoints"}:
        out.append(f"{where}: unexpected model_info fields")
    model = params.get("model")
    if not isinstance(model, str) or not model.startswith(("bedrock/", "openai/")):
        out.append(f"{where}: litellm_params.model must start with bedrock/ or openai/")
    if set(params) - ALLOWED_PARAMS:
        out.append(
            f"{where}: litellm_params outside the allowlist: {sorted(set(params) - ALLOWED_PARAMS)}"
        )
    for param in REFERENCE_ONLY_PARAMS & set(params):
        if not ENV_REF.fullmatch(str(params[param])):
            out.append(f"{where}: {param} must be an os.environ/NAME reference")
    if mode == "embedding" and not EMBEDDING_ALIAS.fullmatch(name):
        out.append(f"{where}: an embedding alias must match {EMBEDDING_ALIAS.pattern}")
    if mode == "chat" and (not CHAT_ALIAS.fullmatch(name) or name.startswith("embed")):
        out.append(
            f"{where}: a chat alias must match {CHAT_ALIAS.pattern} and not start with embed"
        )
    if OPENAI_LOOKING.match(name):
        out.append(f"{where}: the alias looks like an OpenAI model name")
    return out


def lint_settings_blocks(config: dict[str, Any]) -> list[str]:
    out: list[str] = []
    general = config.get("general_settings") or {}
    litellm = config.get("litellm_settings") or {}
    router = config.get("router_settings") or {}
    if set(config) - ALLOWED_TOP_LEVEL:
        out.append(
            f"top-level keys outside the allowlist: {sorted(set(config) - ALLOWED_TOP_LEVEL)}"
        )
    for forbidden in sorted(FORBIDDEN_GENERAL_SETTINGS & set(general)):
        out.append(f"general_settings.{forbidden} is forbidden")
    if set(general) - ALLOWED_GENERAL_SETTINGS:
        out.append(
            f"general_settings outside the allowlist: {outside(general, ALLOWED_GENERAL_SETTINGS)}"
        )
    if general.get("allow_client_side_credentials") is not False:
        out.append("general_settings.allow_client_side_credentials must be explicitly false")
    if general.get("store_prompts_in_spend_logs") is not False:
        out.append("general_settings.store_prompts_in_spend_logs must be explicitly false")
    if general.get("store_model_in_db") is not False:
        out.append("general_settings.store_model_in_db must be explicitly false")
    if general.get("master_key") != "os.environ/LITELLM_MASTER_KEY":
        out.append("general_settings.master_key must be os.environ/LITELLM_MASTER_KEY")
    if general.get("allow_public_health_readiness_details") is not True:
        out.append(
            "allow_public_health_readiness_details must be true (readiness carries the version)"
        )
    if general.get("include_call_id_in_error_body") is not True:
        out.append("include_call_id_in_error_body must be true")
    if general.get("maximum_spend_logs_retention_period") != "30d":
        out.append("maximum_spend_logs_retention_period must be exactly 30d")
    if general.get("disable_error_logs") is not True:
        out.append("general_settings.disable_error_logs must be true (errors can echo prompts)")
    if set(litellm) - ALLOWED_LITELLM_SETTINGS:
        out.append(
            f"litellm_settings outside the allowlist: {outside(litellm, ALLOWED_LITELLM_SETTINGS)}"
        )
    if litellm.get("set_verbose") is not False:
        out.append(
            "litellm_settings.set_verbose must be explicitly false (verbose logs print prompts)"
        )
    if litellm.get("json_logs") is not True:
        out.append("litellm_settings.json_logs must be true")
    # The `otel` callback is the only callback (anything else could ship requests elsewhere), and
    # it records prompts and responses unless message logging is off.
    if litellm.get("callbacks") != ["otel"]:
        out.append('litellm_settings.callbacks must be exactly ["otel"]')
    if litellm.get("turn_off_message_logging") is not True:
        out.append("litellm_settings.turn_off_message_logging must be true (no prompts in spans)")
    if litellm.get("num_retries") != 0 or isinstance(litellm.get("num_retries"), bool):
        out.append("litellm_settings.num_retries must be 0 (one retry layer: the service client)")
    if set(router) - ALLOWED_ROUTER_SETTINGS:
        out.append(
            f"router_settings outside the allowlist: {outside(router, ALLOWED_ROUTER_SETTINGS)}"
        )
    if router.get("num_retries") != 0 or isinstance(router.get("num_retries"), bool):
        out.append("router_settings.num_retries must be 0")
    timeout = litellm.get("request_timeout")
    client_timeout = Settings.model_fields["model_timeout_seconds"].default
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not 0 < timeout < client_timeout
    ):
        out.append(f"request_timeout must be above 0 and below the client timeout {client_timeout}")
    return out


def lint_config(config: dict[str, Any]) -> list[str]:
    out = lint_settings_blocks(config)
    models = config.get("model_list")
    if not isinstance(models, list) or not models:
        return [*out, "model_list is empty"]
    seen_ids: set[str] = set()
    for entry in models:
        out.extend(lint_deployment(entry, seen_ids))
    names = [entry.get("model_name") for entry in models if isinstance(entry, dict)]
    if len(set(names)) != len(names):
        out.append("a model alias has more than one deployment (retries and fallbacks are off)")
    for leaf in string_leaves(config):
        if "://" in leaf:
            out.append("a literal URL or host is in the config; use an os.environ/NAME reference")
        if LITERAL_CREDENTIAL.search(leaf):
            out.append("a literal credential is in the config")
    return out


def lint_keys(document: dict[str, Any], aliases: set[str]) -> list[str]:
    out: list[str] = []
    keys = document.get("keys")
    if document.get("version") != 1 or not isinstance(keys, list) or not keys:
        return ["the key policy needs version 1 and a non-empty keys list"]
    for key in keys:
        where = f"key {key.get('name')!r}"
        models = key.get("models")
        if not isinstance(models, list) or not models or not set(models) <= aliases:
            out.append(f"{where}: models must be a non-empty subset of the config aliases")
        elif any("*" in model for model in models):
            out.append(f"{where}: no wildcard models")
        routes = key.get("allowed_routes")
        if not isinstance(routes, list) or set(routes) != ALLOWED_ROUTES or len(routes) != 3:
            out.append(f"{where}: allowed_routes must be exactly the three explicit routes")
        budget = key.get("max_budget")
        if isinstance(budget, bool) or not isinstance(budget, (int, float)) or budget <= 0:
            out.append(f"{where}: max_budget must be positive")
        if not key.get("budget_duration"):
            out.append(f"{where}: budget_duration must be set")
        if key.get("secret") in (None, "gateway_master_key"):
            out.append(f"{where}: secret must name a non-master secret file")
    for field in ("name", "secret"):
        values = [key.get(field) for key in keys]
        if len(set(values)) != len(values):
            out.append(f"key {field} values must be unique")
    return out


CONFIG = load(CONFIG_PATH)
ALIASES = {entry["model_name"] for entry in CONFIG["model_list"]}


def test_config_lint_is_clean_on_the_real_config_and_the_cloud_example() -> None:
    assert lint_config(CONFIG) == []
    assert lint_config(load(EXAMPLE_PATH)) == []


def mutated(change) -> dict[str, Any]:
    document = copy.deepcopy(CONFIG)
    change(document)
    return document


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (
            lambda d: d["model_list"][0]["litellm_params"].update(api_base="http://x.test/v1"),
            "api_base",
        ),
        (
            lambda d: d["model_list"][0]["litellm_params"].update(api_key="sk-literal12345678"),
            "api_key",
        ),
        (
            lambda d: d["model_list"][0]["litellm_params"].update(aws_region_name="us-east-1"),
            "aws_region_name",
        ),
        (
            lambda d: d["model_list"][0]["litellm_params"].update(model="anthropic/claude"),
            "bedrock/ or openai/",
        ),
        (
            lambda d: d["model_list"][0]["litellm_params"].update(extra_headers={"a": "b"}),
            "allowlist",
        ),
        (lambda d: d["model_list"][0]["model_info"].pop("id"), "model_info.id"),
        (lambda d: d["model_list"][1]["model_info"].update(id="fast-local-1"), "duplicated"),
        (
            lambda d: d["model_list"][0]["model_info"].update(enforce_supported_endpoints=False),
            "enforce",
        ),
        (
            lambda d: d["model_list"][0]["model_info"].update(mode="embedding"),
            "supported_endpoints",
        ),
        (lambda d: d["model_list"][0].update(model_name="gpt-4o"), "OpenAI"),
        (lambda d: d["model_list"][0].update(model_name="o3"), "OpenAI"),
        (lambda d: d["model_list"][2].update(model_name="text-embedding-3"), "embedding alias"),
        (
            lambda d: d["model_list"].append(copy.deepcopy(d["model_list"][0])),
            "more than one deployment",
        ),
        (
            lambda d: d["general_settings"].update(allow_client_side_credentials=True),
            "allow_client_side",
        ),
        (lambda d: d["general_settings"].pop("allow_client_side_credentials"), "explicitly false"),
        (lambda d: d["general_settings"].update(store_prompts_in_spend_logs=True), "store_prompts"),
        (
            lambda d: d["general_settings"].update(allow_requests_on_db_unavailable=True),
            "allow_requests_on_db",
        ),
        (lambda d: d["general_settings"].update(public_routes=["/x"]), "public_routes"),
        (lambda d: d["general_settings"].update(admin_only_routes=["/x"]), "admin_only_routes"),
        (
            lambda d: d["general_settings"].update(forward_client_headers_to_llm_api=True),
            "forward_client",
        ),
        (
            lambda d: d["general_settings"].update(disable_custom_api_keys=True),
            "disable_custom_api_keys",
        ),
        (lambda d: d["general_settings"].update(master_key="sk-1234567890123456"), "master_key"),
        (
            lambda d: d["general_settings"].update(allow_public_health_readiness_details=False),
            "readiness",
        ),
        (lambda d: d["general_settings"].update(include_call_id_in_error_body=False), "call_id"),
        (lambda d: d["general_settings"].update(some_new_switch=True), "allowlist"),
        (lambda d: d["litellm_settings"].update(set_verbose=True), "set_verbose"),
        (lambda d: d["litellm_settings"].pop("turn_off_message_logging"), "message_logging"),
        (
            lambda d: d["litellm_settings"].update(turn_off_message_logging=False),
            "message_logging",
        ),
        (lambda d: d["litellm_settings"].update(callbacks=["otel", "langfuse"]), "callbacks"),
        (lambda d: d["litellm_settings"].update(callbacks="otel"), "callbacks"),
        (lambda d: d["litellm_settings"].pop("callbacks"), "callbacks"),
        (lambda d: d["litellm_settings"].update(num_retries=2), "num_retries"),
        (lambda d: d["router_settings"].update(num_retries=1), "router_settings.num_retries"),
        (lambda d: d["litellm_settings"].update(request_timeout=60), "request_timeout"),
        (lambda d: d["litellm_settings"].update(request_timeout=600), "request_timeout"),
        (lambda d: d["litellm_settings"].update(request_timeout=0), "request_timeout"),
        (lambda d: d["litellm_settings"].update(request_timeout=-5), "request_timeout"),
        (lambda d: d["litellm_settings"].update(request_timeout=True), "request_timeout"),
        (lambda d: d["general_settings"].update(disable_error_logs=False), "disable_error_logs"),
        (lambda d: d["general_settings"].pop("disable_error_logs"), "disable_error_logs"),
        (
            lambda d: d["general_settings"].update(maximum_spend_logs_retention_period="365d"),
            "retention",
        ),
        (lambda d: d["general_settings"].pop("maximum_spend_logs_retention_period"), "retention"),
        (lambda d: d.update(environment_variables={"X": "y"}), "top-level"),
    ],
)
def test_config_lint_rejects_each_unsafe_change(change, expected: str) -> None:
    violations = lint_config(mutated(change))
    assert any(expected in violation for violation in violations), violations


def test_config_lint_rejects_a_literal_url_credential_or_host_anywhere() -> None:
    for change in (
        lambda d: d["litellm_settings"].update(note="see https://api.openai.com/v1"),
        lambda d: d["model_list"][0]["model_info"].update(note="Bearer abc"),
        lambda d: d["model_list"][0]["litellm_params"].update(api_base="http://127.0.0.1:8016/v1"),
    ):
        assert lint_config(mutated(change)), change


def test_the_gateway_never_retries_and_stays_inside_the_client_timeout() -> None:
    litellm, router = CONFIG["litellm_settings"], CONFIG["router_settings"]
    assert litellm["num_retries"] == 0 and router["num_retries"] == 0
    defaults = Settings.model_fields
    assert litellm["request_timeout"] < defaults["model_timeout_seconds"].default
    # One retry layer: total upstream attempts per call = client attempts x (Gateway retries + 1).
    total = defaults["model_max_attempts"].default * (litellm["num_retries"] + 1)
    assert total <= 3


def test_every_embedding_alias_is_frozen_and_none_was_removed() -> None:
    embedding = {
        entry["model_name"]: entry
        for entry in CONFIG["model_list"]
        if entry["model_info"]["mode"] == "embedding"
    }
    assert embedding, "the config must define at least one embedding alias"
    assert set(embedding) == set(FROZEN_EMBEDDING_ALIASES), (
        "an embedding alias was added, removed or renamed: add a row to FROZEN_EMBEDDING_ALIASES "
        "for a new alias; never repoint or delete a released one"
    )
    for alias, entry in embedding.items():
        assert EMBEDDING_ALIAS.fullmatch(alias)
        assert embedding_fingerprint(entry) == FROZEN_EMBEDDING_ALIASES[alias], (
            f"embedding alias {alias!r} was repointed: stored vectors would silently mix "
            "(add a NEW alias instead)"
        )


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p.update(model="openai/another-embedding-model"),
        lambda p: p.update(api_base="os.environ/OTHER_EMBEDDING_API_BASE"),
        lambda p: p.update(dimensions=512),
        lambda p: p.update(extra_body={"x": 1}),
    ],
)
def test_the_frozen_fingerprint_changes_when_an_embedding_alias_is_repointed(change) -> None:
    entry = copy.deepcopy(next(e for e in CONFIG["model_list"] if e["model_name"] == "embed"))
    before = embedding_fingerprint(entry)
    change(entry["litellm_params"])
    assert embedding_fingerprint(entry) != before


def test_the_cloud_example_is_marked_unsupported_and_is_not_the_default() -> None:
    header = "\n".join(EXAMPLE_PATH.read_text(encoding="utf-8").splitlines()[:3])
    assert "UNTESTED / UNSUPPORTED EXAMPLE" in header and "NOT the default" in header
    compose_text = COMPOSE_PATH.read_text(encoding="utf-8")
    assert "config.bedrock" not in compose_text and "bedrock" not in compose_text.lower()
    example_aliases = {e["model_name"] for e in load(EXAMPLE_PATH)["model_list"]}
    assert "embed" not in example_aliases, "the example must not reuse a frozen alias"
    assert not (ROOT / "docker" / "litellm" / "config.bedrock.yaml").exists()


def test_the_real_key_policy_is_clean_and_loads_through_the_bootstrap() -> None:
    document = load(KEYS_PATH)
    assert lint_keys(document, ALIASES) == []
    policy = load_policy(KEYS_PATH)
    assert [key.name for key in policy] == [key["name"] for key in document["keys"]]


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda k: k.update(models=["fast", "*"]), "subset"),
        (lambda k: k.update(models=["fast", "not-an-alias"]), "subset"),
        (lambda k: k.update(models=[]), "subset"),
        (lambda k: k.update(allowed_routes=["/v1/chat/completions", "/v1/embeddings"]), "three"),
        (lambda k: k.update(allowed_routes=["llm_api_routes"]), "three"),
        (
            lambda k: k.update(
                allowed_routes=["/v1/chat/completions", "/v1/embeddings", "/key/generate"]
            ),
            "three",
        ),
        (
            lambda k: k.update(allowed_routes=["/v1/chat/*", "/v1/embeddings", "/v1/models"]),
            "three",
        ),
        (lambda k: k.pop("max_budget"), "max_budget"),
        (lambda k: k.update(max_budget=0), "max_budget"),
        (lambda k: k.pop("budget_duration"), "budget_duration"),
        (lambda k: k.update(secret="gateway_master_key"), "non-master"),
    ],
)
def test_key_policy_lint_rejects_each_unsafe_change(change, expected: str) -> None:
    document = copy.deepcopy(load(KEYS_PATH))
    change(document["keys"][0])
    violations = lint_keys(document, ALIASES)
    assert any(expected in violation for violation in violations), violations


def test_key_policy_names_and_secrets_are_unique() -> None:
    document = copy.deepcopy(load(KEYS_PATH))
    document["keys"][1]["secret"] = document["keys"][0]["secret"]
    assert any("unique" in violation for violation in lint_keys(document, ALIASES))


def test_the_bootstrap_refuses_what_the_lint_forbids(tmp_path: Path) -> None:
    from rag_harness_service.gateway.bootstrap import BootstrapError

    document = copy.deepcopy(load(KEYS_PATH))
    document["keys"][0]["allowed_routes"].append("/key/generate")
    target = tmp_path / "keys.yaml"
    target.write_text(yaml.safe_dump(document), encoding="utf-8")
    with pytest.raises(BootstrapError, match="allowed_routes"):
        load_policy(target)


def pinned_gateway_version() -> str:
    """The readiness `litellm_version` the pinned image must report: the tag without its `v`."""
    image = yaml.safe_load(COMPOSE_PATH.read_text(encoding="utf-8"))["services"]["gateway"]["image"]
    match = re.fullmatch(r"ghcr\.io/berriai/litellm:v(\d+\.\d+\.\d+)@sha256:[0-9a-f]{64}", image)
    assert match, image
    return match.group(1)


def test_readiness_carries_the_version_the_smoke_test_compares_against() -> None:
    # v1.112.3 puts the version in the readiness body only with this switch on (the
    # x-litellm-version header is set on LLM responses only). GW5's M1 compares litellm_version
    # with this string; GW4 moves the startup check from the header to the body.
    assert CONFIG["general_settings"]["allow_public_health_readiness_details"] is True
    assert pinned_gateway_version() == "1.112.3"
