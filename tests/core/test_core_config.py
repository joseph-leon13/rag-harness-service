import pytest
from pydantic import ValidationError

from rag_harness_service.core.config import Settings


def build(**values):
    return Settings(_env_file=None, **values)


@pytest.mark.parametrize("environment", ["staging", "production"])
@pytest.mark.parametrize("secret", [None, "", "secret", "changeme", "x" * 31])
def test_non_dev_refuses_missing_weak_or_short_secret(environment, secret):
    with pytest.raises(ValidationError):
        build(environment=environment, jwt_secret=secret)


@pytest.mark.parametrize("environment", ["staging", "production"])
def test_non_dev_accepts_32_char_secret(environment):
    settings = build(environment=environment, jwt_secret="k" * 32, allow_ephemeral_storage=True)
    assert settings.environment == environment


def test_development_allows_empty_secret():
    assert build(environment="development").jwt_secret is None


def test_embedding_spec_defaults_keep_the_alias_only_identity():
    spec = build().embedding_spec

    assert (spec.alias, spec.dimensions, spec.query_prefix, spec.document_prefix) == (
        "embed",
        None,
        "",
        "",
    )


def test_embedding_spec_carries_every_field():
    spec = build(
        embedding_alias="embed-x",
        embedding_dimensions=512,
        embedding_query_prefix="query: ",
        embedding_document_prefix="passage: ",
    ).embedding_spec

    assert (spec.alias, spec.dimensions, spec.query_prefix, spec.document_prefix) == (
        "embed-x",
        512,
        "query: ",
        "passage: ",
    )


@pytest.mark.parametrize("dimensions", [0, -1, 16001])
def test_embedding_dimensions_outside_1_to_16000_is_refused(dimensions):
    with pytest.raises(ValidationError):
        build(embedding_dimensions=dimensions)


@pytest.mark.parametrize("dimensions", [1, 16000])
def test_embedding_dimensions_at_the_bounds_is_accepted(dimensions):
    assert build(embedding_dimensions=dimensions).embedding_dimensions == dimensions


@pytest.mark.parametrize("field", ["embedding_query_prefix", "embedding_document_prefix"])
def test_prefix_with_nul_or_over_512_characters_is_refused(field):
    with pytest.raises(ValidationError):
        build(**{field: "a\x00b"})
    with pytest.raises(ValidationError):
        build(**{field: "x" * 513})
    assert build(**{field: "x" * 512}).model_dump()[field] == "x" * 512


def test_a_double_quoted_dotenv_value_carries_a_newline(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text('EMBEDDING_QUERY_PREFIX="Instruct: find it\\nQuery:"\n', encoding="utf-8")

    settings = Settings(_env_file=env_file)

    assert settings.embedding_query_prefix == "Instruct: find it\nQuery:"


def test_chat_aliases_allowed_is_comma_separated_from_the_environment(monkeypatch):
    monkeypatch.setenv("CHAT_ALIASES_ALLOWED", " judge2 ,, other ,judge2")

    assert build().chat_aliases_allowed == ("judge2", "other")


def test_chat_aliases_allowed_accepts_a_sequence_and_an_empty_value(monkeypatch):
    assert build(chat_aliases_allowed=["a", " b "]).chat_aliases_allowed == ("a", "b")
    monkeypatch.setenv("CHAT_ALIASES_ALLOWED", "")
    assert build().chat_aliases_allowed == ()


def test_chat_aliases_allowed_refuses_a_non_string_item():
    with pytest.raises(ValidationError):
        build(chat_aliases_allowed=[1])


def test_allowed_chat_aliases_are_the_configured_roles_plus_the_extras():
    settings = build(
        chat_alias_fast="f",
        chat_alias_synthesis="s",
        eval_judge_alias="j",
        chat_aliases_allowed="x,y",
        embedding_alias="e",
    )

    assert settings.allowed_chat_aliases == {"f", "s", "j", "x", "y"}
    assert build().allowed_chat_aliases == {"fast", "smart"}  # no judge configured, no extras


def test_required_aliases_maps_each_setting_to_its_alias_embedding_included():
    settings = build(
        chat_alias_fast="f",
        chat_alias_synthesis="f",
        eval_judge_alias="j",
        chat_aliases_allowed="x",
        embedding_alias="e",
    )

    assert settings.required_aliases == {
        "CHAT_ALIAS_FAST": "f",
        "CHAT_ALIAS_SYNTHESIS": "f",  # the same alias for two roles stays visible per setting
        "EVAL_JUDGE_ALIAS": "j",
        "CHAT_ALIASES_ALLOWED[x]": "x",
        "EMBEDDING_ALIAS": "e",
    }
    assert build().required_aliases == {
        "CHAT_ALIAS_FAST": "fast",
        "CHAT_ALIAS_SYNTHESIS": "smart",
        "EMBEDDING_ALIAS": "embed",
    }


def test_the_embedding_alias_default_is_embed_not_a_cloud_model():
    assert build().embedding_alias == "embed"


@pytest.mark.parametrize(
    "field", ["chat_alias_fast", "chat_alias_synthesis", "eval_judge_alias", "embedding_alias"]
)
@pytest.mark.parametrize("alias", ["a b", "a,b", "a/b", "caf\u00e9", "x\n", ""])
def test_a_role_alias_must_be_a_plain_name(field, alias):
    # the alias becomes the request's `model` value (an empty ENV value is unset, not passed here)
    with pytest.raises(ValidationError):
        build(**{field: alias})


@pytest.mark.parametrize(
    "alias", ["x|dim=512", "a b", "", "emb\u00e9d", "a,b", "a/b", "x\n", "a\u200bb"]
)
def test_embedding_alias_outside_the_plain_name_charset_is_refused(alias):
    with pytest.raises(ValidationError):
        build(embedding_alias=alias)


@pytest.mark.parametrize("alias", ["embed", "embed-titan-v2", "embed-qwen3-0.6b", "a_b:c.d-1"])
def test_embedding_alias_plain_names_are_accepted(alias):
    assert build(embedding_alias=alias).embedding_alias == alias


# ---- ingestion retry (job-level backoff layer) ------------------------------------------------


def test_ingest_retry_defaults():
    settings = build()

    assert settings.ingest_retry_max_attempts == 3
    assert settings.ingest_retry_base_seconds == 5.0
    assert settings.ingest_retry_max_seconds == 60.0


@pytest.mark.parametrize("value", [0, -1, 11, 100])
def test_ingest_retry_max_attempts_outside_1_to_10_is_refused(value):
    with pytest.raises(ValidationError):
        build(ingest_retry_max_attempts=value)


@pytest.mark.parametrize("value", [1, 10])
def test_ingest_retry_max_attempts_at_the_bounds_is_accepted(value):
    assert build(ingest_retry_max_attempts=value).ingest_retry_max_attempts == value


@pytest.mark.parametrize("field", ["ingest_retry_base_seconds", "ingest_retry_max_seconds"])
@pytest.mark.parametrize("value", [-1.0, 601.0])
def test_ingest_retry_second_fields_outside_0_to_600_are_refused(field, value):
    with pytest.raises(ValidationError):
        build(**{field: value})


def test_ingest_retry_max_seconds_must_be_at_least_base_seconds():
    with pytest.raises(ValidationError, match="INGEST_RETRY_MAX_SECONDS"):
        build(ingest_retry_base_seconds=10.0, ingest_retry_max_seconds=5.0)
    assert (
        build(
            ingest_retry_base_seconds=10.0, ingest_retry_max_seconds=10.0
        ).ingest_retry_max_seconds
        == 10.0
    )


def test_ingest_retry_settings_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("INGEST_RETRY_MAX_ATTEMPTS", "7")
    monkeypatch.setenv("INGEST_RETRY_BASE_SECONDS", "2.5")
    monkeypatch.setenv("INGEST_RETRY_MAX_SECONDS", "30")

    settings = build()

    assert settings.ingest_retry_max_attempts == 7
    assert settings.ingest_retry_base_seconds == 2.5
    assert settings.ingest_retry_max_seconds == 30.0


# ---- durable upload recovery (Slice B) --------------------------------------------------------


def test_ingest_recovery_defaults():
    settings = build()

    assert settings.ingest_max_recoveries == 2
    assert settings.ingest_recovery_batch == 10


@pytest.mark.parametrize("value", [0, -1, 11, 100])
def test_ingest_max_recoveries_outside_1_to_10_is_refused(value):
    with pytest.raises(ValidationError):
        build(ingest_max_recoveries=value)


@pytest.mark.parametrize("value", [1, 10])
def test_ingest_max_recoveries_at_the_bounds_is_accepted(value):
    assert build(ingest_max_recoveries=value).ingest_max_recoveries == value


@pytest.mark.parametrize("value", [0, -1, 101, 1000])
def test_ingest_recovery_batch_outside_1_to_100_is_refused(value):
    with pytest.raises(ValidationError):
        build(ingest_recovery_batch=value)


@pytest.mark.parametrize("value", [1, 100])
def test_ingest_recovery_batch_at_the_bounds_is_accepted(value):
    assert build(ingest_recovery_batch=value).ingest_recovery_batch == value


def test_ingest_recovery_settings_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("INGEST_MAX_RECOVERIES", "5")
    monkeypatch.setenv("INGEST_RECOVERY_BATCH", "25")

    settings = build()

    assert settings.ingest_max_recoveries == 5
    assert settings.ingest_recovery_batch == 25


def test_an_alias_cannot_smuggle_a_dimension_into_the_identity():
    # without the charset rule these two specs would share one identity string
    from rag_harness_service.gateway.embeddings import EmbeddingSpec, embedding_identity

    assert embedding_identity(EmbeddingSpec(alias="x", dimensions=512)) == "x|dim=512"
    with pytest.raises(ValidationError):
        build(embedding_alias="x|dim=512")


@pytest.mark.parametrize(
    "value",
    ['["a","b"]', "a b", "a,b c", "jud\u00e9", "a;b", "a/b", "[a]"],
)
def test_chat_aliases_allowed_refuses_a_json_list_spaces_and_non_ascii(value, monkeypatch):
    monkeypatch.setenv("CHAT_ALIASES_ALLOWED", value)

    with pytest.raises(ValidationError, match="CHAT_ALIASES_ALLOWED"):
        build()


def test_chat_aliases_allowed_refuses_a_bad_item_in_a_sequence_too():
    with pytest.raises(ValidationError, match="CHAT_ALIASES_ALLOWED"):
        build(chat_aliases_allowed=["ok", "not ok"])


# ---- the Gateway settings (S2, S3, S6) --------------------------------------------------------

KEY = "sk-service-key-0123456789"
URL = "http://gateway:4000/v1"


@pytest.mark.parametrize("environment", ["development", "production"])
@pytest.mark.parametrize(
    "url",
    [
        "http://gateway:4000/v1",
        "http://gateway:4000",
        "https://gw.example.com/v1",
        "https://gw.example.com:8443/prefix/v1",
        "http://127.0.0.1:54000/v1",
        "http://[::1]:4000/v1",
        "http://localhost:54000/v1",
    ],
)
def test_s2_accepted_gateway_urls(url, environment):
    settings = build(
        gateway_base_url=url,
        gateway_api_key=KEY,
        environment=environment,
        jwt_secret="k" * 32,
        allow_ephemeral_storage=True,
    )

    assert settings.gateway_base_url == url


@pytest.mark.parametrize(
    "url",
    [
        "",
        "gateway:4000/v1",  # no scheme
        "//gateway/v1",
        "ftp://gateway/v1",
        "file:///etc/passwd",
        "http://",
        "http://:4000/v1",  # no host
        "http://user@gateway/v1",  # userinfo
        "http://user:pass@gateway/v1",
        "http://gateway/v1?key=1",
        "http://gateway/v1#frag",
        "http://gateway/v1?",
        "http://gateway.example.com/v1",  # plain http to a dotted host
        "http://10.0.0.5:4000/v1",  # plain http to a non-loopback address
        "http://2130706433/v1",  # integer form of 127.0.0.1
        "http://0x7f000001/v1",
        "http://127.1/v1",
        "http://gateway:99999999/v1",  # raised a raw ExceptionGroup inside httpx
        "http://gateway:65536/v1",
        "http://gateway:0/v1",
        "http://gateway:abc/v1",
        "http://gateway/ v1",
        "http://gate\nway/v1",
        "http://gateway/v1\r\nX: y",
        "http://gateway/v1\x00",
        "http://gateway\\v1",
        "https://gw.example.com\\v1",  # a backslash is not a path separator to every parser
        "https://gw.example.com\\@evil.example/v1",
        "http://gäteway/v1",
    ],
)
def test_s2_refused_gateway_urls_with_a_clean_error(url):
    with pytest.raises(ValidationError) as caught:
        build(gateway_base_url=url, gateway_api_key=KEY)

    assert "GATEWAY_BASE_URL" in str(caught.value)
    assert not isinstance(caught.value.__cause__, BaseExceptionGroup)


@pytest.mark.parametrize(
    "key", ["", " ", "sk-a b", "sk-a\nb", "sk-a\rb", "sk-a\x00b", "sk-é", " sk-lead", "sk-t\t"]
)
def test_gateway_api_key_must_be_a_plain_header_value(key):
    with pytest.raises(ValidationError, match="GATEWAY_API_KEY"):
        build(gateway_base_url=URL, gateway_api_key=key)


def test_gateway_api_key_is_a_secret_and_comes_from_the_secrets_file(tmp_path):
    (tmp_path / "gateway_api_key").write_text(KEY + "\n", encoding="utf-8")

    settings = Settings(_env_file=None, _secrets_dir=tmp_path, gateway_base_url=URL)

    assert settings.gateway_api_key.get_secret_value() == KEY
    assert KEY not in repr(settings) and KEY not in str(settings.model_dump())


@pytest.mark.parametrize("pair", [{"gateway_base_url": URL}, {"gateway_api_key": KEY}])
def test_s3_url_without_key_or_key_without_url_is_a_settings_error(pair):
    with pytest.raises(ValidationError, match="set together"):
        build(**pair)


def test_s3_neither_is_valid_for_settings_alone():
    settings = build()

    assert settings.gateway_base_url is None and settings.gateway_api_key is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"gateway_base_url": "http://user:SECRETPASS@gateway/v1", "gateway_api_key": KEY},
        {"gateway_base_url": "http://gateway:99999999/v1", "gateway_api_key": KEY},
        {"gateway_base_url": URL, "gateway_api_key": "sk-secret\nvalue-xyz"},
        {"gateway_base_url": URL, "gateway_api_key": "sk-secret value-xyz"},
        {"gateway_base_url": URL},
    ],
)
def test_s6_a_refusal_never_prints_the_key_or_the_url(overrides):
    with pytest.raises(ValidationError) as caught:
        build(**overrides)

    text = str(caught.value) + repr(caught.value)
    for leaked in ("SECRETPASS", "sk-secret", KEY, "99999999", "gateway:4000", "input_value"):
        assert leaked not in text, f"{leaked!r} leaked into the settings error"
