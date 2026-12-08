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


def test_govcloud_requires_gov_region():
    with pytest.raises(ValidationError):
        build(aws_partition="aws-us-gov", aws_region="us-east-1")


def test_govcloud_defaults_to_fips_and_gov_region():
    s = build(aws_partition="aws-us-gov")
    assert s.use_fips and s.effective_region.startswith("us-gov-")


def test_govcloud_refuses_fips_false():
    with pytest.raises(ValidationError):
        build(aws_partition="aws-us-gov", bedrock_use_fips=False)


def test_govcloud_refuses_reducto():
    with pytest.raises(ValidationError):
        build(aws_partition="aws-us-gov", enable_reducto=True)


def test_commercial_is_not_fips_by_default():
    assert build().use_fips is False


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


def test_required_aliases_lists_every_alias_once_embedding_included():
    settings = build(
        chat_alias_fast="f",
        chat_alias_synthesis="f",
        eval_judge_alias="j",
        chat_aliases_allowed="x",
        embedding_alias="e",
    )

    assert settings.required_aliases == ("f", "j", "x", "e")
    assert build().required_aliases == ("fast", "smart", "embed")


@pytest.mark.parametrize(
    "alias", ["x|dim=512", "a b", "", "emb\u00e9d", "a,b", "a/b", "x\n", "a\u200bb"]
)
def test_embedding_alias_outside_the_plain_name_charset_is_refused(alias):
    with pytest.raises(ValidationError):
        build(embedding_alias=alias)


@pytest.mark.parametrize("alias", ["embed", "embed-titan-v2", "embed-qwen3-0.6b", "a_b:c.d-1"])
def test_embedding_alias_plain_names_are_accepted(alias):
    assert build(embedding_alias=alias).embedding_alias == alias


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
