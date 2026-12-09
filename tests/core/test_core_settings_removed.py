"""S1: a deleted setting stops startup wherever it was set (environment, .env file, init argument).

Settings ignores unknown variables, so without this refusal AWS_PARTITION=aws-us-gov in an old .env
would silently stop enforcing anything. The message names the variable and its replacement and
never echoes the value (LITELLM_API_KEY is a credential).
"""

import pytest
from pydantic import ValidationError

from rag_harness_service.core.config import REMOVED_SETTINGS, Settings

SECRET_LOOKING = "sk-do-not-echo-0123456789"
REPLACEMENTS = {
    "gateway_backend": "GATEWAY_BASE_URL",
    "litellm_base_url": "GATEWAY_BASE_URL",
    "litellm_api_key": "GATEWAY_API_KEY",
    "aws_partition": "0003-fips-and-govcloud-not-configured-here",
    "bedrock_endpoint_url": "0003-fips-and-govcloud-not-configured-here",
    "bedrock_use_fips": "0003-fips-and-govcloud-not-configured-here",
    "model_catalog_path": "docker/litellm/config.yaml",
    "model_catalog_overrides": "docker/litellm/config.yaml",
    "enable_reducto": "Reducto parser stub was deleted",
    "reducto_api_key": "Reducto parser stub was deleted",
}


def build(**values):
    return Settings(_env_file=None, **values)


def test_the_removed_names_are_exactly_the_documented_set():
    assert set(REMOVED_SETTINGS) == set(REPLACEMENTS)


@pytest.mark.parametrize("name", sorted(REPLACEMENTS))
def test_s1_a_removed_name_in_the_environment_is_refused_with_its_replacement(name, monkeypatch):
    monkeypatch.setenv(name.upper(), SECRET_LOOKING)

    with pytest.raises(ValidationError) as caught:
        build()

    text = str(caught.value)
    assert name.upper() in text and REPLACEMENTS[name] in text
    assert SECRET_LOOKING not in text and "input_value" not in text


@pytest.mark.parametrize("name", sorted(REPLACEMENTS))
def test_s1_the_lowercase_environment_spelling_is_refused_too(name, monkeypatch):
    monkeypatch.setenv(name.lower(), SECRET_LOOKING)

    with pytest.raises(ValidationError, match=name.upper()):
        build()


@pytest.mark.parametrize("name", sorted(REPLACEMENTS))
def test_s1_a_removed_name_in_a_dotenv_file_is_refused(name, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(f"{name.upper()}={SECRET_LOOKING}\n", encoding="utf-8")

    with pytest.raises(ValidationError) as caught:
        Settings(_env_file=env_file)

    assert name.upper() in str(caught.value) and SECRET_LOOKING not in str(caught.value)


@pytest.mark.parametrize("name", sorted(REPLACEMENTS))
def test_s1_a_removed_name_as_an_init_argument_is_refused(name):
    with pytest.raises(ValidationError) as caught:
        build(**{name: SECRET_LOOKING})

    assert name.upper() in str(caught.value) and SECRET_LOOKING not in str(caught.value)


def test_s1_a_false_value_still_counts_as_set():
    # BEDROCK_USE_FIPS=false was how an operator opted out of FIPS: it must not slip through as
    # "empty".
    with pytest.raises(ValidationError, match="BEDROCK_USE_FIPS"):
        build(bedrock_use_fips=False)


def test_s1_every_removed_name_in_one_run_is_listed_together(monkeypatch):
    monkeypatch.setenv("AWS_PARTITION", "aws-us-gov")
    monkeypatch.setenv("GATEWAY_BACKEND", "litellm")

    with pytest.raises(ValidationError) as caught:
        build()

    assert "AWS_PARTITION" in str(caught.value) and "GATEWAY_BACKEND" in str(caught.value)


@pytest.mark.parametrize("name", sorted(REPLACEMENTS))
def test_s1_an_empty_value_is_accepted_like_an_unedited_env_example(name, monkeypatch, tmp_path):
    monkeypatch.setenv(name.upper(), "")
    env_file = tmp_path / ".env"
    env_file.write_text(f"{name.upper()}=\n", encoding="utf-8")

    assert build().environment.value == "development"
    assert Settings(_env_file=env_file).environment.value == "development"


def test_s1_aws_region_is_ignored_not_refused(monkeypatch, tmp_path):
    # An ambient variable on many machines; it is simply not a setting any more.
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    env_file = tmp_path / ".env"
    env_file.write_text("AWS_REGION=us-gov-west-1\n", encoding="utf-8")

    assert build().environment.value == "development"
    assert not hasattr(Settings(_env_file=env_file), "aws_region")
