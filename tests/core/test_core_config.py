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
