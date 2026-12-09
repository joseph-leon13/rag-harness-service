"""A refused configuration must never echo secret material into the startup error.

pydantic prints the head and tail of the raw input dict for a failing model validator, and for
BaseSettings that dict holds DATABASE_URL, DATABASE_PASSWORD and JWT_SECRET as plain strings.
`hide_input_in_errors=True` removes it; these tests pin that for every refusal that fires on a
secret.
"""

import pytest
from pydantic import ValidationError

from rag_harness_service.core.config import Settings

VALID_JWT = "a-valid-looking-jwt-secret-with-more-than-thirty-two-characters"
SHORT_JWT = "short-but-real-jwt-secret"  # under 32 characters: refused outside development
URL_PASSWORD = "hunter2"
OTHER_PASSWORD = "another-db-password"
GATEWAY_KEY_BAD = "sk-gateway-secret\nwith-a-newline"

CASES = {
    "password in the url userinfo": (
        {"DATABASE_URL": f"postgresql://rag_app:{URL_PASSWORD}@db:5432/rag"},
        [URL_PASSWORD],
    ),
    "password in a url query parameter": (
        {"DATABASE_URL": f"postgresql://rag_app@db:5432/rag?password={URL_PASSWORD}"},
        [URL_PASSWORD],
    ),
    "password in the url and in DATABASE_PASSWORD": (
        {
            "DATABASE_URL": f"postgresql://rag_app:{URL_PASSWORD}@db:5432/rag",
            "DATABASE_PASSWORD": OTHER_PASSWORD,
        },
        [URL_PASSWORD, OTHER_PASSWORD],
    ),
    "jwt secret too short": ({"JWT_SECRET": SHORT_JWT}, [SHORT_JWT]),
    "gateway key with a newline": (
        {"GATEWAY_BASE_URL": "http://gateway:4000/v1", "GATEWAY_API_KEY": GATEWAY_KEY_BAD},
        [GATEWAY_KEY_BAD, "sk-gateway-secret"],
    ),
    "gateway url with userinfo": (
        {
            "GATEWAY_BASE_URL": f"http://svc:{URL_PASSWORD}@gateway:4000/v1",
            "GATEWAY_API_KEY": "sk-gateway-secret-0123456789",
        },
        [URL_PASSWORD, "sk-gateway-secret-0123456789"],
    ),
    "gateway url without a key": (
        {"GATEWAY_BASE_URL": f"http://svc:{URL_PASSWORD}@gateway:4000/v1"},
        [URL_PASSWORD],
    ),
}


@pytest.mark.parametrize(("overrides", "secrets"), CASES.values(), ids=CASES.keys())
@pytest.mark.parametrize("environment", ["staging", "production"])
def test_refused_configuration_does_not_echo_secrets(
    monkeypatch: pytest.MonkeyPatch,
    environment: str,
    overrides: dict[str, str],
    secrets: list[str],
) -> None:
    monkeypatch.setenv("ENVIRONMENT", environment)
    monkeypatch.setenv("JWT_SECRET", VALID_JWT)
    monkeypatch.setenv("STORAGE_BACKEND", "postgres")
    monkeypatch.setenv("CHECKPOINTER", "postgres")
    for name, value in overrides.items():
        monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError) as caught:
        Settings(_env_file=None)

    text = str(caught.value)
    assert "input_value" not in text  # the raw input dict must not be printed at all
    for secret in [*secrets, VALID_JWT, "rag_app"]:
        assert secret not in text, f"secret material {secret[:6]}... leaked into the error"
        assert secret[:12] not in text and secret[-12:] not in text
