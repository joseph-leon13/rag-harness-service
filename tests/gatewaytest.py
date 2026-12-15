"""Gateway test plumbing: where the live smoke test finds its Gateway, like tests/pgtest.py.

`RAG_TEST_GATEWAY_URL` (the Gateway root, no /v1) and `RAG_TEST_GATEWAY_API_KEY` (the scoped
service key) come from the environment or from `.env.test` (written by scripts/make_dev_secrets.py).
The governed runner does NOT forward shell variables, so `.env.test` is the usual channel. Either
value missing means "no Gateway": the smoke tests skip.

`RAG_TEST_GATEWAY_RECORD=1` makes the smoke run write the statuses and error types it observed to
RECORD_PATH, so they can be committed as fixtures. The file never contains a key. Set it as an
ENVIRONMENT variable of the run: scripts/make_dev_secrets.py regenerates `.env.test` on every run,
so a line added there by hand is wiped (the loader honours it until then). The governed runner does
not forward shell variables, so run the recording pytest directly, outside it.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from _pytest.mark.expression import Expression
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env.test"
RECORD_PATH = PROJECT_ROOT / "tests" / "fixtures" / "gateway" / "observed.json"


class GatewayTestSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_TEST_",
        env_file=DEFAULT_ENV_FILE,
        extra="ignore",
        env_ignore_empty=True,
    )
    gateway_url: str | None = None
    gateway_api_key: str | None = None
    gateway_record: bool = False


@dataclass(frozen=True, slots=True)
class GatewayTarget:
    url: str  # the Gateway root without a trailing slash
    # repr=False: a failing test prints its fixtures, and this is the service key
    api_key: str = field(repr=False)
    record: bool = False


def load_gateway_target(env_file: Path | None = DEFAULT_ENV_FILE) -> GatewayTarget | None:
    """The configured Gateway, or None when the URL or the key is missing."""
    settings = GatewayTestSettings(_env_file=env_file)
    if not (settings.gateway_url and settings.gateway_api_key):
        return None
    parts = urlsplit(settings.gateway_url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise RuntimeError(
            "RAG_TEST_GATEWAY_URL must be an http(s) URL such as http://127.0.0.1:54000"
        )
    if parts.scheme == "http" and parts.hostname not in LOCAL_HOSTS:
        raise RuntimeError(
            "RAG_TEST_GATEWAY_URL: plain http is accepted only for loopback (the service key would "
            "cross the network in clear text); use https for a remote Gateway"
        )
    return GatewayTarget(
        url=settings.gateway_url.rstrip("/"),
        api_key=settings.gateway_api_key,
        record=settings.gateway_record,
    )


def write_observations(path: Path, observed: dict[str, Any]) -> None:
    """Persist what the smoke run saw (statuses, error types), sorted so a re-run diffs cleanly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(observed, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def gateway_marker_selected(markexpr: str, marker: str = "gateway") -> bool:
    """True when the `-m` expression opts in to `marker` (the gateway marker by default).

    Opt-in means the expression is true for a test carrying only `gateway` AND false for a test
    carrying no marker at all, evaluated with pytest's own parser. So `gateway` and `gateway or x`
    select the live smoke, while `not postgres`, `not postgres and not beir` (true for everything)
    and `not gateway` do not.
    """
    expression = Expression.compile(markexpr)
    with_gateway = expression.evaluate(lambda name, **_: name == marker)
    with_nothing = expression.evaluate(lambda name, **_: False)
    return with_gateway and not with_nothing
