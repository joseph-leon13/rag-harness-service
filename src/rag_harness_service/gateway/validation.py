"""Startup validation of the configured model aliases.

An alias that does not resolve would otherwise surface as a 422 on the first request that needs
it (or, worse, on a background ingest job). Checking at startup turns it into a boot failure."""

from rag_harness_service.core.config import Settings
from rag_harness_service.core.exceptions import ConfigurationError, UnknownModelAliasError
from rag_harness_service.gateway.types import ModelKind, ModelProvider


def validate_model_aliases(settings: Settings, models: ModelProvider) -> None:
    """Raise ConfigurationError listing EVERY configured alias that does not resolve to a model
    of the right kind (the setting name and the alias are both named)."""
    checks: list[tuple[str, str | None, ModelKind]] = [
        ("CHAT_ALIAS_FAST", settings.chat_alias_fast, ModelKind.CHAT),
        ("CHAT_ALIAS_SYNTHESIS", settings.chat_alias_synthesis, ModelKind.CHAT),
        ("EMBEDDING_ALIAS", settings.embedding_alias, ModelKind.EMBEDDING),
        ("EVAL_JUDGE_ALIAS", settings.eval_judge_alias, ModelKind.CHAT),
    ]
    bad: list[str] = []
    for setting_name, alias, kind in checks:
        if alias is None:  # the judge alias is optional
            continue
        try:
            models.resolve(alias, kind)
        except UnknownModelAliasError:
            bad.append(f"{setting_name}='{alias}' (not a known {kind.value} alias)")
    if bad:
        raise ConfigurationError("unknown model alias: " + "; ".join(bad))
