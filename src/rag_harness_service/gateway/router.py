"""Alias -> model-id catalogs per AWS partition, with YAML and env overrides.

Precedence: DEFAULT_CATALOGS, then the YAML at MODEL_CATALOG_PATH, then the env JSON
MODEL_CATALOG_OVERRIDES (alias -> model_id, active partition only).
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Final

import yaml

from rag_harness_service.core.config import AwsPartition, Settings
from rag_harness_service.core.exceptions import ConfigurationError, UnknownModelAliasError
from rag_harness_service.gateway.types import ModelKind, ModelRoute

# UNVERIFIED MODEL IDS. Nothing below was checked against a live account. Before deploying, the
# owner MUST run, in BOTH partitions (commercial `aws` and `aws-us-gov`, with that partition's
# credentials and region):
#     aws bedrock list-foundation-models
#     aws bedrock list-inference-profiles
# and confirm each id is available to the account (model access granted, and whether the model
# needs a cross-region inference profile id such as "us." / "us-gov." prefixed). Correct any
# wrong id through MODEL_CATALOG_PATH (YAML) or MODEL_CATALOG_OVERRIDES (env JSON) rather than
# editing this table.
DEFAULT_CATALOGS: Final[dict[AwsPartition, dict[str, tuple[ModelKind, str]]]] = {
    AwsPartition.COMMERCIAL: {
        "fast": (ModelKind.CHAT, "us.anthropic.claude-haiku-4-5-20251001-v1:0"),
        "smart": (ModelKind.CHAT, "us.anthropic.claude-sonnet-4-5-20250929-v1:0"),
        "judge": (ModelKind.CHAT, "us.anthropic.claude-sonnet-4-5-20250929-v1:0"),
        "embed": (ModelKind.EMBEDDING, "amazon.titan-embed-text-v2:0"),
    },
    AwsPartition.GOVCLOUD: {
        "fast": (ModelKind.CHAT, "us-gov.anthropic.claude-3-haiku-20240307-v1:0"),
        "smart": (ModelKind.CHAT, "us-gov.anthropic.claude-3-5-sonnet-20240620-v1:0"),
        "judge": (ModelKind.CHAT, "us-gov.anthropic.claude-3-5-sonnet-20240620-v1:0"),
        "embed": (ModelKind.EMBEDDING, "amazon.titan-embed-text-v2:0"),
    },
}


def _load_yaml_catalog(path: Path, partition: AwsPartition) -> dict[str, tuple[ModelKind, str]]:
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"cannot read model catalog {path}: {exc}") from exc
    if document is None:
        return {}
    if not isinstance(document, Mapping):
        raise ConfigurationError("model catalog YAML must be a mapping of partition -> aliases")
    section = document.get(partition.value) or {}
    if not isinstance(section, Mapping):
        raise ConfigurationError(f"model catalog section '{partition.value}' must be a mapping")
    entries: dict[str, tuple[ModelKind, str]] = {}
    for alias, spec in section.items():
        if not isinstance(spec, Mapping) or not spec.get("model_id"):
            raise ConfigurationError(f"catalog alias '{alias}' needs kind and model_id")
        try:
            kind = ModelKind(spec.get("kind"))
        except ValueError as exc:
            raise ConfigurationError(f"catalog alias '{alias}' has an invalid kind") from exc
        entries[str(alias)] = (kind, str(spec["model_id"]))
    return entries


class ModelRouter:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        catalog = dict(DEFAULT_CATALOGS[settings.aws_partition])
        if settings.model_catalog_path is not None:
            catalog.update(_load_yaml_catalog(settings.model_catalog_path, settings.aws_partition))
        for alias, model_id in settings.model_catalog_overrides.items():
            if alias not in catalog:
                raise ConfigurationError(
                    f"MODEL_CATALOG_OVERRIDES names unknown alias '{alias}'",
                    details={"alias": alias},
                )
            if not model_id:
                raise ConfigurationError(f"empty model id override for alias '{alias}'")
            catalog[alias] = (catalog[alias][0], model_id)
        self._catalog = catalog

    @property
    def aliases(self) -> frozenset[str]:
        return frozenset(self._catalog)

    def resolve(self, alias: str, kind: ModelKind) -> ModelRoute:
        entry = self._catalog.get(alias)
        if entry is None or entry[0] is not kind:
            raise UnknownModelAliasError(
                f"unknown {kind.value} model alias", details={"alias": alias}
            )
        return ModelRoute(
            alias=alias,
            kind=kind,
            model_id=entry[1],
            backend=self._settings.gateway_backend,
            partition=self._settings.aws_partition,
        )
