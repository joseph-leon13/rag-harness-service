"""ModelRouter: partition catalogs, YAML and env overrides, unknown alias."""

import pytest

from rag_harness_service.core.config import AwsPartition, GatewayBackend
from rag_harness_service.core.exceptions import ConfigurationError, UnknownModelAliasError
from rag_harness_service.gateway import router as router_module
from rag_harness_service.gateway.router import DEFAULT_CATALOGS, ModelRouter
from rag_harness_service.gateway.types import ModelKind
from tests.fakes import make_settings


def test_commercial_defaults_resolve_with_partition_and_backend():
    route = ModelRouter(make_settings()).resolve("smart", ModelKind.CHAT)

    assert route.model_id == DEFAULT_CATALOGS[AwsPartition.COMMERCIAL]["smart"][1]
    assert route.partition is AwsPartition.COMMERCIAL
    assert route.backend is GatewayBackend.BEDROCK_DIRECT


def test_govcloud_catalog_differs_from_commercial():
    gov = ModelRouter(make_settings(aws_partition="aws-us-gov")).resolve("smart", ModelKind.CHAT)
    commercial = ModelRouter(make_settings()).resolve("smart", ModelKind.CHAT)

    assert gov.partition is AwsPartition.GOVCLOUD
    assert gov.model_id != commercial.model_id
    assert gov.model_id.startswith("us-gov.")


def test_every_default_alias_exists_in_both_partitions_with_same_kinds():
    commercial = DEFAULT_CATALOGS[AwsPartition.COMMERCIAL]
    gov = DEFAULT_CATALOGS[AwsPartition.GOVCLOUD]

    assert commercial.keys() == gov.keys()
    assert {a: k for a, (k, _) in commercial.items()} == {a: k for a, (k, _) in gov.items()}


def test_catalog_carries_unverified_notice():
    source = open(router_module.__file__, encoding="utf-8").read()

    assert "UNVERIFIED" in source
    assert "list-foundation-models" in source and "list-inference-profiles" in source


def test_unknown_alias_raises():
    with pytest.raises(UnknownModelAliasError) as info:
        ModelRouter(make_settings()).resolve("nope", ModelKind.CHAT)

    assert info.value.http_status == 422
    assert info.value.details == {"alias": "nope"}


def test_wrong_kind_for_alias_raises():
    router = ModelRouter(make_settings())

    with pytest.raises(UnknownModelAliasError):
        router.resolve("embed", ModelKind.CHAT)
    with pytest.raises(UnknownModelAliasError):
        router.resolve("smart", ModelKind.EMBEDDING)


def test_yaml_overrides_active_partition_only_and_can_add_alias(tmp_path):
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text(
        "aws:\n"
        "  smart: {kind: chat, model_id: yaml-smart}\n"
        "  extra: {kind: chat, model_id: yaml-extra}\n"
        "aws-us-gov:\n"
        "  smart: {kind: chat, model_id: gov-yaml-smart}\n"
    )

    router = ModelRouter(make_settings(model_catalog_path=catalog))

    assert router.resolve("smart", ModelKind.CHAT).model_id == "yaml-smart"
    assert router.resolve("extra", ModelKind.CHAT).model_id == "yaml-extra"
    assert (
        router.resolve("fast", ModelKind.CHAT).model_id
        == DEFAULT_CATALOGS[AwsPartition.COMMERCIAL]["fast"][1]
    )


def test_env_overrides_beat_yaml_and_defaults(tmp_path):
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text("aws:\n  smart: {kind: chat, model_id: yaml-smart}\n")

    router = ModelRouter(
        make_settings(
            model_catalog_path=catalog,
            model_catalog_overrides={"smart": "env-smart", "embed": "env-embed"},
        )
    )

    assert router.resolve("smart", ModelKind.CHAT).model_id == "env-smart"
    assert router.resolve("embed", ModelKind.EMBEDDING).model_id == "env-embed"


def test_env_override_for_unknown_alias_is_a_startup_error():
    with pytest.raises(ConfigurationError, match="bogus"):
        ModelRouter(make_settings(model_catalog_overrides={"bogus": "x"}))


def test_env_override_with_empty_model_id_is_refused():
    with pytest.raises(ConfigurationError):
        ModelRouter(make_settings(model_catalog_overrides={"smart": ""}))


@pytest.mark.parametrize(
    "body",
    [
        "- just\n- a list\n",
        "aws: [not, a, mapping]\n",
        "aws:\n  smart: {kind: chat}\n",
        "aws:\n  smart: {kind: wat, model_id: x}\n",
        "aws: {smart: {kind: chat, model_id: x}\n",
    ],
    ids=["list-root", "list-section", "missing-model-id", "bad-kind", "invalid-yaml"],
)
def test_malformed_yaml_is_a_configuration_error(tmp_path, body):
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text(body)

    with pytest.raises(ConfigurationError):
        ModelRouter(make_settings(model_catalog_path=catalog))


def test_missing_yaml_file_is_a_configuration_error(tmp_path):
    with pytest.raises(ConfigurationError):
        ModelRouter(make_settings(model_catalog_path=tmp_path / "absent.yaml"))
