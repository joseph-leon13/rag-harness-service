"""Policy loading: the built-in policy is valid, and every loader invariant refuses a bad policy.

Each invariant has a policy that breaks only that invariant, so a test that stops failing means the
check was weakened, not that the fixture drifted.
"""

from pathlib import Path

import pytest

from rag_harness_service.authz.actions import Action, ActionScope
from rag_harness_service.authz.loader import MAX_POLICY_BYTES, load_policy
from rag_harness_service.core.exceptions import ConfigurationError

BASE_ROLES = """
roles:
  reader: {actions: [rag.query]}
  admin: {extends: [reader], actions: [eval.run]}
  platform_admin: {platform: true, actions: [flags.write]}
"""
BASE_RULES = """
rules:
  - {id: clearance, kind: classification_ceiling}
  - {id: department, kind: attribute_scope, document: department, principal: departments}
  - {id: gates, kind: tag_gate, gates: [hold], principal: tags}
"""


def policy_text(
    *,
    header: str = "version: 1\ndefault_roles: [reader]\n",
    roles: str = BASE_ROLES,
    rules: str = BASE_RULES,
) -> str:
    return header + roles + rules


def write(tmp_path: Path, text: str, name: str = "policy.yaml") -> str:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def refuse(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(ConfigurationError) as excinfo:
        load_policy(write(tmp_path, text))
    assert message in excinfo.value.message


def test_the_builtin_policy_loads_and_is_what_the_docs_say() -> None:
    loaded = load_policy("builtin:default")
    assert loaded.source == "builtin:default"
    assert loaded.policy.default_roles == ("editor",)
    assert set(loaded.policy.roles) == {"reader", "editor", "auditor", "admin", "platform_admin"}
    assert [rule.kind for rule in loaded.policy.rules] == [
        "classification_ceiling",
        "attribute_scope",
        "attribute_scope",
        "tag_gate",
    ]
    assert len(loaded.checksum) == 64


def test_a_bare_builtin_name_and_the_prefixed_one_are_the_same_policy() -> None:
    assert load_policy("default").checksum == load_policy("builtin:default").checksum


def test_a_valid_custom_policy_loads(tmp_path: Path) -> None:
    assert load_policy(write(tmp_path, policy_text())).policy.version == 1


def test_the_checksum_tracks_the_policy_and_the_admin_claim(tmp_path: Path) -> None:
    ref = write(tmp_path, policy_text())
    changed = write(tmp_path, policy_text(rules=BASE_RULES.replace("hold", "other")), "b.yaml")
    assert load_policy(ref).checksum == load_policy(ref).checksum
    assert load_policy(ref).checksum != load_policy(changed).checksum
    assert load_policy(ref).checksum != load_policy(ref, admin_role="boss").checksum


def test_the_admin_role_setting_renames_only_the_admin_claim(tmp_path: Path) -> None:
    loaded = load_policy(write(tmp_path, policy_text()), admin_role="boss")
    assert loaded.claim_by_role == {
        "reader": "reader",
        "admin": "boss",
        "platform_admin": "platform_admin",
    }


def test_an_admin_claim_that_collides_with_another_role_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="same token claim"):
        load_policy(write(tmp_path, policy_text()), admin_role="reader")


def test_no_clearance_rule_is_refused(tmp_path: Path) -> None:
    rules = (
        "rules:\n"
        "  - {id: department, kind: attribute_scope,\n"
        "     document: department, principal: departments}\n"
    )
    refuse(tmp_path, policy_text(rules=rules), "exactly one classification_ceiling rule")


def test_two_clearance_rules_are_refused(tmp_path: Path) -> None:
    rules = BASE_RULES + "  - {id: second, kind: classification_ceiling}\n"
    refuse(tmp_path, policy_text(rules=rules), "exactly one classification_ceiling rule")


def test_a_platform_action_on_a_role_not_marked_platform_is_refused(tmp_path: Path) -> None:
    roles = BASE_ROLES.replace("actions: [eval.run]", "actions: [eval.run, flags.write]")
    refuse(tmp_path, policy_text(roles=roles), "holds platform action")


def test_a_platform_action_inherited_by_an_unmarked_role_is_refused(tmp_path: Path) -> None:
    roles = BASE_ROLES.replace("extends: [reader]", "extends: [reader, platform_admin]")
    refuse(tmp_path, policy_text(roles=roles), "holds platform action")


def test_a_platform_role_among_the_default_roles_is_refused(tmp_path: Path) -> None:
    header = "version: 1\ndefault_roles: [platform_admin]\n"
    refuse(tmp_path, policy_text(header=header), "is a platform role")


def test_an_undefined_default_role_is_refused(tmp_path: Path) -> None:
    refuse(tmp_path, policy_text(header="version: 1\ndefault_roles: [ghost]\n"), "is not defined")


def test_an_unknown_action_is_refused(tmp_path: Path) -> None:
    refuse(
        tmp_path,
        policy_text(roles=BASE_ROLES.replace("rag.query", "rag.teleport")),
        "actions",
    )


def test_an_unknown_parent_role_is_refused(tmp_path: Path) -> None:
    refuse(
        tmp_path, policy_text(roles=BASE_ROLES.replace("[reader]", "[ghost]", 1)), "unknown role"
    )


def test_a_role_cycle_is_refused(tmp_path: Path) -> None:
    roles = "roles:\n  a: {extends: [b]}\n  b: {extends: [a]}\n"
    refuse(tmp_path, policy_text(roles=roles, header="version: 1\n"), "cycle")


@pytest.mark.parametrize(
    "column", ["owner_user_id", "tenant_id", "doc_id", "classification", "tags", "1=1"]
)
def test_a_rule_naming_a_column_outside_the_whitelist_is_refused(
    tmp_path: Path, column: str
) -> None:
    rules = (
        "rules:\n  - {id: clearance, kind: classification_ceiling}\n"
        f"  - {{id: bad, kind: attribute_scope, document: '{column}', principal: departments}}\n"
    )
    refuse(tmp_path, policy_text(rules=rules), "document")


def test_a_department_rule_cannot_be_matched_against_regions(tmp_path: Path) -> None:
    rules = BASE_RULES.replace("principal: departments", "principal: regions")
    refuse(tmp_path, policy_text(rules=rules), "matched against the principal's 'departments'")


def test_two_rules_on_one_column_are_refused(tmp_path: Path) -> None:
    rules = (
        BASE_RULES
        + "  - {id: again, kind: attribute_scope, document: department, principal: departments}\n"
    )
    refuse(tmp_path, policy_text(rules=rules), "at most one attribute_scope rule per document")


def test_duplicate_rule_ids_are_refused(tmp_path: Path) -> None:
    rules = (
        BASE_RULES
        + "  - {id: clearance, kind: attribute_scope, document: region, principal: regions}\n"
    )
    refuse(tmp_path, policy_text(rules=rules), "rule ids must be unique")


def test_an_unknown_rule_kind_is_refused(tmp_path: Path) -> None:
    rules = BASE_RULES + "  - {id: deny, kind: deny_all}\n"
    refuse(tmp_path, policy_text(rules=rules), "rules")


def test_a_gate_tag_that_is_not_a_valid_value_is_refused(tmp_path: Path) -> None:
    refuse(tmp_path, policy_text(rules=BASE_RULES.replace("hold", "Has Space")), "gates")


def test_an_unknown_key_is_refused(tmp_path: Path) -> None:
    refuse(tmp_path, policy_text(header="version: 1\nbogus: 1\n"), "bogus")


def test_a_duplicate_yaml_key_is_refused_not_last_wins(tmp_path: Path) -> None:
    refuse(tmp_path, policy_text(header="version: 1\nversion: 1\n"), "duplicate key 'version'")


def test_an_unhashable_yaml_key_is_a_configuration_error(tmp_path: Path) -> None:
    refuse(tmp_path, "version: 1\n? [a, b]\n: 1\n", "unhashable mapping key")


def test_the_wrong_version_is_refused(tmp_path: Path) -> None:
    refuse(tmp_path, policy_text(header="version: 2\n"), "version")


@pytest.mark.parametrize("body", ["- a list\n", "just text\n", ""])
def test_a_document_that_is_not_a_mapping_is_refused(tmp_path: Path, body: str) -> None:
    refuse(tmp_path, body, "must be a YAML mapping")


def test_invalid_yaml_is_refused(tmp_path: Path) -> None:
    refuse(tmp_path, "version: [unclosed\n", "not valid YAML")


def test_an_oversize_file_is_refused(tmp_path: Path) -> None:
    refuse(tmp_path, "# " + "x" * MAX_POLICY_BYTES + "\n", "exceeds")


def test_a_missing_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="cannot be read"):
        load_policy(str(tmp_path / "absent.yaml"))


def test_every_platform_action_is_flagged_as_platform_scope() -> None:
    platform = {a for a in Action if a.scope is ActionScope.PLATFORM}
    assert platform == {Action.FLAGS_WRITE}
