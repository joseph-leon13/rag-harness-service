"""A strict YAML loader shared by the operator-supplied YAML files (domain profiles, policies).

PyYAML keeps the last of two equal keys silently, which for a policy or a profile means a typo
changes meaning without an error. This loader refuses a repeated key and an unhashable key.
"""

from typing import Any

import yaml

from rag_harness_service.core.exceptions import ConfigurationError


def unique_key_loader(subject: str) -> type[yaml.SafeLoader]:
    """A SafeLoader class that names `subject` (for example "Domain profile") in its errors."""

    class _UniqueKeyLoader(yaml.SafeLoader):
        """SafeLoader that refuses a mapping key written twice."""

        def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
            seen: set[Any] = set()
            for key_node, _ in node.value:
                key = self.construct_object(key_node, deep=True)
                try:
                    duplicate = key in seen
                except TypeError as exc:
                    raise ConfigurationError(
                        f"{subject} has an unhashable mapping key {key!r} (line "
                        f"{key_node.start_mark.line + 1}); keys must be scalars"
                    ) from exc
                if duplicate:
                    raise yaml.constructor.ConstructorError(
                        None, None, f"duplicate key {key!r}", key_node.start_mark
                    )
                seen.add(key)
            return super().construct_mapping(node, deep=deep)

    return _UniqueKeyLoader


def load_unique_yaml(text: str, *, subject: str) -> Any:
    """Parse `text` with duplicate-key refusal. Raises yaml.YAMLError or ConfigurationError."""
    return yaml.load(text, Loader=unique_key_loader(subject))  # noqa: S506  (a SafeLoader subclass)
