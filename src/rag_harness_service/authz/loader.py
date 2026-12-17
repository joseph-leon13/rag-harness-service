"""Policy loading: parse, validate, and fail closed at startup.

Policies are trusted operator data. A wrong one must stop the service from starting, never decide a
request. Mechanics follow the domain profile loader: a built-in name or a file path, a size cap, a
loader that refuses duplicate keys, a strict schema, and a checksum for logs and run manifests.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import yaml
from pydantic import ValidationError

from rag_harness_service.authz.schema import Policy
from rag_harness_service.core.exceptions import ConfigurationError
from rag_harness_service.core.yaml_unique import load_unique_yaml

MAX_POLICY_BYTES: Final = 64 * 1024
_POLICIES_DIR: Final = Path(__file__).resolve().parent / "policies"
_BUILTIN_NAME_RE: Final = re.compile(r"[a-z][a-z0-9_]*")
ADMIN_ROLE_NAME: Final = "admin"


@dataclass(frozen=True, slots=True)
class LoadedPolicy:
    policy: Policy
    source: str
    checksum: str
    claim_by_role: dict[str, str]  # policy role -> the token role claim that grants it


def load_policy(ref: str, *, admin_role: str = ADMIN_ROLE_NAME) -> LoadedPolicy:
    """Resolve `ref` (`builtin:<name>`, a bare built-in name, or a file path) to a LoadedPolicy.

    `admin_role` is the token claim that grants the policy's `admin` role (the ADMIN_ROLE
    setting); every other role is granted by the claim of the same name.

    ConfigurationError on: an unreadable or oversize file; invalid YAML or a repeated key; a schema
    violation; a policy without exactly one classification_ceiling rule; a platform action on a
    role not marked platform; a default role that is a platform role; an unknown role or action;
    two roles granted by the same claim.
    """
    source, raw = _read_source(ref)
    policy = _parse(source, raw)
    claim_by_role = {name: name for name in policy.roles}
    if ADMIN_ROLE_NAME in claim_by_role:
        claim_by_role[ADMIN_ROLE_NAME] = admin_role
    if len(set(claim_by_role.values())) != len(claim_by_role):
        raise ConfigurationError(
            f"Authorization policy {source!r}: two roles would be granted by the same token claim"
        )
    canonical = json.dumps(
        {"policy": policy.model_dump(mode="json"), "claims": claim_by_role},
        sort_keys=True,
        separators=(",", ":"),
    )
    return LoadedPolicy(
        policy=policy,
        source=source,
        checksum=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        claim_by_role=claim_by_role,
    )


def _read_source(ref: str) -> tuple[str, bytes]:
    name = ref.removeprefix("builtin:")
    builtin = _POLICIES_DIR / f"{name}.yaml"
    try:
        if _BUILTIN_NAME_RE.fullmatch(name) and builtin.is_file():
            return f"builtin:{name}", builtin.read_bytes()
        path = Path(ref).expanduser().resolve()
        with path.open("rb") as handle:
            raw = handle.read(MAX_POLICY_BYTES + 1)
    except OSError as exc:
        raise ConfigurationError(
            f"Authorization policy {ref!r} is not a built-in name and cannot be read: "
            f"{exc.strerror}"
        ) from exc
    return str(path), raw


def _parse(source: str, raw: bytes) -> Policy:
    if len(raw) > MAX_POLICY_BYTES:
        raise ConfigurationError(
            f"Authorization policy {source!r} exceeds {MAX_POLICY_BYTES} bytes"
        )
    try:
        document = load_unique_yaml(raw.decode("utf-8"), subject="Authorization policy")
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise ConfigurationError(
            f"Authorization policy {source!r} is not valid YAML: {exc}"
        ) from exc
    if not isinstance(document, dict):
        raise ConfigurationError(f"Authorization policy {source!r} must be a YAML mapping")
    try:
        return Policy.model_validate(document)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors(include_input=False)
        )
        raise ConfigurationError(f"Authorization policy {source!r} is invalid: {problems}") from exc
