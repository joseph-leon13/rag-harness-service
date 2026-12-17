"""NUL (U+0000) handling: the one place that knows Postgres cannot store it.

A Postgres `text` column and a `jsonb` value cannot hold U+0000 (psycopg raises DataError) while
the in-memory backend accepts it, so without a rule the two backends disagree and a request can
turn into a 500. The rule has four layers, all defined here:

1. `StorableText` is the ONE request-string type: a pydantic type that rejects NUL (422).
2. `strip_nul` / `strip_nul_deep` sanitise text the service generates or reads from a file or a
   model (document text, model output): those are never rejected, the NUL is removed.
3. `NulRejectingRepository` is the repository chokepoint: every public coroutine method of every
   repository subclass scans its arguments and raises `UnstorableTextError` (a ValueError) before
   touching storage, identically on both backends. A caller that forgets layers 1 and 2 cannot
   reintroduce the bug on one backend only.
4. The same wrapper is the runtime half of the visibility chokepoint: a repository method that
   takes a `scope` argument refuses anything that is not a `VisibilityScope` (TypeError) and a
   scope minted for another tenant than the `tenant_id` argument (ValueError), on every backend.
5. The API maps `UnstorableTextError` to a 422 as a last-resort backstop.
"""

import dataclasses
import functools
import inspect
from collections.abc import Callable, Mapping
from typing import Annotated, Any, Final

from pydantic import AfterValidator

NUL: Final = "\x00"
GUARDED_MARKER: Final = "__nul_guarded__"
NUL_MESSAGE: Final = "text must not contain the NUL character (U+0000)"


class UnstorableTextError(ValueError):
    """A value that no backend can store (it contains U+0000). Never echoes the value."""


def strip_nul(text: str) -> str:
    return text.replace(NUL, "") if NUL in text else text


def strip_nul_deep(value: Any) -> Any:
    """strip_nul over str, list, tuple and dict (keys and values): message content blocks."""
    if isinstance(value, str):
        return strip_nul(value)
    if isinstance(value, list):
        return [strip_nul_deep(item) for item in value]
    if isinstance(value, tuple):
        return tuple(strip_nul_deep(item) for item in value)
    if isinstance(value, dict):
        return {strip_nul_deep(key): strip_nul_deep(item) for key, item in value.items()}
    return value


def reject_nul(text: str) -> str:
    """Pydantic validator body: a ValueError becomes a 422 validation error."""
    if NUL in text:
        raise ValueError(NUL_MESSAGE)
    return text


StorableText = Annotated[str, AfterValidator(reject_nul)]
"""The shared request-string type: every request string that can reach storage uses it."""


def find_nul(value: object, path: str = "value") -> str | None:
    """Path of the first string inside `value` that holds a NUL, or None. Walks str, mappings,
    sequences, sets and dataclasses; numbers, enums-of-numbers, datetimes and callables are
    skipped, and a sequence of numbers (an embedding) is skipped without being iterated."""
    if isinstance(value, str):
        return path if NUL in value else None
    if value is None or isinstance(value, bool | int | float | bytes | Callable):
        return None
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            found = find_nul(getattr(value, field.name), f"{path}.{field.name}")
            if found:
                return found
        return None
    if isinstance(value, Mapping):
        for key, item in value.items():
            found = find_nul(key, f"{path}[key]") or find_nul(item, f"{path}[{key!r}]")
            if found:
                return found
        return None
    if isinstance(value, list | tuple | set | frozenset):
        items = list(value) if not isinstance(value, list | tuple) else value
        if items and isinstance(items[0], int | float) and not isinstance(items[0], bool):
            return None
        for index, item in enumerate(items):
            found = find_nul(item, f"{path}[{index}]")
            if found:
                return found
    return None


def _check_scope(owner: str, method: str, arguments: Mapping[str, Any]) -> None:
    """A `scope` argument must be a VisibilityScope for the `tenant_id` the call addresses."""
    if "scope" not in arguments:
        return
    # imported here: authz.* imports core.security.identity, which imports this module
    from rag_harness_service.authz.scope import VisibilityScope

    scope = arguments["scope"]
    if not isinstance(scope, VisibilityScope):
        raise TypeError(
            f"{owner}.{method}: scope must be a VisibilityScope minted by the policy engine, "
            f"got {type(scope).__name__}"
        )
    tenant_id = arguments.get("tenant_id")
    if tenant_id is not None and scope.tenant_id != tenant_id:
        raise ValueError(f"{owner}.{method}: the visibility scope belongs to another tenant")


def _guarded(method: Callable[..., Any]) -> Callable[..., Any]:
    signature = inspect.signature(method)

    @functools.wraps(method)
    async def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        bound = signature.bind(self, *args, **kwargs)
        for name, value in list(bound.arguments.items())[1:]:
            where = find_nul(value, name)
            if where is not None:
                raise UnstorableTextError(
                    f"{type(self).__name__}.{method.__name__}: argument {where} contains the NUL "
                    "character (U+0000), which cannot be stored"
                )
        _check_scope(type(self).__name__, method.__name__, bound.arguments)
        return await method(self, *args, **kwargs)

    setattr(wrapper, GUARDED_MARKER, True)
    return wrapper


class NulRejectingRepository:
    """Base of every repository/store ABC. Each concrete public coroutine method defined by a
    subclass is wrapped so its arguments are scanned for NUL before the body runs."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for name, attribute in list(vars(cls).items()):
            if (
                not name.startswith("_")
                and inspect.iscoroutinefunction(attribute)
                and not getattr(attribute, "__isabstractmethod__", False)
                and not getattr(attribute, GUARDED_MARKER, False)
            ):
                setattr(cls, name, _guarded(attribute))
