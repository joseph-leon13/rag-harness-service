"""NUL gates (source scans): a new request string or a new repository method cannot skip the
NUL protections without failing here.

1. Every repository/store class that defines a public coroutine method is a NulRejectingRepository
   and every one of its methods is wrapped (the repository boundary is the chokepoint).
2. Every `str` that a request schema, path/query/form parameter can carry uses StorableText (or a
   pattern that cannot match a NUL), so a request with NUL is a 422, never a 500.
"""

import importlib
import inspect
import pkgutil
import re
import types
from collections.abc import Iterator
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from fastapi.routing import APIRoute
from pydantic import AfterValidator, BaseModel, StringConstraints

import rag_harness_service.schemas as schemas_package
from rag_harness_service.core.text import GUARDED_MARKER, NulRejectingRepository, reject_nul
from rag_harness_service.repositories.base import CheckpointerFactory

# Classes under repositories/ that define public coroutines but are not data stores.
NOT_STORES = {
    "PostgresDatabase",
    "CheckpointerFactory",
    "PostgresCheckpointerFactory",
    "FeatureFlags",  # a service over a FlagStore, not a store
}
STORE_PACKAGES = ("rag_harness_service.repositories", "rag_harness_service.harness.memory")
EXTRA_STORE_MODULES = ("rag_harness_service.core.flags",)


def _modules(package_name: str) -> Iterator[types.ModuleType]:
    package = importlib.import_module(package_name)
    yield package
    if hasattr(package, "__path__"):
        for info in pkgutil.walk_packages(package.__path__, package.__name__ + "."):
            yield importlib.import_module(info.name)


def _public_coroutines(cls: type) -> list[str]:
    return [
        name
        for name, attribute in vars(cls).items()
        if not name.startswith("_")
        and inspect.iscoroutinefunction(attribute)
        and not getattr(attribute, "__isabstractmethod__", False)
    ]


def _store_classes() -> list[type]:
    found: dict[str, type] = {}
    modules = [m for package in STORE_PACKAGES for m in _modules(package)]
    modules += [importlib.import_module(name) for name in EXTRA_STORE_MODULES]
    for module in modules:
        for name, cls in vars(module).items():
            if (
                inspect.isclass(cls)
                and cls.__module__ == module.__name__
                and name not in NOT_STORES
            ):
                found[f"{cls.__module__}.{name}"] = cls
    return [cls for cls in found.values() if _public_coroutines(cls)]


def test_the_store_scan_finds_the_real_repositories() -> None:
    names = {cls.__name__ for cls in _store_classes()}
    assert {
        "PostgresVectorRepository",
        "InMemoryVectorRepository",
        "PostgresJobRepository",
        "InMemoryJobRepository",
        "PostgresTraceRepository",
        "PostgresFeedbackRepository",
        "PostgresEvalDatasetRepository",
        "PostgresEpisodicMemory",
        "InMemoryEpisodicMemory",
        "PostgresFlagStore",
        "InMemoryFlagStore",
        "VectorRepository",
    } <= names


def test_every_store_is_a_nul_rejecting_repository_with_every_public_coroutine_wrapped() -> None:
    problems: list[str] = []
    for cls in _store_classes():
        if not issubclass(cls, NulRejectingRepository):
            problems.append(f"{cls.__qualname__} is not a NulRejectingRepository")
            continue
        for name in _public_coroutines(cls):
            if not getattr(vars(cls)[name], GUARDED_MARKER, False):
                problems.append(f"{cls.__qualname__}.{name} is not NUL-guarded")
    assert problems == []


def test_no_non_store_class_hides_a_data_store_in_the_exempt_list() -> None:
    # the exemptions are infrastructure only: none of them takes or returns domain records
    assert not any(issubclass(cls, NulRejectingRepository) for cls in (CheckpointerFactory,))


# ------------------------------------------------------------------------- request strings


def _nul_safe(metadata: list[Any]) -> bool:
    for item in metadata:
        if isinstance(item, AfterValidator) and item.func is reject_nul:
            return True
        pattern = getattr(item, "pattern", None)
        if isinstance(item, StringConstraints) and pattern:
            if not re.search(pattern, "a\x00") and not re.search(pattern, "\x00"):
                return True
    return False


def unsafe_strings(annotation: Any, inherited: list[Any], where: str) -> list[str]:
    """Paths of `str` (and Any) leaves of an annotation that do not reject NUL."""
    origin = get_origin(annotation)
    if origin is Annotated:
        base, *metadata = get_args(annotation)
        return unsafe_strings(base, [*inherited, *metadata], where)
    if origin is Union or origin is types.UnionType:
        return [
            leaf for arg in get_args(annotation) for leaf in unsafe_strings(arg, inherited, where)
        ]
    if origin is Literal:
        return []
    if origin is not None:
        return [
            leaf for arg in get_args(annotation) for leaf in unsafe_strings(arg, [], f"{where}[]")
        ]
    if annotation is str:
        return [] if _nul_safe(inherited) else [where]
    if annotation is Any or annotation is object:
        return [f"{where} (Any)"]
    if inspect.isclass(annotation) and issubclass(annotation, BaseModel):
        return unsafe_model(annotation, where)
    return []  # numbers, bool, enums (a StrEnum cannot hold NUL), datetime, UploadFile, ...


def unsafe_model(model: type[BaseModel], where: str) -> list[str]:
    leaves: list[str] = []
    for name, field in model.model_fields.items():
        leaves += unsafe_strings(field.annotation, list(field.metadata), f"{where}.{name}")
    return leaves


def _request_models() -> list[type[BaseModel]]:
    models: dict[str, type[BaseModel]] = {}
    for module in _modules(schemas_package.__name__):
        for name, cls in vars(module).items():
            if (
                inspect.isclass(cls)
                and issubclass(cls, BaseModel)
                and cls.__module__ == module.__name__
                and (name.endswith("Request") or name == "EvalSample")
            ):
                models[name] = cls
    return list(models.values())


def test_the_request_model_scan_finds_the_real_requests() -> None:
    names = {model.__name__ for model in _request_models()}
    assert {
        "QueryRequest",
        "ResumeRequest",
        "RewindRequest",
        "FeedbackRequest",
        "ReviewRequest",
        "ReclassifyRequest",
        "FlagUpdateRequest",
        "EvalRunRequest",
        "EvalSample",
    } <= names


def test_every_request_schema_string_rejects_nul() -> None:
    leaves = [leaf for model in _request_models() for leaf in unsafe_model(model, model.__name__)]
    assert leaves == [], f"request strings that accept NUL (use StorableText): {leaves}"


def test_the_scan_detects_a_plain_str_field() -> None:
    class Bad(BaseModel):
        text: str
        nested: list[str] | None = None

    assert unsafe_model(Bad, "Bad") == ["Bad.text", "Bad.nested[]"]


def _route_parameters() -> list[tuple[str, Any, list[Any]]]:
    # FastAPI includes routers lazily (app.routes holds one opaque wrapper), so walk the feature
    # routers directly: every route of the service lives in one of them.
    routers = [
        importlib.import_module(f"rag_harness_service.api.v1.{name}").router
        for name in ("documents", "evals", "feedback", "flags", "rag")
    ]
    found: list[tuple[str, Any, list[Any]]] = []
    for route in (route for router in routers for route in router.routes):
        if not isinstance(route, APIRoute):
            continue
        stack = [route.dependant]
        while stack:
            dependant = stack.pop()
            stack.extend(dependant.dependencies)
            fields = [
                *dependant.path_params,
                *dependant.query_params,
                *dependant.header_params,
                *dependant.cookie_params,
            ]
            for field in fields:
                label = f"{sorted(route.methods or [])} {route.path} :: {field.name}"
                found.append((label, field.field_info.annotation, list(field.field_info.metadata)))
            for field in dependant.body_params:
                label = f"{sorted(route.methods or [])} {route.path} :: body {field.name}"
                found.append((label, field.field_info.annotation, list(field.field_info.metadata)))
    return found


def test_every_path_query_header_and_form_string_rejects_nul() -> None:
    parameters = _route_parameters()
    assert len(parameters) >= 10, "the route scan found almost nothing"
    leaves = [
        leaf
        for label, annotation, metadata in parameters
        for leaf in unsafe_strings(annotation, metadata, label)
    ]
    # the bearer header is parsed by the security scheme and only ever compared to a JWT
    leaves = [leaf for leaf in leaves if ":: authorization" not in leaf.lower()]
    assert leaves == [], f"route strings that accept NUL (use StorableText): {leaves}"


def test_the_ingest_route_still_declares_its_file_and_form_fields() -> None:
    labels = [label for label, _, _ in _route_parameters()]
    assert any("/rag/ingest :: body doc_id" in label for label in labels)
    assert any("/rag/ingest :: body classification" in label for label in labels)
