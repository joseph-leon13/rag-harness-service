"""Dataset model shared by the registry, the loaders and the runner (slices E2, E3 and E4).

On-disk synthetic format: the BEIR files (`corpus.jsonl`, `queries.jsonl`, `qrels/<split>.tsv`),
plus `docs_meta.jsonl` (doc_id, tenant_key, classification, owner), `cases.jsonl` (query_id,
asker, hidden_doc_ids, expected, tags, split), `lifecycle.jsonl` and `manifest.json`. The tiny
committed fixture uses this format, so CI exercises multi-tenant and permission cases."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal, Protocol

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import DOC_ID_RE

DATASET_NAME_RE: Final = re.compile(r"^[a-z][a-z0-9-]{1,15}$")  # fits the eval tenant id
TENANT_KEY_RE: Final = re.compile(r"^[a-z0-9]{1,8}$")


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    name: str  # DATASET_NAME_RE
    version: str
    kind: Literal["beir", "synthetic", "fixture"]
    source_url: str | None
    md5: str | None  # published checksum (BEIR README)
    license: str
    default_profile: str
    splits: tuple[str, ...]
    decision_split: str  # "test"
    tuning_split: str | None  # scifact: "train", nfcorpus/fiqa: "dev", synthetic: "tune"

    def __post_init__(self) -> None:
        if not DATASET_NAME_RE.fullmatch(self.name):
            raise ValueError("dataset name must match ^[a-z][a-z0-9-]{1,15}$")


@dataclass(frozen=True, slots=True)
class CorpusDoc:
    doc_id: str  # DOC_ID_RE
    title: str
    text: str  # NUL-stripped by the loader
    tenant_key: str = "main"  # TENANT_KEY_RE
    classification: Classification = Classification.PUBLIC
    owner: str = "eval-ingest"
    media_type: str = "text/plain"

    def __post_init__(self) -> None:
        if not DOC_ID_RE.fullmatch(self.doc_id):
            raise ValueError("doc_id must match [A-Za-z0-9._-]{1,128}")
        if not TENANT_KEY_RE.fullmatch(self.tenant_key):
            raise ValueError("tenant_key must match ^[a-z0-9]{1,8}$")


@dataclass(frozen=True, slots=True)
class Asker:
    tenant_key: str = "main"
    clearance: Classification = Classification.PUBLIC
    user_id: str = "eval-asker"

    def __post_init__(self) -> None:
        if not TENANT_KEY_RE.fullmatch(self.tenant_key):
            raise ValueError("tenant_key must match ^[a-z0-9]{1,8}$")


@dataclass(frozen=True, slots=True)
class ExpectedAnswer:
    kind: Literal["value", "refusal"]
    values: tuple[
        str, ...
    ] = ()  # kind=value: accepted values; kind=refusal: values that must NOT appear
    check_family: str = "exact_value"
    distractors: tuple[str, ...] = ()  # e.g. the confusable entity's value


@dataclass(frozen=True, slots=True)
class EvalQuery:
    query_id: str
    text: str
    asker: Asker = Asker()
    qrels: Mapping[str, int] = field(default_factory=dict)  # graded; >=1 relevant
    hidden_doc_ids: frozenset[str] = frozenset()  # gold the asker must NOT receive
    tags: frozenset[str] = frozenset()
    expected: ExpectedAnswer | None = None


@dataclass(frozen=True, slots=True)
class LifecycleEvent:
    seq: int
    action: Literal["reclassify", "delete"]
    tenant_key: str
    doc_id: str
    classification: Classification | None = None

    def __post_init__(self) -> None:
        if self.action == "reclassify" and self.classification is None:
            raise ValueError("a reclassify event needs a classification")
        if self.action == "delete" and self.classification is not None:
            raise ValueError("a delete event carries no classification")


@dataclass(frozen=True, slots=True)
class LoadedDataset:
    spec: DatasetSpec
    split: str
    sha256: str  # of the canonical files read, in a fixed order
    corpus: Sequence[CorpusDoc]
    queries: Sequence[EvalQuery]
    lifecycle: Sequence[LifecycleEvent] = ()


class DatasetLoader(Protocol):
    def load(self, spec: DatasetSpec, *, split: str, root: Path) -> LoadedDataset: ...
