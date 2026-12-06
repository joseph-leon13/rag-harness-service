"""DomainProfile: the ONE place domain knowledge enters, as validated data. Core code never names
a domain; a deployment loads exactly one profile (Settings.domain_profile)."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Slug = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")]
CheckFamily = Literal["exact_value", "numeric", "identifier", "refusal"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AnalyzerSpec(_Strict):
    unicode_form: Literal["NFKC", "NFC"] = "NFKC"
    stopwords: Literal["none", "english_minimal"] = "english_minimal"  # Lucene's 33-word set
    stemmer: Literal["none", "english"] = "english"  # snowball "english"
    min_token_chars: int = Field(default=1, ge=1, le=10)
    max_token_chars: int = Field(default=64, ge=8, le=256)
    char_map: dict[str, str] = Field(default_factory=dict)  # 1-char key -> <=4-char value
    # Fixed (no profile setting): casefold; tokens = \w+; a token containing a digit is never
    # stemmed or stop-worded; identifier spans are emitted whole AND as their sub-tokens.

    @model_validator(mode="after")
    def _check_char_map(self) -> "AnalyzerSpec":
        for key, value in self.char_map.items():
            if len(key) != 1:
                raise ValueError("char_map keys must be exactly one character")
            if len(value) > 4:
                raise ValueError("char_map values must be at most four characters")
        return self


class IdentifierSpec(_Strict):
    kind: Slug
    pattern: str = Field(min_length=1, max_length=200)  # Python re; trusted operator data
    case: Literal["upper", "lower", "preserve"] = "upper"
    examples: list[str] = Field(min_length=1, max_length=50)  # each must fullmatch
    counter_examples: list[str] = Field(default_factory=list, max_length=50)  # none may match


class SynonymSpec(_Strict):
    groups: list[list[str]] = Field(default_factory=list, max_length=5000)
    distinct: list[tuple[str, str]] = Field(default_factory=list, max_length=5000)


class TableChunkingSpec(_Strict):
    formats: list[Literal["markdown", "csv"]] = ["markdown", "csv"]
    rows_per_chunk: int = Field(default=1, ge=1, le=50)
    parent_max_chars: int = Field(default=4000, ge=200, le=20000)


class ChunkingSpec(_Strict):
    strategy: Literal["recursive", "table_aware"] = "recursive"
    chunk_size: int | None = Field(default=None, ge=100, le=20000)  # None -> CHUNK_SIZE
    chunk_overlap: int | None = Field(default=None, ge=0)  # None -> CHUNK_OVERLAP
    table: TableChunkingSpec = TableChunkingSpec()

    @model_validator(mode="after")
    def _check_overlap(self) -> "ChunkingSpec":
        if (
            self.chunk_size is not None
            and self.chunk_overlap is not None
            and self.chunk_overlap >= self.chunk_size
        ):
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class CheckSpec(_Strict):
    families: list[CheckFamily] = ["exact_value", "refusal"]
    numeric_rel_tolerance: float = Field(default=0.0, ge=0.0, le=0.1)
    refusal_phrases: list[str] = ["Insufficient context in indexed documents."]


class DomainProfile(_Strict):
    schema_version: Literal[1]
    name: Slug
    version: int = Field(ge=1)
    description: str = Field(max_length=500)
    analyzer: AnalyzerSpec = AnalyzerSpec()
    identifiers: list[IdentifierSpec] = Field(default_factory=list, max_length=32)
    synonyms: SynonymSpec = SynonymSpec()
    chunking: ChunkingSpec = ChunkingSpec()
    checks: CheckSpec = CheckSpec()


@dataclass(frozen=True, slots=True)
class LoadedProfile:
    profile: DomainProfile
    source: str  # "builtin:default" or an absolute path
    checksum: str  # sha256 of canonical_json(profile.model_dump(mode="json"))
    analyzer_version: str  # "a1-" + digest(index-affecting parts)[:16]
    chunker_version: str  # "c1-" + digest(resolved chunking + splitter version)[:16]
    synonym_groups: Mapping[str, tuple[str, ...]]  # analyzed token -> its closed, sorted group
