"""Query stage: normalize the question, embed it behind the breaker, analyze it for the lexical
and identifier legs."""

import unicodedata

from rag_harness_service.core.exceptions import ServiceError
from rag_harness_service.domain_profile.schema import LoadedProfile
from rag_harness_service.gateway.embeddings import build_embedder, embedding_identity
from rag_harness_service.gateway.errors import upstream_failure
from rag_harness_service.retrieval.contracts import ProcessedQuery, RetrievalRequest
from rag_harness_service.retrieval.deps import RetrievalDeps
from rag_harness_service.retrieval.lexical.analyzer import ProfileAnalyzer

_ANALYZERS: dict[tuple[str, str], ProfileAnalyzer] = {}
_MAX_CACHED_ANALYZERS = 8


def analyzer_for(profile: LoadedProfile) -> ProfileAnalyzer:
    """One analyzer per (profile content, analyzer version): building one compiles the profile's
    identifier patterns, which a request must not pay for."""
    key = (profile.checksum, profile.analyzer_version)
    analyzer = _ANALYZERS.get(key)
    if analyzer is None:
        if len(_ANALYZERS) >= _MAX_CACHED_ANALYZERS:
            _ANALYZERS.clear()
        analyzer = _ANALYZERS[key] = ProfileAnalyzer.from_loaded(profile)
    return analyzer


class QueryStage:
    def __init__(self, deps: RetrievalDeps) -> None:
        self._deps = deps

    async def process(self, request: RetrievalRequest) -> ProcessedQuery:
        deps = self._deps
        spec = deps.settings.embedding_spec
        alias = spec.alias
        embeddings = build_embedder(deps.models, spec)  # the query prefix is applied there
        breaker = deps.breakers.get(f"embed:{alias}")
        try:
            # The question is embedded exactly as asked: normalizing it first would change the
            # vector of a question that today embeds as written.
            vector = await breaker.call(lambda: embeddings.aembed_query(request.question))
        except ServiceError:  # includes CircuitOpenError: never relabel it as an upstream failure
            raise
        except Exception as exc:
            raise upstream_failure(exc, alias=alias, what="embedding call") from exc

        text = " ".join(unicodedata.normalize("NFKC", request.question).split())
        profile = deps.profile
        analyzer = analyzer_for(profile) if profile is not None else None
        config = request.config
        return ProcessedQuery(
            text=text,
            embedding=tuple(vector),
            embedding_model=embedding_identity(spec),
            lexical_terms=analyzer.query_terms(text) if analyzer and config.lexical else (),
            identifiers=analyzer.query_identifiers(text) if analyzer and config.identifier else (),
            analyzer_version=profile.analyzer_version if profile is not None else None,
        )
