"""Why a gold document did not reach the answer: one tag per gold document of a query.

A run without a `retrieval:` section is dense-only, so only the tags that follow from the index
and the ranking exist:

- `absent_from_index`: the document was deleted, never indexed, or is not in the dataset;
- `hidden_expected`: the document is above the asker's clearance or in another tenant, so the
  asker must NOT get it (not a miss);
- `hit`: it ranks within the config's `top_k`;
- `ranked_too_low`: it is past `top_k`, or not among the top `depth_chunks` chunks at all.

The leg and stage tags (`never_fetched` with per-leg flags, `fused_out`, `filtered`) need the
staged retrieval pipeline (lexical and identifier legs, fusion, filtering) and are not produced
until it exists; `MissTag` already names them so a later runner adds them without a schema change.
"""

from collections.abc import Mapping, Sequence

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.evals.datasets.model import Asker, CorpusDoc
from rag_harness_service.evals.schemas import MissTag

# (doc_id) -> classification now, or None when the document is no longer in the index.
FinalState = Mapping[str, Classification | None]


def tag_gold_document(
    doc_id: str,
    *,
    corpus: Mapping[str, CorpusDoc],
    final: FinalState,
    asker: Asker,
    ranking: Sequence[str],
    top_k: int,
) -> MissTag:
    doc = corpus.get(doc_id)
    classification = final.get(doc_id)
    if doc is None or classification is None:
        return "absent_from_index"
    if doc.tenant_key != asker.tenant_key or classification.rank > asker.clearance.rank:
        return "hidden_expected"
    return "hit" if doc_id in ranking[:top_k] else "ranked_too_low"


def gold_documents(qrels: Mapping[str, int], hidden_doc_ids: frozenset[str]) -> list[str]:
    """Relevant documents (grade >= 1) plus the ones the asker must not receive, sorted."""
    return sorted({doc_id for doc_id, grade in qrels.items() if grade >= 1} | set(hidden_doc_ids))
