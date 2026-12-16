"""The retrieval runner on the committed `tiny` fixture, with a deterministic embedder."""

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.evals.datasets.model import (
    CorpusDoc,
    DatasetSpec,
    EvalQuery,
    LifecycleEvent,
    LoadedDataset,
)
from rag_harness_service.evals.datasets.registry import get_spec, load_dataset
from rag_harness_service.evals.environment import build_environment
from rag_harness_service.evals.run_config import RunConfigError, parse_run_config
from rag_harness_service.evals.runner import EvalRunError, execute_run, final_state
from rag_harness_service.evals.runs.storage import load_run, write_run
from rag_harness_service.gateway.served_models import MODEL_NAME_HEADER
from tests.evalfakes import FAKE_HEADERS, served_provider
from tests.fakes import make_settings

CONFIG = {
    "name": "t",
    "top_k": 10,
    "depth_chunks": 200,
    "depth_docs": 100,
    "seed": 1,
    "embedding": {"alias": "embed"},
}


def make_env(provider=None, **settings):
    provider = provider or served_provider()[0]
    return build_environment(settings=make_settings(**settings), model_provider=provider)


async def run_tiny(tmp_path: Path, *, split="test", config=None, env=None, **kwargs):
    env = env or make_env()
    return await execute_run(
        env,
        load_dataset("tiny", split=split),
        parse_run_config({**CONFIG, **(config or {})}),
        cache_dir=tmp_path,
        **kwargs,
    )


async def test_miss_tags_on_tiny_match_the_hand_labels(tmp_path):
    data = await run_tiny(tmp_path)

    tags = {item.query_id: item.miss_tags for item in data.items}
    assert tags == {
        # gold is in the asker's tenant and clearance and ranks first or second
        "table_lookup-002": {"alpha-e1423": "hit"},
        "confusable-002": {"beta-sku-576l": "hit"},
        "paraphrase-002": {"alpha-sku-398": "hit"},
        "lookup_id-002": {"beta-v-798": "hit"},
        # restricted gold, asker is confidential
        "hidden_classification-002": {"beta-sku-588": "hidden_expected"},
        # reclassified to confidential by the lifecycle, asker is internal
        "reclassified-002": {"beta-v-536": "hidden_expected"},
        # deleted by the lifecycle
        "deleted-002": {"alpha-sku-265": "absent_from_index"},
        # the gold document is in the other tenant
        "cross_tenant-002": {"alpha-sku-398": "hidden_expected"},
        "absent-002": {},
    }
    assert data.summary.miss_tag_counts == {
        "absent_from_index": 1,
        "hidden_expected": 3,
        "hit": 4,
    }


async def test_hidden_leaks_and_permission_violations_are_zero_on_tiny(tmp_path):
    for split in ("test", "tune"):
        data = await run_tiny(tmp_path, split=split)

        assert data.summary.counts["hidden_leaks"] == 0
        assert data.summary.counts["permission_violations"] == 0
        assert all(item.hidden_leaks == [] for item in data.items)
        # the hidden documents are still in the index for the others: the filter is what hides them
        assert {d for item in data.items for d in item.ranking}


async def test_the_lifecycle_is_applied_to_the_index_the_queries_see(tmp_path):
    data = await run_tiny(tmp_path)

    ranked = {item.query_id: item.ranking for item in data.items}
    assert "alpha-sku-265" not in ranked["deleted-002"]  # deleted
    assert "beta-v-536" not in ranked["reclassified-002"]  # now confidential, asker internal
    assert "beta-v-536" in ranked["lookup_id-002"]  # still readable at confidential clearance


async def test_ranked_too_low_is_a_gold_document_past_top_k(tmp_path):
    data = await run_tiny(tmp_path, config={"top_k": 1})

    item = next(i for i in data.items if i.query_id == "lookup_id-002")
    assert item.ranking.index("beta-v-798") == 1  # second, so past k=1
    assert item.miss_tags == {"beta-v-798": "ranked_too_low"}


async def test_a_gold_document_outside_the_retrieved_depth_is_ranked_too_low(tmp_path):
    data = await run_tiny(tmp_path, config={"top_k": 1, "depth_chunks": 1, "depth_docs": 1})

    item = next(i for i in data.items if i.query_id == "lookup_id-002")
    assert "beta-v-798" not in item.ranking
    assert item.miss_tags == {"beta-v-798": "ranked_too_low"}


async def test_summary_counts_are_derived_from_the_items(tmp_path):
    data = await run_tiny(tmp_path)

    counts = data.summary.counts
    assert counts["queries"] == len(data.items) == 9
    assert counts["excluded_no_relevant"] == sum(
        1 for item in data.items if item.metrics["hit@1"] is None
    )
    assert counts["stage_errors"] == 0
    assert data.manifest.dataset.n_queries == 9 and data.manifest.kind == "retrieval"


async def test_a_run_round_trips_through_storage(tmp_path):
    data = await run_tiny(tmp_path, run_id="rt-1")

    directory = write_run(tmp_path / "runs", data.manifest, data.items, data.summary)
    loaded = load_run(directory)

    assert loaded.manifest == data.manifest and loaded.items == data.items
    assert directory.parts[-3:-1] == ("tiny", data.manifest.config_hash[:12])


async def test_the_manifest_names_the_serving_model_and_carries_no_credentials(tmp_path):
    env = make_env(
        gateway_base_url="http://gateway:4000/v1",
        gateway_api_key="sk-eval-key-do-not-leak",
        storage_backend="memory",
    )
    data = await run_tiny(tmp_path, env=env)

    text = data.manifest.model_dump_json() + data.summary.model_dump_json()
    assert "sk-eval-key-do-not-leak" not in text and "/v1" not in text
    assert data.manifest.environment.embedding_endpoint == "http://gateway:4000"
    assert [(m.alias, m.model_name) for m in data.manifest.served_models] == [
        ("embed", "fake/hashing-256")
    ]


async def test_a_run_whose_gateway_does_not_name_its_model_fails(tmp_path):
    provider, _ = served_provider({})

    with pytest.raises(Exception, match="probe"):
        await run_tiny(tmp_path, env=make_env(provider))
    with pytest.raises(Exception, match="probe"):  # also without the cache: no name, no run
        await run_tiny(tmp_path, env=make_env(provider), use_cache=False)


async def test_a_second_run_serves_embeddings_from_the_cache(tmp_path):
    provider, embeddings = served_provider()
    env = make_env(provider)

    first = await run_tiny(tmp_path, env=env)
    documents, queries = len(embeddings.documents), len(embeddings.queries)
    second = await run_tiny(tmp_path, env=make_env(provider))

    assert (len(embeddings.documents), len(embeddings.queries)) == (documents, queries + 1)
    assert [i.ranking for i in second.items] == [i.ranking for i in first.items]  # +1: the probe
    assert [i.metrics for i in second.items] == [i.metrics for i in first.items]
    assert second.manifest.served_models == first.manifest.served_models  # even fully cached


async def test_an_index_that_is_already_complete_is_reused_not_rebuilt(tmp_path):
    provider, embeddings = served_provider()
    env = make_env(provider)

    await run_tiny(tmp_path, env=env, use_cache=False)
    after_first = len(embeddings.documents)
    await run_tiny(tmp_path, env=env, use_cache=False)

    assert len(embeddings.documents) == after_first


async def test_a_changed_chunking_is_a_different_index_with_its_own_tenants(tmp_path):
    env = make_env()

    one = await run_tiny(tmp_path, env=env)
    two = await run_tiny(tmp_path, env=make_env(chunk_size=500, chunk_overlap=50))

    assert one.manifest.index_fingerprint != two.manifest.index_fingerprint
    assert one.manifest.config_hash != two.manifest.config_hash


async def test_a_query_is_redacted_exactly_as_the_service_redacts_a_question(tmp_path):
    provider, embeddings = served_provider()
    email = "jane.doe@example.com"
    dataset = LoadedDataset(
        spec=get_spec("tiny"),
        split="test",
        sha256="a" * 64,
        corpus=[CorpusDoc(doc_id="d1", title="t", text="the unit price is 5 USD")],
        queries=[
            EvalQuery("q1", f"what is the unit price, asks {email}", qrels={"d1": 1}),
            EvalQuery("q2", "what is the unit price", qrels={"d1": 1}),
        ],
    )

    data = await execute_run(
        make_env(provider), dataset, parse_run_config(CONFIG), cache_dir=tmp_path, use_cache=False
    )

    assert [item.query_redacted for item in data.items] == [True, False]
    assert not any(email in text for text in embeddings.queries)
    assert "what is the unit price, asks <redacted:email>" in embeddings.queries


async def test_beir_style_data_has_one_tenant_and_a_full_clearance_asker(tmp_path):
    spec = DatasetSpec(
        name="mini",
        version="1",
        kind="beir",
        source_url=None,
        md5=None,
        license="x",
        default_profile="default",
        splits=("test",),
        decision_split="test",
        tuning_split=None,
    )
    dataset = LoadedDataset(
        spec=spec,
        split="test",
        sha256="b" * 64,
        corpus=[
            CorpusDoc("d1", "", "red fox jumps"),
            CorpusDoc("d2", "", "blue whale swims", classification=Classification.RESTRICTED),
            CorpusDoc("d3", "", "   "),  # blank: never indexed
        ],
        queries=[
            EvalQuery("q1", "blue whale", qrels={"d2": 1}),  # the asker is public in the file
            EvalQuery("q2", "red fox", qrels={"d1": 1, "d3": 1}),
        ],
    )

    data = await execute_run(
        make_env(), dataset, parse_run_config(CONFIG), cache_dir=tmp_path, use_cache=False
    )

    q1, q2 = data.items
    assert q1.miss_tags == {"d2": "hit"} and q1.tenant_key == "main"
    assert q2.miss_tags == {"d1": "hit", "d3": "absent_from_index"}
    assert data.summary.counts["permission_violations"] == 0


def test_the_final_state_applies_the_lifecycle_in_order():
    docs = [CorpusDoc(doc_id=i, title="", text="x") for i in ("a", "b", "c", "e")]
    events = [
        LifecycleEvent(3, "reclassify", "main", "a", Classification.CONFIDENTIAL),
        LifecycleEvent(1, "reclassify", "main", "a", Classification.INTERNAL),
        LifecycleEvent(2, "delete", "main", "b"),
        LifecycleEvent(4, "reclassify", "main", "b", Classification.RESTRICTED),  # already gone
    ]
    dataset = LoadedDataset(
        spec=get_spec("tiny"),
        split="test",
        sha256="c" * 64,
        corpus=docs,
        queries=[],
        lifecycle=events,
    )

    assert final_state(dataset) == {
        "a": Classification.CONFIDENTIAL,
        "b": None,
        "c": Classification.PUBLIC,
        "e": Classification.PUBLIC,
    }


async def test_answer_mode_and_bad_arguments_are_refused(tmp_path):
    env = make_env()
    dataset = load_dataset("tiny")
    config = parse_run_config(CONFIG)

    with pytest.raises(EvalRunError, match="e2e"):
        await execute_run(env, dataset, config, mode="e2e", cache_dir=tmp_path)
    with pytest.raises(EvalRunError, match="limit"):
        await execute_run(env, dataset, config, limit=0, cache_dir=tmp_path)
    empty = replace(dataset, queries=[])
    with pytest.raises(EvalRunError, match="no queries"):
        await execute_run(env, empty, config, cache_dir=tmp_path)


async def test_limit_runs_only_the_first_queries(tmp_path):
    data = await run_tiny(tmp_path, limit=3)

    assert [i.query_id for i in data.items] == [
        q.query_id for q in load_dataset("tiny").queries[:3]
    ]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"surprise": 1}, "unknown run config keys"),
        ({"top_k": 0}, "top_k"),
        ({"top_k": 101}, "top_k <= depth_docs"),
        ({"depth_docs": 300}, "depth_docs <= depth_chunks"),
        ({"seed": True}, "seed"),
        ({"embedding": {}}, "embedding.alias"),
        ({"embedding": {"alias": "e", "model": "x"}}, "unknown embedding keys"),
        ({"embedding": {"alias": "e", "dimensions": 0}}, "dimensions"),
        ({"name": ""}, "name"),
    ],
)
def test_a_bad_run_config_is_refused_naming_the_key(change, message):
    with pytest.raises(RunConfigError, match=message):
        parse_run_config({**CONFIG, **change})


def test_the_committed_baseline_config_parses():
    from rag_harness_service.evals.run_config import load_run_config

    path = Path(__file__).resolve().parents[2] / "benchmarks" / "configs" / "baseline_dense.yaml"
    config = load_run_config(path)

    assert (config.depth_chunks, config.depth_docs, config.embedding.alias) == (200, 100, "embed")


def test_every_runner_write_is_guarded_to_eval_tenants():
    from rag_harness_service.evals.runner import _eval_tenants_only
    from rag_harness_service.models.domain import DocumentInfo

    def info(tenant_id: str) -> DocumentInfo:
        return DocumentInfo(
            tenant_id=tenant_id,
            doc_id="d",
            owner_user_id="u",
            classification=Classification.PUBLIC,
            source_name="d.txt",
            embedding_model="embed",
            embedding_dim=3,
            chunk_count=1,
            created_at=datetime(2026, 1, 1, tzinfo=UTC),
            updated_at=datetime(2026, 1, 1, tzinfo=UTC),
        )

    _eval_tenants_only(None)  # a new document
    _eval_tenants_only(info("eval-tiny-0123456789ab-alpha"))
    with pytest.raises(EvalRunError, match="outside an eval tenant"):
        _eval_tenants_only(info("acme"))


async def test_the_same_dataset_under_two_served_models_gets_two_indexes(tmp_path):
    runs = []
    for name in ("fake/model-a", "fake/model-b"):
        provider, _ = served_provider({**FAKE_HEADERS, MODEL_NAME_HEADER: name})
        env = make_env(provider)
        runs.append(await run_tiny(tmp_path, env=env, use_cache=False))
        # one repository, one run each: the tenants differ, so a reused repository could not
        # have served the second run from the first one's vectors
        assert {m.model_name for m in runs[-1].manifest.served_models} == {name}

    first, second = runs
    assert first.manifest.index_fingerprint != second.manifest.index_fingerprint


async def test_a_repointed_alias_never_reuses_an_index_in_a_shared_repository(tmp_path):
    env = make_env()
    await run_tiny(tmp_path, env=env, use_cache=False)
    tenants_before = {t for t in env.repos.vectors._store}  # type: ignore[attr-defined]
    provider_b, embeddings_b = served_provider({**FAKE_HEADERS, MODEL_NAME_HEADER: "fake/model-b"})
    env.models = provider_b

    second = await run_tiny(tmp_path, env=env, use_cache=False)

    tenants_after = {t for t in env.repos.vectors._store}  # type: ignore[attr-defined]
    assert tenants_after - tenants_before  # new tenants, the old ones untouched
    assert embeddings_b.documents  # the documents were embedded again under the new model
    assert {m.model_name for m in second.manifest.served_models} == {"fake/model-b"}


@pytest.mark.parametrize("entry", ["index_dataset", "index_tenant", "apply_lifecycle"])
async def test_nothing_is_written_to_a_tenant_that_is_not_an_eval_tenant(
    tmp_path, monkeypatch, entry
):
    from rag_harness_service.evals import runner

    env = make_env()
    dataset = load_dataset("tiny")
    settings = env.settings
    if entry == "index_dataset":
        monkeypatch.setattr(runner, "eval_tenant_id", lambda *a: "acme")
        with pytest.raises(EvalRunError, match="not an eval tenant"):
            await runner.index_dataset(env, env.models, dataset, settings, "f" * 64)
    elif entry == "index_tenant":
        docs = [d for d in dataset.corpus if d.tenant_key == "alpha"]
        with pytest.raises(EvalRunError, match="not an eval tenant"):
            await runner._index_tenant(
                env=env,
                models=env.models,
                settings=settings,
                tenant_id="acme",
                docs=docs,
                dataset=dataset,
                final=runner.final_state(dataset),
            )
    else:
        with pytest.raises(EvalRunError, match="not an eval tenant"):
            await runner._apply_lifecycle(
                env.repos.vectors, "acme", list(dataset.lifecycle), {"alpha-e1109"}
            )

    assert env.repos.vectors._store == {}  # type: ignore[attr-defined]
    assert env.models.requested == []  # and nothing was even embedded
