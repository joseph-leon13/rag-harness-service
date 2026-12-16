"""`rag-eval`: fetch datasets, run the benchmark, compare, gate and freeze runs.

Exit codes follow `evals.runs.compare`: 0 ok, 1 a gate (or a doctor check) failed, 2 refused (runs
not comparable, a missing or invalid env file or config, a guard; `doctor` too). Errors print one
line to stderr and never echo a credential: the settings errors name fields, the database guard
names only the database.

Running a config needs the eval host's env file (default `.env.eval`: GATEWAY_BASE_URL,
GATEWAY_API_KEY with the eval host's own scoped key, EMBEDDING_ALIAS, and for Postgres
DATABASE_URL naming a database that ends in `_eval`).

A config with a `retrieval:` section (benchmarks/configs/lexical_only.yaml, hybrid_rrf.yaml) runs
keyword-only or hybrid retrieval over a profile-built index. `run --set retrieval.rrf_k=20` (also
`candidate_k`, `bm25.k1`, `bm25.b`; repeatable) tunes one run without editing the file and is
recorded in the manifest. `sanity RUN` checks a lexical-only run against the BM25 band in the rules.

`run --e2e [--repeats N] [--chat-alias A]` also answers every question through the service's own
answer path. Such a run file holds question and passage text: it stays local (`.cache/rag-eval`,
gitignored) and `freeze` refuses it without `--include-answer-text`.
"""

import argparse
import asyncio
import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Final

import yaml
from pydantic import ValidationError

from rag_harness_service.core.exceptions import ServiceError
from rag_harness_service.evals.datasets.beir import DatasetFormatError
from rag_harness_service.evals.datasets.cache import (
    PROJECT_ROOT,
    DatasetCacheError,
    cached_dataset,
    ensure_dataset,
    resolve_cache_dir,
)
from rag_harness_service.evals.datasets.registry import DATASETS, get_spec, load_dataset
from rag_harness_service.evals.e2e import OUTCOMES
from rag_harness_service.evals.embedding_cache import EmbeddingCacheError
from rag_harness_service.evals.environment import (
    DEFAULT_ENV_FILE,
    EvalEnvironment,
    EvalEnvironmentError,
    build_environment,
    load_settings,
)
from rag_harness_service.evals.run_config import RunConfigError, load_run_config
from rag_harness_service.evals.runner import EvalRunError, execute_run
from rag_harness_service.evals.runs.compare import (
    EXIT_GATE_FAILED,
    EXIT_OK,
    EXIT_REFUSED,
    ComparisonRefused,
    bm25_sanity,
    compare,
    gate,
    render_json,
    render_markdown,
)
from rag_harness_service.evals.runs.storage import RunData, freeze, load_run, write_run
from rag_harness_service.evals.schemas import DecisionRules
from rag_harness_service.evals.synthetic.facts import GenerationError
from rag_harness_service.evals.synthetic.generator import GenConfig, generate, write_dataset
from rag_harness_service.gateway.types import ModelProvider

DEFAULT_RULES: Final = PROJECT_ROOT / "benchmarks" / "decision_rules.yaml"
DEFAULT_BASELINES: Final = PROJECT_ROOT / "benchmarks" / "baselines"
HEADLINE_METRICS: Final = ("ndcg@10", "recall@10", "recall@100", "mrr@10")
# Everything a command may refuse with; anything else is a bug and keeps its traceback.
USER_ERRORS: Final = (
    EvalEnvironmentError,
    RunConfigError,
    EvalRunError,
    EmbeddingCacheError,
    DatasetFormatError,
    DatasetCacheError,
    GenerationError,
    ServiceError,
    ComparisonRefused,
    ValidationError,  # a run, baseline or rules file that does not validate
    FileNotFoundError,
    FileExistsError,
)


@contextmanager
def _as_refusal() -> Iterator[None]:
    """For the few calls whose documented refusal is a plain ValueError (an unknown dataset or
    split, a bad baseline name). Scoped to those calls, so a ValueError from a bug elsewhere
    still shows its traceback."""
    try:
        yield
    except ValueError as error:
        raise EvalRunError(str(error)) from None


def load_rules(path: Path) -> DecisionRules:
    try:
        return DecisionRules.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except OSError as error:
        raise FileNotFoundError(f"cannot read the decision rules {path.name}") from error


# ------------------------------------------------------------------------------------ datasets


def _dataset_status(name: str, cache_dir: Path | None) -> str:
    spec = get_spec(name)  # names come from the registry itself
    if spec.kind == "fixture":
        return "committed fixture"
    if spec.kind == "beir":
        cached = cached_dataset(spec, cache_dir=cache_dir)
        return "cached" if cached is not None else "not cached (datasets fetch)"
    generated = resolve_cache_dir(cache_dir) / "datasets" / spec.name / "documents.jsonl"
    return "generated" if generated.is_file() else "not generated (synth generate)"


def _datasets_list(args: argparse.Namespace) -> int:
    for name, spec in sorted(DATASETS.items()):
        splits = ",".join(spec.splits)
        status = _dataset_status(name, args.cache_dir)
        print(f"{name:16} {spec.kind:10} v{spec.version:8} splits={splits:20} {status}")
    return EXIT_OK


def _datasets_fetch(args: argparse.Namespace) -> int:
    for name in args.names:
        with _as_refusal():
            spec = get_spec(name)
        if spec.kind != "beir":
            raise EvalRunError(f"{name} is not downloadable ({spec.kind}); nothing to fetch")
    for name in args.names:
        print(f"{name}: {ensure_dataset(get_spec(name), cache_dir=args.cache_dir)}")
    return EXIT_OK


def _synth_generate(args: argparse.Namespace) -> int:
    dataset = generate(GenConfig(seed=args.seed))
    manifest = write_dataset(dataset, args.out)
    counts = {k: v for k, v in manifest["counts"].items() if k != "per_tag"}
    print(f"wrote {args.out} (seed {args.seed}): {json.dumps(counts, sort_keys=True)}")
    return EXIT_OK


# ------------------------------------------------------------------------------------ run / gate


def _runs_root(args: argparse.Namespace) -> Path:
    return args.runs_dir if args.runs_dir else resolve_cache_dir(args.cache_dir) / "runs"


async def _execute(
    args: argparse.Namespace,
    *,
    dataset_name: str,
    split: str | None,
    model_provider: ModelProvider | None,
) -> RunData:
    config = load_run_config(args.config, args.overrides)
    with _as_refusal():
        dataset = load_dataset(dataset_name, split=split, cache_dir=args.cache_dir)
    env = build_environment(args.env_file, backend=args.backend, model_provider=model_provider)
    try:
        await env.open()
        return await execute_run(
            env,
            dataset,
            config,
            cache_dir=args.cache_dir,
            use_cache=not args.no_embedding_cache,
            limit=getattr(args, "limit", None),
            mode="e2e" if getattr(args, "e2e", False) else "retrieval",
            repeats=getattr(args, "repeats", 1),
            chat_alias=getattr(args, "chat_alias", None),
        )
    finally:
        await env.aclose()


def _print_headline(data: RunData) -> None:
    counts = data.summary.counts
    for metric in HEADLINE_METRICS:
        summary = data.summary.metrics.get(metric)
        if summary is not None and summary.mean is not None:
            print(f"  {metric:12} {summary.mean:.4f}  (n={summary.n})")
    print(
        f"  queries={counts['queries']} hidden_leaks={counts['hidden_leaks']} "
        f"permission_violations={counts['permission_violations']}"
    )
    answers = data.summary.e2e
    if answers is not None:
        outcomes = " ".join(f"{name}={answers[name]:g}" for name in OUTCOMES)
        print(f"  answers: {outcomes}")
        print(
            f"  all_n_correct_rate={answers['all_n_correct_rate']:.4f} "
            f"leak_count={answers['leak_count']:g}"
        )


def _run(args: argparse.Namespace, model_provider: ModelProvider | None) -> int:
    data = asyncio.run(
        _execute(args, dataset_name=args.dataset, split=args.split, model_provider=model_provider)
    )
    directory = write_run(_runs_root(args), data.manifest, data.items, data.summary)
    print(f"run written: {directory}")
    _print_headline(data)
    return EXIT_OK


def _compare(args: argparse.Namespace) -> int:
    report = compare(load_run(args.run_a), load_run(args.run_b), load_rules(args.rules))
    print(render_json(report) if args.format == "json" else render_markdown(report), end="")
    return EXIT_OK


def _gate(args: argparse.Namespace, model_provider: ModelProvider | None) -> int:
    baseline = load_run(args.baseline)
    rules = load_rules(args.rules)
    if args.candidate is not None:
        candidate = load_run(args.candidate)
    else:  # rerun what the baseline measured, under the config file
        ref = baseline.manifest.dataset
        candidate = asyncio.run(
            _execute(args, dataset_name=ref.name, split=ref.split, model_provider=model_provider)
        )
    result = gate(baseline, candidate, rules)
    for failure in result.failures:
        print(f"gate: {failure}")
    print("gate: " + ("passed" if result.exit_code == EXIT_OK else "FAILED"))
    return result.exit_code


def _sanity(args: argparse.Namespace) -> int:
    result = bm25_sanity(load_run(args.run), load_rules(args.rules))
    for failure in result.failures:
        print(f"sanity: {failure}")
    print("sanity: " + ("passed" if result.exit_code == EXIT_OK else "FAILED"))
    return result.exit_code


def _freeze(args: argparse.Namespace) -> int:
    with _as_refusal():
        frozen = freeze(
            args.run, args.baselines_dir, args.name, include_answer_text=args.include_answer_text
        )
    print(f"frozen: {frozen}")
    return EXIT_OK


# --------------------------------------------------------------------------------------- doctor


def _doctor(args: argparse.Namespace, model_provider: ModelProvider | None) -> int:
    return asyncio.run(_doctor_checks(args, model_provider))


async def _doctor_checks(args: argparse.Namespace, model_provider: ModelProvider | None) -> int:
    failed = 0

    def report(ok: bool, name: str, detail: str) -> None:
        nonlocal failed
        failed += 0 if ok else 1
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}")

    try:
        settings = load_settings(args.env_file, args.backend)
    except EvalEnvironmentError as error:
        report(False, "environment", str(error))
        return EXIT_REFUSED
    report(True, "environment", f"{args.env_file} loads, backend {args.backend}")
    if args.backend == "postgres":
        report(True, "database guard", "the database name ends with _eval")
    env: EvalEnvironment | None = None
    try:
        env = build_environment(args.env_file, backend=args.backend, model_provider=model_provider)
        if args.backend == "postgres":
            await env.open()
            report(True, "database", "role and schema verified")
        gateway = await env.models.verify({"EMBEDDING_ALIAS": settings.embedding_alias})
        report(True, "gateway", f"version {gateway.version}, aliases {list(gateway.aliases)}")
    except ServiceError as error:
        report(False, "gateway or database", f"{type(error).__name__}: {error}")
    finally:
        if env is not None:
            await env.aclose()
    return EXIT_GATE_FAILED if failed else EXIT_OK


# ----------------------------------------------------------------------------------------- parser


def _build_parser() -> argparse.ArgumentParser:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--env-file", default=argparse.SUPPRESS, type=Path)
    shared.add_argument("--cache-dir", default=argparse.SUPPRESS, type=Path)

    parser = argparse.ArgumentParser(prog="rag-eval", description=__doc__.split("\n\n")[0])
    parser.add_argument("--env-file", default=Path(DEFAULT_ENV_FILE), type=Path)
    parser.add_argument("--cache-dir", default=None, type=Path, help="default .cache/rag-eval")
    commands = parser.add_subparsers(dest="command", required=True)

    datasets = commands.add_parser("datasets", help="list or fetch datasets", parents=[shared])
    dataset_commands = datasets.add_subparsers(dest="datasets_command", required=True)
    dataset_commands.add_parser("list", parents=[shared]).set_defaults(handler=_datasets_list)
    fetch = dataset_commands.add_parser("fetch", parents=[shared])
    fetch.add_argument("names", nargs="+", metavar="NAME")
    fetch.set_defaults(handler=_datasets_fetch)

    synth = commands.add_parser("synth", help="the synthetic dataset", parents=[shared])
    synth_commands = synth.add_subparsers(dest="synth_command", required=True)
    generate_parser = synth_commands.add_parser("generate", parents=[shared])
    generate_parser.add_argument("--seed", type=int, required=True)
    generate_parser.add_argument("--out", type=Path, required=True)
    generate_parser.set_defaults(handler=_synth_generate)

    def add_execution_options(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--config", type=Path, required=True)
        sub.add_argument("--backend", choices=("memory", "postgres"), default="memory")
        sub.add_argument("--runs-dir", type=Path, default=None, help="default <cache>/runs")
        sub.add_argument("--no-embedding-cache", action="store_true")
        sub.add_argument(
            "--set",
            action="append",
            default=[],
            dest="overrides",
            metavar="KEY=VALUE",
            help="override a tuning knob of the config's retrieval section for this run "
            "(retrieval.rrf_k, retrieval.candidate_k, retrieval.bm25.k1, retrieval.bm25.b); "
            "recorded in the manifest",
        )

    run = commands.add_parser("run", help="run a config on a dataset", parents=[shared])
    run.add_argument("--dataset", required=True)
    run.add_argument("--split", default=None, help="default: the dataset's decision split")
    run.add_argument("--limit", type=int, default=None, help="only the first N queries")
    run.add_argument(
        "--e2e", action="store_true", help="also answer each question through RagService"
    )
    run.add_argument("--repeats", type=int, default=1, help="answer attempts per query (--e2e)")
    run.add_argument("--chat-alias", default=None, help="chat alias for answers (--e2e)")
    add_execution_options(run)
    run.set_defaults(handler=_run, needs_provider=True)

    compare_parser = commands.add_parser("compare", help="compare two runs", parents=[shared])
    compare_parser.add_argument("run_a", type=Path)
    compare_parser.add_argument("run_b", type=Path)
    compare_parser.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    compare_parser.add_argument("--format", choices=("md", "json"), default="md")
    compare_parser.set_defaults(handler=_compare)

    gate_parser = commands.add_parser("gate", help="gate a run on a baseline", parents=[shared])
    gate_parser.add_argument("--baseline", type=Path, required=True)
    gate_parser.add_argument(
        "--candidate", type=Path, default=None, help="gate this run, not a rerun"
    )
    gate_parser.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    add_execution_options(gate_parser)
    gate_parser.set_defaults(handler=_gate, needs_provider=True)

    sanity_parser = commands.add_parser(
        "sanity",
        help="check a full lexical-only decision-split run against the BM25 band (inclusive)",
        parents=[shared],
    )
    sanity_parser.add_argument("run", type=Path)
    sanity_parser.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    sanity_parser.set_defaults(handler=_sanity)

    freeze_parser = commands.add_parser(
        "freeze", help="publish a run as a baseline", parents=[shared]
    )
    freeze_parser.add_argument("run", type=Path)
    freeze_parser.add_argument("--name", required=True)
    freeze_parser.add_argument("--baselines-dir", type=Path, default=DEFAULT_BASELINES)
    freeze_parser.add_argument(
        "--include-answer-text",
        action="store_true",
        help="freeze an e2e run although it holds question and passage text",
    )
    freeze_parser.set_defaults(handler=_freeze)

    doctor = commands.add_parser("doctor", help="check the environment", parents=[shared])
    doctor.add_argument("--backend", choices=("memory", "postgres"), default="memory")
    doctor.set_defaults(handler=_doctor, needs_provider=True)
    return parser


def main(argv: Sequence[str] | None = None, *, model_provider: ModelProvider | None = None) -> int:
    """`model_provider` is a test seam: tests inject a fake model provider; the command line
    always builds the real `GatewayModelProvider` from the env file."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if getattr(args, "needs_provider", False):
            return args.handler(args, model_provider)
        return args.handler(args)
    except USER_ERRORS as error:
        parser.exit(EXIT_REFUSED, f"rag-eval: error: {error}\n")
