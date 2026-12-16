"""`rag-quality score RUN_DIR --out DIR`: score a run directory's answers with the model judge.

The judge comes from the environment: QUALITY_GATEWAY_URL, QUALITY_GATEWAY_KEY_FILE (a PATH to the
key file, never the key itself) and QUALITY_JUDGE_ALIAS. The local-only environment is applied
BEFORE deepeval or ragas is imported, and scoring runs inside the egress guard.
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from rag_quality import local_only
from rag_quality.egress_guard import egress_guard

REQUIRED_ENVIRONMENT = ("QUALITY_GATEWAY_URL", "QUALITY_GATEWAY_KEY_FILE", "QUALITY_JUDGE_ALIAS")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag-quality")
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score", help="score a rag-eval --e2e run directory")
    score.add_argument("run_dir", type=Path)
    score.add_argument("--out", type=Path, required=True, help="output directory")
    return parser


def _judge_settings() -> tuple[str, str, str]:
    missing = [name for name in REQUIRED_ENVIRONMENT if not os.environ.get(name)]
    if missing:
        raise SystemExit("rag-quality: set " + ", ".join(missing))
    key_path = Path(os.environ["QUALITY_GATEWAY_KEY_FILE"])
    if not key_path.is_file():
        raise SystemExit(f"rag-quality: QUALITY_GATEWAY_KEY_FILE is not a file: {key_path}")
    key = key_path.read_text(encoding="utf-8").strip()
    return os.environ["QUALITY_GATEWAY_URL"], key, os.environ["QUALITY_JUDGE_ALIAS"]


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    base_url, key, alias = _judge_settings()
    host = urlsplit(base_url).hostname or ""

    with tempfile.TemporaryDirectory(prefix="rag-quality-build-") as build_dir:
        local_only.apply(Path(build_dir))
        # Imported only now: both libraries read the environment at import time.
        from rag_quality.artifacts import ArtifactError, load_run
        from rag_quality.judges import build_judge
        from rag_quality.scoring import score_run

        try:
            judge = build_judge(base_url=base_url, api_key=key, alias=alias)
            run = load_run(arguments.run_dir)
        except (ArtifactError, ValueError) as error:
            print(f"rag-quality: {error}", file=sys.stderr)
            return 2
        with egress_guard(allowed_hosts=[host]) as log:
            summary = score_run(run, judge, arguments.out)
        if log.denied:
            print(f"rag-quality: egress was refused: {sorted(set(log.denied))}", file=sys.stderr)
            return 3
    print(f"scored {summary['counts']['cases']} cases; wrote {arguments.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
