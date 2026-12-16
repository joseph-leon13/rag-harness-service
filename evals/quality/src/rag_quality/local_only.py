"""The local-only environment for DeepEval and RAGAS: set BEFORE either library is imported.

Both libraries send anonymous usage events by default, and both fall back to a hosted model when no
judge is given. These settings switch the events off, keep their files inside one build directory,
and stop DeepEval reading `.env` files from the working directory (a saved Confident AI key there
would silently turn on cloud upload). Variables that would route a judge or results to a hosted
service must be unset; `apply()` refuses to continue if any is set.

Environment variables are the weak half. The strong half is `egress_guard`, which refuses every
connection that is not loopback or the configured Gateway.
"""

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Final

# Must be unset: each would send a judge call, results or traces to a hosted service.
FORBIDDEN_VARIABLES: Final = (
    "CONFIDENT_API_KEY",
    "CONFIDENT_AI_API_KEY",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_API_BASE",
    "AZURE_OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
    "DEEPEVAL_UPDATE_WARNING_OPT_IN",
    # LangChain (a RAGAS dependency) ships prompts to LangSmith when these are set.
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
    "LANGCHAIN_TRACING_V2",
    "LANGCHAIN_TRACING",
    "LANGSMITH_API_KEY",
    "LANGCHAIN_API_KEY",
)
# DeepEval's switches that route the judge to a provider by settings alone: USE_LOCAL_MODEL,
# USE_AZURE_OPENAI, USE_GEMINI_MODEL, USE_LOCAL_EMBEDDINGS, ...
FORBIDDEN_SWITCH = re.compile(r"^USE_\w*(MODEL|EMBEDDING|EMBEDDINGS|OPENAI|LITELLM)$")


def local_only_environment(build_dir: Path) -> dict[str, str]:
    """The exact variables both libraries need for a run that sends nothing off the machine."""
    build = build_dir.resolve()
    return {
        # DeepEval
        "DEEPEVAL_TELEMETRY_OPT_OUT": "1",
        "DEEPEVAL_DISABLE_DOTENV": "1",
        "DEEPEVAL_NO_INSPECT_PROMPT": "1",
        "DEEPEVAL_AUTO_TRACE": "0",
        "DEEPEVAL_CACHE_FOLDER": str(build / "deepeval-cache"),
        "DEEPEVAL_RESULTS_FOLDER": str(build / "deepeval-results"),
        "DEEPEVAL_HOME": str(build / "deepeval-home"),
        # RAGAS: exactly "true" ("1" does not switch it off)
        "RAGAS_DO_NOT_TRACK": "true",
        "XDG_DATA_HOME": str(build / "xdg-data"),
        "TIKTOKEN_CACHE_DIR": str(build / "tiktoken"),
        # Hugging Face, defence in depth (RAGAS depends on `datasets`)
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }


def forbidden_set(environ: Mapping[str, str]) -> list[str]:
    """Names of set (non-empty) variables that would route data to a hosted service."""
    return sorted(
        name
        for name, value in environ.items()
        if value.strip() and (name in FORBIDDEN_VARIABLES or FORBIDDEN_SWITCH.match(name))
    )


def apply(build_dir: Path) -> None:
    """Refuse a hosted-service environment, then set the local-only one. Call before importing
    deepeval or ragas; both read some of these at import time."""
    offending = forbidden_set(os.environ)
    if offending:
        raise RuntimeError(
            "refusing to run: these variables would send data to a hosted service: "
            + ", ".join(offending)
        )
    environment = local_only_environment(build_dir)
    for key in ("DEEPEVAL_CACHE_FOLDER", "DEEPEVAL_RESULTS_FOLDER", "DEEPEVAL_HOME"):
        Path(environment[key]).mkdir(parents=True, exist_ok=True)
    os.environ.update(environment)
