"""Ambient LangSmith / LangChain tracing is OFF for this process, and a tracing-enabling (or
telemetry content-capturing) environment is a startup refusal.

Why: with LANGSMITH_TRACING / LANGCHAIN_TRACING_V2 set (plus an endpoint and a key), LangChain
posts every model call's prompt text and the tracing key to that endpoint. Prompts here carry
tenant documents. The service never wants that, so there is ONE path (`enforce_tracing_off`) that

1. refuses to start when any tracing-enabling variable has an enabling value (the variable NAME is
   reported, never its value), and
2. forces the library switches off for the whole process (environment flags and the LangSmith
   global fallback), so a flag set later still cannot turn it on.

It runs in `build_container` (every app, whatever provider) and in `GatewayModelProvider.__init__`
(every model client, including a CLI's), so no construction path skips it.
"""

import os
from collections.abc import Mapping
from typing import Final

from rag_harness_service.core.exceptions import ConfigurationError

# Variables that turn tracing (or a LangChain v1 handler, or OTEL export) on when set to a truthy
# value. LANGSMITH_ENDPOINT / LANGCHAIN_ENDPOINT alone enable nothing; they only matter together
# with one of these, which this guard refuses and then forces off.
TRACING_FLAGS: Final = (
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
    "LANGCHAIN_TRACING_V2",
    "LANGCHAIN_TRACING",
    "LANGCHAIN_HANDLER",
    "LANGSMITH_OTEL_ENABLED",
)
_OFF_VALUES: Final = frozenset({"", "false", "0", "no", "off"})

# The service's own OpenTelemetry spans carry ids, durations, counts and status only (see
# core.observability). These variables are read by the instrumentation libraries themselves and
# would copy content into spans: HTTP headers (the Gateway key is one) and model messages. Any
# non-empty value is refused; the service passes every telemetry option explicitly.
CONTENT_CAPTURE_PREFIXES: Final = ("OTEL_INSTRUMENTATION_HTTP_CAPTURE_HEADERS_",)
CONTENT_CAPTURE_VARIABLES: Final = ("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT",)


def ambient_tracing_flags(environ: Mapping[str, str] | None = None) -> list[str]:
    """Names of the tracing flags whose value is not an explicit off value."""
    source = os.environ if environ is None else environ
    return [
        name for name in TRACING_FLAGS if source.get(name, "").strip().lower() not in _OFF_VALUES
    ]


def refuse_ambient_tracing(environ: Mapping[str, str] | None = None) -> None:
    flags = ambient_tracing_flags(environ)
    if flags:
        raise ConfigurationError(
            "tracing is enabled in the environment ("
            + ", ".join(flags)
            + "): it would send prompts and documents to a third party. Unset it; this "
            "service never sends prompts to a tracer."
        )


def content_capture_variables(environ: Mapping[str, str] | None = None) -> list[str]:
    """Names of the set (non-empty) variables that would copy content into telemetry."""
    source = os.environ if environ is None else environ
    return sorted(
        name
        for name, value in source.items()
        if value.strip()
        and (name.startswith(CONTENT_CAPTURE_PREFIXES) or name in CONTENT_CAPTURE_VARIABLES)
    )


def refuse_content_capture(environ: Mapping[str, str] | None = None) -> None:
    names = content_capture_variables(environ)
    if names:
        raise ConfigurationError(
            "telemetry content capture is enabled in the environment ("
            + ", ".join(names)
            + "): it would copy headers or prompts into exported spans. Unset it."
        )


def force_tracing_off() -> None:
    """Switches tracing off for the whole process, whatever the environment says later."""
    for name in TRACING_FLAGS:
        if name != "LANGCHAIN_HANDLER":
            os.environ[name] = "false"
    try:
        import langsmith
    except ImportError:  # langchain-core depends on it; without it there is nothing to switch off
        return
    langsmith.utils.get_env_var.cache_clear()
    langsmith.configure(enabled=False)


def enforce_tracing_off() -> None:
    """The one startup path: refuse an enabling environment (third-party tracing, or telemetry
    content capture), then force third-party tracing off."""
    refuse_ambient_tracing()
    refuse_content_capture()
    force_tracing_off()
