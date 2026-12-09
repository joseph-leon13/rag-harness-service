"""Prompt assembly: loads the versioned prompt files and builds provider-safe message lists.

Chokepoint for the model-facing text: the system prompt is a single SystemMessage, followed by
strictly alternating human/AI history, followed by ONE final human message that holds the
untrusted-context block and the question (some providers behind the Gateway require strict
user/assistant alternation).
"""

import hashlib
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Final

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from rag_harness_service.core.safety import wrap_untrusted_context
from rag_harness_service.core.text import strip_nul
from rag_harness_service.harness.context import Skill
from rag_harness_service.models.domain import RetrievedChunk

PROMPTS_DIR: Final = Path(__file__).parent / "prompts"
SYNTHESIZE_PROMPT: Final = "synthesize"
COMPACTION_PROMPT: Final = "compaction"


@lru_cache(maxsize=8)
def load_prompt(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8").strip()


def prompt_version(name: str = SYNTHESIZE_PROMPT) -> str:
    """`name@<sha256[:12]>` of the prompt text: recorded on every trace."""
    digest = hashlib.sha256(load_prompt(name).encode("utf-8")).hexdigest()[:12]
    return f"{name}@{digest}"


def message_text(message: BaseMessage) -> str:
    """Plain text of a message, NUL-free (model output is persisted and checkpointed; Postgres
    cannot hold U+0000). Some providers return content blocks `[{"type": "text", "text": ...}]`."""
    content = message.content
    if isinstance(content, str):
        return strip_nul(content)
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type", "text") == "text":
            parts.append(str(block.get("text", "")))
    return strip_nul("".join(parts))


def build_system_message(*, skill: Skill | None, summary: str | None) -> SystemMessage:
    sections = [load_prompt(SYNTHESIZE_PROMPT)]
    if skill is not None:
        sections.append(f"## Skill: {skill.name}\n{skill.text.strip()}")
    if summary:
        sections.append(f"## Summary of earlier conversation\n{summary.strip()}")
    return SystemMessage(content="\n\n".join(sections))


def build_synthesis_messages(
    *,
    question: str,
    chunks: Sequence[RetrievedChunk],
    history: Sequence[BaseMessage],
    skill: Skill | None = None,
    summary: str | None = None,
) -> list[BaseMessage]:
    final = HumanMessage(content=f"{wrap_untrusted_context(chunks)}\n\nQuestion: {question}")
    return [build_system_message(skill=skill, summary=summary), *history, final]


def build_compaction_messages(
    *, previous_summary: str | None, to_summarize: Sequence[BaseMessage]
) -> list[BaseMessage]:
    lines = []
    for message in to_summarize:
        role = "User" if isinstance(message, HumanMessage) else "Assistant"
        lines.append(f"{role}: {message_text(message)}")
    previous = previous_summary.strip() if previous_summary else "(none)"
    body = f"Previous summary:\n{previous}\n\nConversation excerpt:\n" + "\n".join(lines)
    return [SystemMessage(content=load_prompt(COMPACTION_PROMPT)), HumanMessage(content=body)]
