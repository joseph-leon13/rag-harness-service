"""History compaction: pure pair-safe splitting plus the summarisation call.

Invariant (spec item 15): a human/AI pair is never split. `to_keep` always starts with a
HumanMessage and every AI message in it keeps the human that precedes it.
"""

from collections.abc import Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage

from rag_harness_service.harness.prompting import build_compaction_messages, message_text

MAX_SUMMARY_CHARS = 4000


def group_into_units(
    messages: Sequence[BaseMessage],
) -> tuple[list[BaseMessage], list[list[BaseMessage]]]:
    """Return (leading orphans, units). A unit is a HumanMessage plus the non-human messages that
    follow it (normally one AI answer; a trailing unit may be an unanswered human)."""
    first_human = next((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), None)
    if first_human is None:
        return list(messages), []
    orphans = list(messages[:first_human])
    units: list[list[BaseMessage]] = []
    for message in messages[first_human:]:
        if isinstance(message, HumanMessage):
            units.append([message])
        else:
            units[-1].append(message)
    return orphans, units


def split_for_compaction(
    messages: Sequence[BaseMessage], keep_pairs: int
) -> tuple[list[BaseMessage], list[BaseMessage]]:
    """Split into (to_summarize, to_keep), keeping the newest `keep_pairs` units whole.

    Leading AI messages with no human before them can never be kept (to_keep[0] must be a
    human), so they always go to `to_summarize`."""
    if keep_pairs < 1:
        raise ValueError("keep_pairs must be >= 1")
    orphans, units = group_into_units(messages)
    cut = max(0, len(units) - keep_pairs)
    to_summarize = orphans + [m for unit in units[:cut] for m in unit]
    to_keep = [m for unit in units[cut:] for m in unit]
    return to_summarize, to_keep


def count_units(messages: Sequence[BaseMessage]) -> int:
    return len(group_into_units(messages)[1])


async def summarize_messages(
    model: BaseChatModel, *, previous_summary: str | None, to_summarize: Sequence[BaseMessage]
) -> str:
    """One model call. The caller owns the breaker and the error policy."""
    response = await model.ainvoke(
        build_compaction_messages(previous_summary=previous_summary, to_summarize=to_summarize)
    )
    return message_text(response).strip()[:MAX_SUMMARY_CHARS]
