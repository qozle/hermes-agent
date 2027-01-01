"""The user's own words as compaction reads them: a row's text, and the lean summary's verbatim section."""

from __future__ import annotations

from typing import Any, Optional

from agent.compression_marker import ELISION_MARKER_MAX_LEN, elide
from agent.conversation_compression_scaffolding import _is_real_user_message
from agent.message_metadata import holds_owner_text

# Newest-first budget, straddler truncated; lives inside the single summary message.
_LEAN_USER_MESSAGES_BUDGET_CHARS = 24_000  # ~6K tokens
_LEAN_USER_MESSAGE_MAX_CHARS = 4_000
_LEAN_USER_MESSAGES_HEADING = "## User Messages (verbatim, newest first)"
_SYNTHETIC_USER_ROW_PREFIXES = (
    "[System:", "[CONTEXT", "[PRIOR CONTEXT", "[IMPORTANT: Background", "[Your active task list",
    "[Planning state preserved", "[ASYNC DELEGATION", "[OUT-OF-BAND", "Cronjob Response:",
)


def _part_text(item: Any) -> Optional[str]:
    """Text of a content part: the string itself, a dict's ``text``, else None."""
    return item if isinstance(item, str) else item.get("text") if isinstance(item, dict) else None


def _content_text_for_contains(content: Any) -> str:
    """Return a best-effort text view of message content (for substring checks only)."""
    if isinstance(content, list):
        return "\n".join(t for t in map(_part_text, content) if isinstance(t, str) and t)
    return "" if content is None else content if isinstance(content, str) else str(content)


def _synthetic_user_row(content: str) -> bool:
    """True for scaffolding user rows that carry no real user words."""
    if not isinstance(content, str) or not content.strip():
        return True
    return content.lstrip().startswith(_SYNTHETIC_USER_ROW_PREFIXES)


def _typed_user_text(content: str) -> str:
    """A ``/skill``, bundle or auto-load turn as the user typed it (``/skill do X``); other text unchanged.
    Its inline skill body is not the user's words — it is carried by a ``[SKILL_PRUNED: ...]`` marker instead."""
    from agent.skill_commands import describe_skill_invocation, skills_loaded_by_scaffold
    return (describe_skill_invocation(content, separator=" ") or "") if skills_loaded_by_scaffold(content) else content


def _build_verbatim_user_section(turns: list[dict[str, Any]]) -> str:
    """Compacted region's REAL user messages verbatim, newest-first under a char budget (straddler truncated); "" if none."""
    collected: list[str] = []
    used = 0
    for msg in reversed(turns):
        if not _is_real_user_message(msg):
            continue
        content = _typed_user_text(_content_text_for_contains(msg.get("content")))
        # A joined row holds the person's words behind whatever runtime text it opens with.
        if not content.strip() or (_synthetic_user_row(content) and not holds_owner_text(msg)):
            continue
        remaining = _LEAN_USER_MESSAGES_BUDGET_CHARS - used
        if remaining <= 0:
            break
        text = content.strip()
        if len(text) > remaining and remaining <= ELISION_MARKER_MAX_LEN:
            break  # no room for marker + content: a marker-only quote would overshoot the budget
        text = elide(text, min(_LEAN_USER_MESSAGE_MAX_CHARS, remaining))
        collected.append("> " + text.replace("\n", "\n> "))
        used += len(text)
    if not collected:
        return ""
    return (
        "\n\n" + _LEAN_USER_MESSAGES_HEADING + "\n"
        + "\n\n".join(collected)
        + "\n(Every real user message from the compacted region, quoted "
        "verbatim. These are the user's actual words and override any "
        "paraphrase of them above.)"
    )
