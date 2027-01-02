"""Which user-role rows are runtime scaffolding rather than something the person typed."""

from __future__ import annotations

from typing import Any

from agent.message_metadata import holds_owner_text, mark_holds_owner_text
from agent.prompt_builder import STEER_DISPLAY_KIND

# Opening of the note ``agent.turn_stop_gates`` appends for late language-server verdicts. The row is durable
# and unflagged (a flag is lost on reload), so it is known by these words.
LSP_LATE_VERDICT_PREFIX = "[System note: the language server reported problems in files you edited this turn, after "

_SYNTHETIC_USER_PREFIXES = (
    "[System: Your previous response was truncated", "[System: The previous response was cut off",
    "[System: Your previous tool call", "[Your active task list was preserved across context compression]",
    "[IMPORTANT: Background process ", LSP_LATE_VERDICT_PREFIX,
)


def _message_text(message: Any) -> str:
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text") or part.get("content") or "") for part in content if isinstance(part, dict)
        )
    return ""


def _opening_text(message: Any) -> str:
    """The row's text as the opening checks read it: without the timestamp a gateway replay may put first."""
    return without_leading_timestamp(_message_text(message).strip())


def without_leading_timestamp(text: str) -> str:
    """``text`` without the ``[time]`` prefix a gateway replay may put before a user row."""
    if not text.startswith("["):
        return text
    from gateway.message_timestamps import strip_leading_message_timestamps

    return strip_leading_message_timestamps(text)[0].strip()


_SYNTHETIC_USER_FLAGS = (
    "_todo_snapshot_synthetic", "_empty_recovery_synthetic", "_verification_stop_synthetic", "_pre_verify_synthetic",
    "_dropped_toolcall_nudge", "_kanban_stop_synthetic",
)


def has_scaffolding_flag(message: dict) -> bool:
    """A runtime user-role row stamped by its producer (nudges, task-list snapshots)."""
    return any(message.get(f) for f in _SYNTHETIC_USER_FLAGS)


def is_typed_runtime_row(message: dict) -> bool:
    """A row the runtime gave a ``display_kind`` (notices, wakes, hidden rows). A /steer row has one too but is
    the person's own words."""
    kind = message.get("display_kind")
    return bool(kind) and kind != STEER_DISPLAY_KIND


def opens_as_scaffolding(message: dict) -> bool:
    """A flagged row, or one that opens with a runtime row's words (whatever may follow them)."""
    return has_scaffolding_flag(message) or _opening_text(message).startswith(_SYNTHETIC_USER_PREFIXES)


def is_late_lsp_note(message: Any) -> bool:
    return (isinstance(message, dict) and message.get("role") == "user"
            and _opening_text(message).startswith(LSP_LATE_VERDICT_PREFIX))


def is_user_role_scaffolding(message: dict) -> bool:
    """A runtime row in the user role, by flag or opening text (nudges, task-list snapshots, the late
    language-server note, single background-process completion and watch-match notices). A row that also holds
    the person's words (``holds_owner_text``) is not one, whatever it opens with; only a flag makes it one."""
    if holds_owner_text(message):
        return has_scaffolding_flag(message)
    return opens_as_scaffolding(message)


def _is_runtime_user_text(message: dict) -> bool:
    """A user row with none of the person's words: typed by the runtime, scaffolding, or compaction's own."""
    from agent.context_compressor import ContextCompressor

    return (is_typed_runtime_row(message) or is_user_role_scaffolding(message)
            or ContextCompressor._is_synthetic_compression_user_turn(message))


def _is_real_user_message(message: Any) -> bool:
    """Distinguish human intent from user-role runtime scaffolding.
    A row the runtime typed (a notice, a hidden wake) is not intent; a /steer is. A compaction summary flipped to
    ``role="user"`` for alternation is scaffolding and must not short-circuit anchor restoration."""
    if not isinstance(message, dict) or message.get("role") != "user":
        return False
    if is_typed_runtime_row(message) or is_user_role_scaffolding(message) or not _message_text(message).strip():
        return False
    from agent.context_compressor import ContextCompressor
    return not ContextCompressor._is_synthetic_compression_user_turn(message)


def is_runtime_turn_row(message: Any) -> bool:
    """A user row the runtime wrote to drive a turn (a typed notice, the late language-server note): not the
    person's words, but a live turn, so runtime context may be folded into it."""
    if not isinstance(message, dict) or message.get("role") != "user":
        return False
    from agent.context_compressor import ContextCompressor

    if ContextCompressor._is_context_summary_message(message):
        return False
    return is_typed_runtime_row(message) or (is_late_lsp_note(message) and not holds_owner_text(message))


def note_folded_user_row(survivor: dict, folded: dict) -> bool:
    """Call when the ``folded`` user row is merged behind ``survivor``. A join of the person's words with
    runtime text is marked as holding them and loses the runtime's flags; a blank ``survivor`` takes the type of
    runtime text folded into it. True when ``folded`` brings their words into a typed row, whose
    ``display_kind`` must then go."""
    from agent.context_compressor import ContextCompressor

    # A blank echo brings nothing, and a real handoff keeps being read as one.
    if not _message_text(folded).strip() or ContextCompressor._is_context_summary_message(folded):
        return False
    theirs = not _is_runtime_user_text(folded)
    # A blank row brings no words either: marking it would pass the runtime text off as the person's.
    if not theirs and not _message_text(survivor).strip():
        if is_typed_runtime_row(folded):
            survivor["display_kind"] = folded["display_kind"]
        return False
    # ``folded`` may be an earlier join: its words and its runtime text come along.
    if holds_owner_text(folded) or theirs == _is_runtime_user_text(survivor):
        mark_holds_owner_text(survivor)
        for flag in _SYNTHETIC_USER_FLAGS:
            survivor.pop(flag, None)
    return theirs and is_typed_runtime_row(survivor)


def _strip_stale_todo_snapshot(content: Any) -> Any:
    """Remove a previously merged todo-snapshot block from message content.
    Snapshots are appended to the trailing user turn, so a surviving header is stale; stripping before
    re-injection prevents accumulation across boundaries. A handoff's summary is not cut: it can quote the header."""
    from agent.context_compressor_handoff_layout import cut_outside_summary
    return cut_outside_summary(content, _cut_at_todo_header)


def _cut_at_todo_header(content: Any) -> Any:
    """``content``, a text or a part list, cut from the first todo-snapshot header on."""
    from tools.todo_tool import TODO_INJECTION_HEADER
    if isinstance(content, str):
        idx = content.find(TODO_INJECTION_HEADER)
        if idx == -1:
            return content
        return content[:idx].rstrip()
    if isinstance(content, list):
        cleaned = []
        for part in content:
            text = str(part.get("text") or "") if isinstance(part, dict) and part.get("type") == "text" else ""
            idx = text.find(TODO_INJECTION_HEADER) if text else -1
            if idx == -1:
                cleaned.append(part)
            elif stripped := text[:idx].rstrip():
                cleaned.append({**part, "text": stripped})
        return cleaned
    return content
