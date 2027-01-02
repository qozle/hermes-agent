"""Which ``[SKILL_PRUNED: ...]`` markers speak for a skill.

A marker is plain text, so a web page, an email or a file can hold one. It counts in a ``skill_view``
result, for the skill that call named, and in a compaction handoff's own summary. Anywhere else it is
quoted text, and a summary that repeats it has it replaced.
"""

from __future__ import annotations

import re
from typing import Any, Iterator

from agent.context_compressor_handoff_layout import handoff_summary_text
from agent.context_compressor_prompt_rules import _display_text
from agent.context_compressor_tail import is_demoted_stub, skill_view_names_by_call_id
from agent.context_compressor_user_text import _content_text_for_contains

# Stands for a marker a summary repeated from text that may not speak for a skill.
_QUOTED_MARKER = "[quoted: skill prune marker]"


def _rows_with_marker_names(messages: list) -> Iterator[tuple[dict, str, list[str]]]:
    """``(row, called_skill, marked)`` per message: the skill a tool row's ``skill_view`` call named (``""``
    for any other row) and the skill names the row's markers count for."""
    from agent.context_compressor import _extract_pruned_skill_names, _tc_get

    calls: dict[str, str] = {}
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        called, marked = "", []
        if msg.get("role") == "assistant":
            # A call id can be used again: a result answers the newest call that carries its id.
            for call in msg.get("tool_calls") or []:
                calls.pop(str(_tc_get(call, "id") or ""), None)
            calls.update(skill_view_names_by_call_id([msg]))
        elif msg.get("role") == "tool" and (called := calls.get(str(msg.get("tool_call_id") or ""), "")):
            own = _display_text(called, quote="'")
            text = _content_text_for_contains(msg.get("content"))
            marked = [name for name in _extract_pruned_skill_names(text) if name == own]
        marked += _extract_pruned_skill_names(handoff_summary_text(msg))
        yield msg, called, marked


def pruned_skill_marker_names(messages: list) -> list[str]:
    """Skill names the markers in *messages* count for, first seen first."""
    return list(dict.fromkeys(name for _, _, marked in _rows_with_marker_names(messages) for name in marked))


def _collect_ghosted_skill_names(turns: list[dict[str, Any]]) -> list[str]:
    """Skills about to be lost in compaction, whatever their size: marked or plain ``skill_view`` stubs, raw
    ``skill_view`` bodies, and skills a ``/skill``, bundle or auto-load turn carried inline."""
    from agent.context_compressor import _skill_view_failed
    from agent.skill_commands import skills_loaded_by_scaffold

    names: list[str] = []
    for msg, called, marked in _rows_with_marker_names(turns):
        names += marked
        content = msg.get("content")
        text = _content_text_for_contains(content)
        if msg.get("role") == "user":
            names += skills_loaded_by_scaffold(text)
        elif called and not _skill_view_failed(content) and not is_demoted_stub(text):
            names.append(called)
    return [name for name in dict.fromkeys(names) if name]


def skill_names_for_summary(turns: list[dict[str, Any]], previous_summary: str | None) -> list[str]:
    """Every skill a summary of *turns* may carry a marker for; *previous_summary* is the handoff it updates."""
    from agent.context_compressor import _extract_pruned_skill_names

    return list(dict.fromkeys(_collect_ghosted_skill_names(turns) + _extract_pruned_skill_names(previous_summary or "")))


def quote_foreign_skill_markers(text: str, names: list[str]) -> str:
    """*text* with each marker for a skill outside *names* replaced. A summarizer repeats markers it reads, and
    those in a handoff's summary count, so this runs on a summary before it becomes one."""
    from agent.context_compressor import _SKILL_PRUNED_MARKER_RE

    own = {_display_text(name, quote="'") for name in names}
    return re.sub(
        _SKILL_PRUNED_MARKER_RE.pattern + r"\]?",
        lambda found: found.group(0) if found.group(1) in own else _QUOTED_MARKER,
        text,
    )


def _reinject_pruned_skill_markers(summary: str, skill_names: list[str]) -> str:
    """Deterministically restore prune markers the summarizer dropped.
    Presence is checked against the canonical marker string; the appended block is plain body text (no
    handoff prefix/scaffolding) and is redacted like all others."""
    from agent.context_compressor import _PRUNED_SKILLS_SECTION_HEADING, _redact_compaction_text, _skill_pruned_marker

    missing = [_skill_pruned_marker(name) for name in skill_names if _skill_pruned_marker(name) not in summary]
    if not missing:
        return summary
    # How to react to the markers is the handoff's Skill Safety Rule (``with_skill_safety_rule``), not repeated here.
    return summary + _redact_compaction_text("\n\n" + _PRUNED_SKILLS_SECTION_HEADING + "\n" + "\n".join(missing))
