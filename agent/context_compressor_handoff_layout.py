"""Where compaction's markers sit in a handoff, and how a handoff takes in other text.

The runtime writes each marker at one place; the same strings can be quoted anywhere else in a row.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from agent.context_compressor_user_text import _content_text_for_contains, _part_text
from agent.conversation_compression_scaffolding import (
    _is_real_user_message, is_typed_runtime_row, is_user_role_scaffolding)
from agent.message_metadata import hidden_before_summary_merge

# Explicit end boundary: weak models otherwise read quoted headers as fresh
# user input or replay an assistant-role summary as their own output.
_SUMMARY_END_MARKER = "--- END OF CONTEXT SUMMARY — respond to the message below, not the summary above ---"

# Merged-into-tail case: prior tail content is kept BEFORE the summary inside
# these delimiters, so the summary prefix is not at content start.
_MERGED_PRIOR_CONTEXT_HEADER = "[PRIOR CONTEXT — for reference only; not a new message]"
_MERGED_SUMMARY_DELIMITER = "[END OF PRIOR CONTEXT — COMPACTION SUMMARY BELOW]"
# Stands for the delimiter in text moved ahead of a handoff's own one, so no reader splits at a quote of it.
_QUOTED_DELIMITER = "[quoted: end of prior context]"
# Stands for the end marker in a request restated on a handoff, which is split at that marker when read back.
_QUOTED_END_MARKER = "[quoted: end of context summary]"

# Prefixes the copy of a still-running user task that compaction re-states after
# the handoff boundary (#100818). A cron run's only user turn is the job prompt
# in the protected head, so compaction leaves it BEFORE the summary — and
# SUMMARY_PREFIX tells the model to do nothing when no user message follows.
# When the task is merged onto a carrier (the carrier ends the list, so a
# standalone user row would break alternation), the header right after the
# summary end marker is what ContextCompressor._has_merged_inflight_replay
# detects -- from content alone, so it survives SessionDB reload.
_INFLIGHT_TASK_REPLAY_HEADER = (
    "[STILL IN PROGRESS — this is the active request, restated after the "
    "compaction boundary because it was not finished yet. Continue it; do not "
    "start over.]"
)


def split_at_handoff_end(content: Any) -> tuple[str, str, str]:
    """``(before, marker, after)`` around the handoff's own end marker; ``marker`` is ``""`` when there is none.

    A merged handoff opens with the prior context, which can quote an older handoff whole, so the LAST marker is
    its own. Otherwise the summary leads and a kept row may quote one behind it, so the FIRST is.
    """
    text = _content_text_for_contains(content)
    if text.lstrip().startswith(_MERGED_PRIOR_CONTEXT_HEADER):
        return text.rpartition(_SUMMARY_END_MARKER)
    return text.partition("\n" + _SUMMARY_END_MARKER)


def leads_with_summary(content: Any) -> bool:
    """True when a handoff opens with its summary. It has no delimiter then: one further down is a quote."""
    from agent.context_compressor import ContextCompressor

    return ContextCompressor._starts_with_summary_prefix(_content_text_for_contains(content).lstrip())


def from_summary_on(text: str) -> str:
    """A handoff's ``text`` from its summary on: all of it when it leads with the summary or has no delimiter,
    else what follows the first delimiter, which is the handoff's own."""
    if leads_with_summary(text):
        return text
    _, delimiter, behind = text.partition(_MERGED_SUMMARY_DELIMITER)
    return behind if delimiter else text


def handoff_summary_text(message: dict) -> str:
    """A handoff row's own summary, ``""`` for any other row. What was joined to it is left out: prior context
    ahead of the delimiter, and a kept row or a restated request behind the end marker."""
    from agent.context_compressor import ContextCompressor

    if not ContextCompressor._is_context_summary_message(message):
        return ""
    text = _content_text_for_contains(message.get("content")).lstrip()
    if not (leads_with_summary(text) or text.startswith(_MERGED_PRIOR_CONTEXT_HEADER)
            or ContextCompressor._has_compressed_summary_metadata(message)):
        return ""  # an unmarked row that only quotes a handoff further down
    # A compaction summary is written with no end marker inside it, so the first one ends it.
    return from_summary_on(text).partition(_SUMMARY_END_MARKER)[0]


def cut_outside_summary(content: Any, cut: Callable[[Any], Any]) -> Any:
    """``content`` with ``cut`` run on what surrounds a handoff's summary, never on the summary itself.

    ``cut`` drops the tail of a text, or of the text parts of a list. A prior-context handoff shows it the text
    ahead of the delimiter and the text behind the end marker; a summary-first one only the text behind the
    marker. A row of neither layout is cut whole.
    """
    from agent.context_compressor import ContextCompressor

    parts = content if isinstance(content, list) else [content]
    texts = [text if isinstance(text, str) else "" for text in map(_part_text, parts)]
    opening = _content_text_for_contains(content).lstrip()
    prior = opening.startswith(_MERGED_PRIOR_CONTEXT_HEADER)
    if prior:
        # Text moved or merged ahead of a handoff has its delimiters quoted, so the first one is the handoff's own.
        first = next((i for i, text in enumerate(texts) if _MERGED_SUMMARY_DELIMITER in text), None)
    else:
        first = 0 if ContextCompressor._starts_with_summary_prefix(opening) else None
    if first is None:
        return cut(content)
    # The runtime writes the summary and its end marker into one part. Inside it the marker is found as
    # ``split_at_handoff_end`` finds it: the last behind prior context, else the first. With none, all is summary.
    marker = _SUMMARY_END_MARKER if prior else "\n" + _SUMMARY_END_MARKER
    starts = [text.find(_MERGED_SUMMARY_DELIMITER) if prior and i == first else 0 for i, text in enumerate(texts)]
    ends = [(text.rfind if prior else text.find)(marker, start) for text, start in zip(texts, starts)]
    last = next((i for i in range(first, len(parts)) if ends[i] >= 0), len(parts) - 1)

    def around(i: int) -> str:
        """Part ``i``'s text, one of ``first`` to ``last``, cut only outside the summary."""
        text, start = texts[i], starts[i]
        stop = ends[i] + len(marker) if i == last and ends[i] >= 0 else len(text)
        ahead = text[:start]
        kept = cut(ahead)
        if kept != ahead:
            kept += "\n\n"
        return kept + text[start:stop] + cut(text[stop:])

    if not isinstance(content, list):
        return around(0)
    result: list = []
    for i, part in enumerate(parts):
        if not first <= i <= last:
            result += cut([part])
        elif (text := around(i)) == texts[i]:
            result.append(part)
        else:
            result.append({**part, "text": text} if isinstance(part, dict) else text)
    return result


def quote_delimiter(content: Any) -> Any:
    """``content`` with each summary delimiter in it replaced, for text a summary is merged behind."""
    if isinstance(content, str):
        return content.replace(_MERGED_SUMMARY_DELIMITER, _QUOTED_DELIMITER)
    if not isinstance(content, list):
        return content
    return [quote_delimiter(part) if not isinstance(part, dict)
            else {**part, "text": quote_delimiter(part["text"])} if "text" in part else part
            for part in content]


def quote_request(request: str) -> str:
    """``request`` with each end marker and summary delimiter in it replaced, for text that goes into a summary
    or is restated behind one. Only the runtime writes the real lines."""
    return quote_delimiter(request.replace(_SUMMARY_END_MARKER, _QUOTED_END_MARKER))


def _drop_restatement(content: Any) -> Any:
    """``content`` without a request restated behind its end marker."""
    if isinstance(content, list):
        last = str(_part_text(content[-1]) or "") if content else ""
        return content[:-1] if last.lstrip().startswith(_INFLIGHT_TASK_REPLAY_HEADER) else content
    before, marker, after = split_at_handoff_end(content)
    return before + marker if marker and after.lstrip().startswith(_INFLIGHT_TASK_REPLAY_HEADER) else content


def _quoted(content: Any) -> list:
    """``content``'s non-empty parts, safe to put ahead of a handoff's own delimiter."""
    parts = []
    for part in content if isinstance(content, list) else [content]:
        text = _part_text(part)
        if isinstance(text, str):
            text = text.strip().replace(_MERGED_SUMMARY_DELIMITER, _QUOTED_DELIMITER)
            part = {**part, "text": text} if text and isinstance(part, dict) else text
        if part:
            parts.append(part)
    return parts


def handoff_as_prior_context(content: Any, reply: Any = None) -> Any:
    """A handoff's ``content`` with the summary and its end marker last, so a request can be restated behind them.

    ``reply``, and whatever the handoff held behind its marker, go ahead of the delimiter as prior context. A
    request already restated there is dropped: the caller restates the one it wants.
    """
    content = _drop_restatement(content or "")
    parts = content if isinstance(content, list) else [content]
    first = str(_part_text(parts[0]) or "").lstrip()
    if first.startswith(_MERGED_PRIOR_CONTEXT_HEADER):
        pieces = [*_quoted(reply), first.removeprefix(_MERGED_PRIOR_CONTEXT_HEADER).strip(), *parts[1:]]
    else:
        summary, _, behind = first.partition("\n" + _SUMMARY_END_MARKER)
        pieces = [*_quoted([behind, *parts[1:]]), *_quoted(reply),
                  f"{_MERGED_SUMMARY_DELIMITER}\n\n{summary.rstrip()}\n\n{_SUMMARY_END_MARKER}"]
    pieces = [piece for piece in pieces if piece]
    if all(isinstance(piece, str) for piece in pieces):
        return _MERGED_PRIOR_CONTEXT_HEADER + "\n" + "\n\n".join(pieces)
    return [{"type": "text", "text": piece} if isinstance(piece, str) else piece
            for piece in (_MERGED_PRIOR_CONTEXT_HEADER + "\n", *pieces)]


def kept_row_is_users(carrier: dict, behind: str) -> bool:
    """True when the text behind the carrier's end marker is a message of the person's own (the
    ``_force_user_leading`` layout), not a runtime note, a notice or a reply."""
    from agent.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY, ContextCompressor

    row = {**carrier, "content": behind}
    row.pop(COMPRESSED_SUMMARY_METADATA_KEY, None)
    if row.get("display_kind") == "hidden" and not hidden_before_summary_merge(carrier):
        row.pop("display_kind")  # ``hidden`` went on with the summary, not with the kept row
    if _is_real_user_message(row):
        return True
    # A message of theirs with a handoff block pasted into it reads as a handoff; here it stays theirs.
    return (row.get("role") == "user" and not is_typed_runtime_row(row) and not is_user_role_scaffolding(row)
            and ContextCompressor._is_context_summary_content(behind))


def join_handoff_reply(prev: dict, msg: dict) -> Optional[Any]:
    """The content ``prev`` takes when assistant ``msg`` is folded into it and either row is a handoff, else None.

    The survivor takes the handoff's mark. The other row's text becomes prior context, so the request restated on
    the handoff still follows its end marker and nothing that text quotes is read in its place.
    """
    from agent.context_compressor import (
        COMPRESSED_SUMMARY_HAS_USER_TURN_KEY, COMPRESSED_SUMMARY_METADATA_KEY, ContextCompressor,
        _append_text_to_content)

    if ContextCompressor._is_context_summary_message(msg):
        handoff, other = msg, prev
    elif ContextCompressor._is_context_summary_message(prev):
        handoff, other = prev, msg
    else:
        return None
    # Read before the survivor is marked. With two handoffs the later one's request wins.
    request = (ContextCompressor._merged_inflight_replay_text(msg)
               or ContextCompressor._merged_inflight_replay_text(prev))
    reply = other.get("content")
    prev[COMPRESSED_SUMMARY_METADATA_KEY] = True
    if COMPRESSED_SUMMARY_HAS_USER_TURN_KEY in handoff:
        prev[COMPRESSED_SUMMARY_HAS_USER_TURN_KEY] = handoff[COMPRESSED_SUMMARY_HAS_USER_TURN_KEY]
    if not _quoted(reply):
        return handoff.get("content")
    content = handoff_as_prior_context(handoff.get("content"), reply)
    if not request:
        return content
    return _append_text_to_content(content, f"\n\n{_INFLIGHT_TASK_REPLAY_HEADER}\n{quote_request(request)}")
