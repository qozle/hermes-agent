"""Deterministic clarify-answer extraction for the tool-result summary stub family
(``agent.context_compressor``'s ``_sum_*`` functions).

Split out as its own topical sibling so growth here does not add to context_compressor.py's
FILE_LINES ratchet (that file is already over its per-file cap and may only go down).
"""

from __future__ import annotations

import json
import re

# Runtime notices that clarify producers persisted as user_response before per-response
# status existed. Only status-less (legacy) entries are checked; explicit status wins.
_CLARIFY_NON_RESPONSE_PREFIXES = (
    "The user did not provide a response",  # tools/clarify_tool.TIMEOUT_RESPONSE
    "[user did not respond",  # gateway clarify delivery timeout
    "[clarify prompt could not be delivered",  # gateway UNDELIVERED*
    "[oneshot mode:",  # the former in-process `hermes -z` runner
)
# Matched whole: as a prefix these would also swallow real answers that start the same way.
_CLARIFY_NON_RESPONSE_TEXTS = (
    "The user cancelled. Use your best judgement to proceed.",  # classic CLI Ctrl+C
)

# Historical callbacks used repr(question) and repr(list[str]). Quoted fields
# must close before a suffix counts: user text can contain the suffix itself.
_CLARIFY_QUOTED_TEXT = r"(?:'[^'\\]*(?:\\.[^'\\]*)*'|\"[^\"\\]*(?:\\.[^\"\\]*)*\")"
_CLARIFY_HEADLESS_NOTICE = re.compile(
    r"\[(?:oneshot mode: no user available\. |"
    rf"single-query mode: no user available to answer {_CLARIFY_QUOTED_TEXT}\. )"
    r"(?:Make the most reasonable assumption you can and continue\.|"
    rf"Pick the best (?:option|subset) from \[{_CLARIFY_QUOTED_TEXT}"
    rf"(?:,\s*{_CLARIFY_QUOTED_TEXT})*\] using your own judgment and continue\.)\]",
    re.DOTALL,
)


def _is_clarify_non_response(item) -> bool:
    if not isinstance(item, str):
        return False
    text = item.strip()
    return (text in _CLARIFY_NON_RESPONSE_TEXTS
            or text.startswith(_CLARIFY_NON_RESPONSE_PREFIXES)
            or _CLARIFY_HEADLESS_NOTICE.fullmatch(text) is not None)


def _filter_legacy_clarify_answers(values):
    """Remove complete notices, including contiguous comma-normalized fragments."""
    answers = []
    index = 0
    while index < len(values):
        item = values[index]
        if isinstance(item, str) and item.strip().startswith((
            "[oneshot mode: no user available.",
            "[single-query mode: no user available to answer ",
        )):
            text = ""
            notice_end = None
            for end in range(index, len(values)):
                if not isinstance(values[end], str):
                    break
                text += ("," if end > index else "") + values[end].strip()
                if _CLARIFY_HEADLESS_NOTICE.fullmatch(text):
                    notice_end = end
                    break
            if notice_end is not None:
                index = notice_end + 1
                continue
        if not _is_clarify_non_response(item):
            answers.append(item)
        index += 1
    return answers


def _sum_clarify(name, args, content, content_len, line_count):
    from agent.compression_marker import elide
    from agent.context_compressor import _PRUNE_MIN_CHARS, _json_dict

    response_prefix = "[clarify] user responded: "
    # Strictly below _PRUNE_MIN_CHARS so the summary survives later prune passes via the
    # min_prune_chars guard and skips the >=200-char dedup.
    max_summary_chars = _PRUNE_MIN_CHARS - 1
    payload = _json_dict(content)
    responses = payload.get("responses")
    if not isinstance(responses, list) and "user_response" in payload:
        # Clarify results written before per-response status was introduced used
        # the response fields directly on the top-level object.
        responses = [payload]
    answers: list = []
    for entry in responses if isinstance(responses, list) else ():
        if isinstance(entry, dict) and (
            entry.get("status") == "answered"
            or ("status" not in entry and "user_response" in entry)
        ):
            value = entry.get("user_response")
            values = value if isinstance(value, list) else [value]
            # Pre-status sessions also stored timeout/delivery notices as user_response.
            # Only those legacy records need the old sentinel check; explicit status wins.
            # Drop just the notice items so other selections in the same entry survive.
            if "status" not in entry:
                # Scan complete envelopes, not the whole list: genuine selections
                # can surround a notice split by the old multi-select normalizer.
                values = _filter_legacy_clarify_answers(values)
            answers.extend(values)
    answers = [answer for answer in answers if isinstance(answer, str) and answer]
    if not answers:
        return "[clarify] asked user a question"
    # Escape lone UTF-16 surrogates so the message stays UTF-8/SQLite safe.
    serialized = json.dumps(answers[0] if len(answers) == 1 else answers,
                            ensure_ascii=False).encode("utf-8", errors="backslashreplace")
    return elide(response_prefix + serialized.decode("utf-8"), max_summary_chars)
