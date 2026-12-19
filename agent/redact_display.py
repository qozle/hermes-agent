"""Shared non-printable-code-point stripper for secret-display masking.

Used by ``agent/redact.py::mask_secret`` so a masked secret (``hermes config`` / ``status`` /
``dump``) never emits multiline, invisible or reordering bytes into display output: it drops
every control (Cc) and format (Cf — including a bidi override such as U+202E, an isolate such as
U+2066-U+2069, and ZWJ/ZWNJ) code point, every private-use/unassigned/surrogate code point, and
the line/paragraph separators (Zl/Zp).

It converges with ``agent/sentinel_io.py::normalize_reason_text`` and
``agent/lsp/reporter.py::_sanitize_field`` on one more rule: every OTHER category-Zs separator
(NBSP, the CJK ideographic space, ...) becomes a plain space instead of being deleted, so a
credential whose head/tail bytes happen to carry one still reads as two separate pieces rather
than two bytes glued together. ``gateway/platforms/base.py::_log_safe_path`` and
``agent/turn_context_compaction.py::_flatten_card_title`` are a different, deliberate shape —
they substitute a fixed placeholder (``"?"``/``" "``) for EVERY non-printable code point,
including Zs, because their job is a single safe log/title line rather than a readable display
of the surrounding bytes.
"""
from __future__ import annotations

import unicodedata


def strip_display_unsafe(value: str) -> str:
    """Drop every non-printable code point from *value* (see module docstring).

    Used by ``agent/redact.py::mask_secret`` so a masked secret (``hermes config`` /
    ``status`` / ``dump``) never emits multiline, invisible or reordering bytes into display
    output.
    """
    return "".join(
        " " if unicodedata.category(ch) == "Zs" else ch
        for ch in value
        if unicodedata.category(ch) == "Zs" or ch.isprintable()
    )
