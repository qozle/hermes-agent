"""Shared non-printable-code-point stripper for secret-display masking.

``str.isprintable()`` is the single category test every display scrubber in this tree now
converges on (see also ``agent/sentinel_io.py::normalize_reason_text`` and
``gateway/platforms/base.py::_log_safe_path``): it drops every control (Cc) and format (Cf —
including a bidi override such as U+202E, an isolate such as U+2066-U+2069, and ZWJ/ZWNJ)
code point, every private-use/unassigned/surrogate code point, the line/paragraph separators
(Zl/Zp), and every other category-Zs separator besides the ASCII space.
"""
from __future__ import annotations


def strip_display_unsafe(value: str) -> str:
    """Drop every non-printable code point from *value* (see module docstring).

    Used by ``agent/redact.py::mask_secret`` so a masked secret (``hermes config`` /
    ``status`` / ``dump``) never emits multiline, invisible or reordering bytes into display
    output.
    """
    return "".join(ch for ch in value if ch.isprintable())
