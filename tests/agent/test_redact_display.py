"""Tests for agent/redact_display.py::strip_display_unsafe (used by agent/redact.py's
mask_secret to keep a masked secret single-line and free of invisible/reordering bytes)."""
from __future__ import annotations

from agent.redact_display import strip_display_unsafe


def test_ordinary_ascii_unchanged():
    assert strip_display_unsafe("sk-abcd01234567890zzzz") == "sk-abcd01234567890zzzz"


def test_control_and_c1_dropped():
    assert strip_display_unsafe("ab\ncd\x00ef\x7fgh\x85ij") == "abcdefghij"


def test_zero_width_and_bidi_embedding_dropped():
    assert strip_display_unsafe("ab\u200bcd\u202eef") == "abcdef"


def test_isolates_dropped():
    for isolate in ("\u2066", "\u2067", "\u2068", "\u2069"):
        assert strip_display_unsafe(f"ab{isolate}cd") == "abcd", repr(isolate)


def test_line_and_paragraph_separators_dropped():
    assert strip_display_unsafe("ab\u2028cd\u2029ef") == "abcdef"
