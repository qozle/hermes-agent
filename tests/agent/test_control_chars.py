"""Exhaustive-walk test for agent.control_chars.CONTROL_FORMAT_CHARS_RE.

F1987: the shared class was built by listing ranges the author happened to remember, and
missed 143 Cf code points (soft hyphen, the Arabic bidi marks, the tag-character block used
for text smuggling, ...) with different code points each time it was hand-rolled. This test is
the drift guard: it walks every code point once, asks ``unicodedata`` for its category, and
asserts the regex's own answer agrees with the categories the module docstring claims to cover
(Cc, Cf, Zl, Zp) — so a hand-edited literal, or a future Unicode-data upgrade that adds/removes
a code point in one of these categories, is caught here instead of in a scrubber's blind spot.
"""
from __future__ import annotations

import sys
import unicodedata

from agent.control_chars import CONTROL_FORMAT_CHARS_RE

_COVERED_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp"})


def test_class_matches_every_cc_cf_zl_zp_code_point_and_nothing_else():
    """Walk range(sys.maxunicode + 1): the regex must match exactly the code points whose
    unicodedata category is Cc, Cf, Zl or Zp, and no others. Red on dev 15a7d37bd5 and on
    a27c9cd16e (both miss most of Cf: soft hyphen U+00AD, U+061C, U+206A-U+206F, U+FFF9-U+FFFB,
    the tag characters U+E0001/U+E0020-U+E007F, among others)."""
    mismatches = []
    for cp in range(sys.maxunicode + 1):
        ch = chr(cp)
        should_match = unicodedata.category(ch) in _COVERED_CATEGORIES
        does_match = CONTROL_FORMAT_CHARS_RE.fullmatch(ch) is not None
        if should_match != does_match:
            mismatches.append((hex(cp), unicodedata.category(ch), should_match, does_match))
    assert not mismatches, f"{len(mismatches)} code point(s) disagree, first 10: {mismatches[:10]}"


def test_narrow_no_break_space_is_not_in_the_shared_class():
    """U+202F (narrow no-break space) is category Zs, not one of the four covered categories, so
    it must stay out of the shared class: tools/path_security.py's path-refusal check uses this
    class unextended and must not trip on a legitimate macOS screenshot filename ("Screenshot
    2026-01-01 at 1.02.03\u202fPM.png"). agent/redact.py adds U+202F back explicitly for its own
    secret-split detector, which has the opposite requirement."""
    assert CONTROL_FORMAT_CHARS_RE.fullmatch("\u202f") is None
