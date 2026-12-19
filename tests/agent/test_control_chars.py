"""Exhaustive-walk test for agent.control_chars.CONTROL_FORMAT_CHARS_RE.

F1987: the shared class was built by listing ranges the author happened to remember, and
missed 143 Cf code points (soft hyphen, the Arabic bidi marks, the tag-character block used
for text smuggling, ...) with different code points each time it was hand-rolled. This test is
the drift guard: it walks every code point once, asks ``unicodedata`` for its category, and
asserts the regex's own answer agrees with the categories the module docstring claims to cover
(Cc, Cf, Zl, Zp) — so a hand-edited literal, or a future Unicode-data upgrade that adds/removes
a code point in one of these categories, is caught here instead of in a scrubber's blind spot.

The literal is a frozen snapshot taken under Unicode 16.0 (Python 3.14's ``unicodedata``), the
newest data any supported Python (``>=3.11,<3.15``) ships. An OLDER interpreter's ``unicodedata``
has not assigned every code point that snapshot covers — Unicode 15 added seven Cf format
controls, U+13439-U+1343F, that Python 3.11's Unicode 14.0 data still calls Cn (unassigned) — so
the walk is interpreter-version-tolerant in one direction only: every Cc/Cf/Zl/Zp code point the
RUNNING interpreter reports must match (that can never regress, on any supported Python), but a
match on a code point the running interpreter calls anything other than Cc/Cf/Zl/Zp is only
acceptable when that code point is Cn — a future category (an assignment this snapshot already
anticipates) the running interpreter's older table has not caught up to yet. A match on a code
point in a REAL category outside Cc/Cf/Zl/Zp/Cn (e.g. Zs, like U+202F) would still fail: that is
the class covering something it does not claim to.
"""
from __future__ import annotations

import sys
import unicodedata

from agent.control_chars import CONTROL_FORMAT_CHARS_RE

_COVERED_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp"})


def test_class_matches_every_cc_cf_zl_zp_code_point_and_nothing_else():
    """Walk range(sys.maxunicode + 1) on the interpreter running the suite. Every code point
    whose unicodedata category is Cc, Cf, Zl or Zp must match — that holds on every supported
    Python, oldest or newest Unicode data alike. Any OTHER match is allowed only when the running
    interpreter calls that code point Cn (unassigned): U+13439-U+1343F are Cf on Python 3.14's
    Unicode 16.0 but still Cn on Python 3.11's Unicode 14.0, and the class (frozen from the 16.0
    walk) matches them either way. Red on dev 15a7d37bd5 and on a27c9cd16e (both miss most of Cf:
    soft hyphen U+00AD, U+061C, U+206A-U+206F, U+FFF9-U+FFFB, the tag characters
    U+E0001/U+E0020-U+E007F, among others); red on 608dbf0605 under Python 3.14 specifically
    (misses U+13439-U+1343F, Cf under Unicode 16.0 but not yet part of the pre-widening literal).
    """
    missing = []
    extra = []
    for cp in range(sys.maxunicode + 1):
        ch = chr(cp)
        category = unicodedata.category(ch)
        should_match = category in _COVERED_CATEGORIES
        does_match = CONTROL_FORMAT_CHARS_RE.fullmatch(ch) is not None
        if should_match and not does_match:
            missing.append((hex(cp), category))
        elif does_match and not should_match and category != "Cn":
            extra.append((hex(cp), category))
    assert not missing, (
        f"{len(missing)} Cc/Cf/Zl/Zp code point(s) the class fails to match, "
        f"first 10: {missing[:10]}"
    )
    assert not extra, (
        f"{len(extra)} code point(s) matched that are neither Cc/Cf/Zl/Zp nor Cn (unassigned) "
        f"on this interpreter, first 10: {extra[:10]}"
    )


def test_narrow_no_break_space_is_not_in_the_shared_class():
    """U+202F (narrow no-break space) is category Zs, not one of the four covered categories, so
    it must stay out of the shared class: tools/path_security.py's path-refusal check uses this
    class unextended and must not trip on a legitimate macOS screenshot filename ("Screenshot
    2026-01-01 at 1.02.03\u202fPM.png"). agent/redact.py adds U+202F back explicitly for its own
    secret-split detector, which has the opposite requirement."""
    assert CONTROL_FORMAT_CHARS_RE.fullmatch("\u202f") is None
