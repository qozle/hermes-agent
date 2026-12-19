"""Shared control/format character class for security-sensitive scrubbers.

Several independent detectors in this tree need the same yes/no answer — "is this code point a
control or invisible-formatting character that can split a token, corrupt a line-delimited
protocol, or reorder/hide what a human or a regex sees?" — and used to each hand-roll their own
character class, which drifted apart (one covered the C1 range, another didn't; one covered the
bidi isolates, another stopped at the older embedding/override block). Define the class once here
so a widening fix never has to be repeated per caller.

Covers:

* C0 controls (U+0000-U+001F) and DEL (U+007F)
* The full C1 range (U+0080-U+009F) — contiguous with DEL, so one range (``\\x7f-\\x9f``) covers
  both
* The zero-width/directional-mark format characters (U+200B-U+200F: ZWSP, ZWNJ, ZWJ, LRM, RLM)
* The line and paragraph separators (U+2028 LINE SEPARATOR, U+2029 PARAGRAPH SEPARATOR) together
  with the bidi embedding/override block that sits between them (U+202A-U+202E: LRE, RLE, PDF,
  LRO, RLO)
* The word joiner, invisible math operators and bidi isolates (U+2060-U+2069: word joiner;
  function application, invisible times, invisible separator, invisible plus; LRI, RLI, FSI, PDI)
* The byte-order mark / zero-width no-break space (U+FEFF)

Deliberately does NOT include ordinary category-Zs separators other than the ASCII space (NBSP
U+00A0, the CJK ideographic space U+3000, ...): those are legitimate whitespace a scrubber should
usually keep (see ``agent/sentinel_io.py``, ``agent/lsp/reporter.py``, ``agent/redact_display.py``
for callers that turn them into a plain space rather than treating them as hostile).
"""
import re

CONTROL_FORMAT_CHARS_RE = re.compile(
    r"[\x00-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2060-\u2069\ufeff]"
)
