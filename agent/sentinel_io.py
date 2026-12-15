"""Shared bounded, non-blocking read for small admin-writable sentinel/config files.

``agent/worker_pause.py`` (WORKER_PAUSE), ``agent/estop.py`` (ESTOP) and
``hermes_cli/kanban_db.py`` (the board's ``config.yaml``) all read a file at a well-known path
under ``$HERMES_HOME`` that any local process of the same user can create or replace. Each
reader therefore treats the path as untrusted input, not just a guard/admin signal, and all
three need the same two bounds:

1. The read must never block. A FIFO (or any process willing to keep a writer from ever
   showing up) planted at the path must not hang the caller forever, whether it was there
   before the check ran or swapped in during the gap between a separate existence/type check
   and the read (the TOCTOU shape: ``path.is_file()`` then a plain ``open()``). Folding the
   type check into the same non-blocking open (``O_NONBLOCK`` + ``os.fstat`` on the live
   descriptor) removes the gap rather than narrowing it.
2. The read must never load an unbounded file into memory just to find out it is too big.
   Bytes are counted as they come back from ``os.read`` and the read stops the moment the
   total exceeds the cap — a file that reports a small ``st_size`` but grows after the stat
   (or a caller passing a path that bypasses ``st_size``, e.g. a proc/special file) still
   cannot be read past ``max_bytes + 1``.

Any free-text field pulled out of one of these files (ESTOP/WORKER_PAUSE's ``reason``) rides
the same risk a third way: unbounded or multi-line text reaching a log line, a heartbeat
payload, or a paused-turn reply verbatim. ``normalize_reason_text`` is the one place that
collapses and caps such a field; every reader applies it once, after its own branches converge,
so no branch can hand a caller a multi-line or unbounded reason.
"""
from __future__ import annotations

import errno
import os
import stat
import unicodedata
from typing import Any

# Line/paragraph breaks collapsed to a single space before the cap: LF, CR, CRLF, and the two
# Unicode separators (U+2028/U+2029) a JSON string can carry that plain newline-stripping misses.
REASON_BREAKS = ("\r\n", "\n", "\r", "\u2028", "\u2029")

# Default cap for a free-text "reason" pulled out of a sentinel file. Readers that want a
# different cap pass their own ``max_chars``; this is the shared fallback.
DEFAULT_MAX_REASON_CHARS = 120


def read_bounded_regular_file(path: Any, *, max_bytes: int, encoding: str = "utf-8", errors: str = "strict") -> str:
    """Open *path* non-blocking and refuse anything but a regular file, reading at most
    ``max_bytes`` bytes — one byte over that and the read stops and raises, so a file bigger
    than the cap is never buffered whole just to measure it.

    Raises ``FileNotFoundError`` when absent — callers tell that apart from every other
    failure, which they should treat as "unreadable". Every other outcome (permissions, I/O, a
    FIFO/device/directory at the path, or a file over ``max_bytes``) raises plain ``OSError``.

    ``O_NONBLOCK`` is what stops a FIFO at this path from hanging the open forever: POSIX
    returns at once for a read-only non-blocking open regardless of whether a writer exists,
    instead of waiting for one that may never come. The type check runs on the live descriptor
    (``os.fstat`` after the open), not on a separate ``path.is_file()`` call beforehand — a
    check-then-open pair leaves a gap where the path can be swapped for a FIFO between the two,
    and the whole point of this helper is that there is no such gap. The platform may lack
    ``O_NONBLOCK`` (Windows), in which case a plain blocking open is the best available there
    and FIFOs are not a concern on that platform.
    """
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, "sentinel is not a regular file")
        if st.st_size > max_bytes:
            raise OSError(errno.EFBIG, "sentinel exceeds the read cap")
        chunks: list = []
        total = 0
        while True:
            chunk = os.read(fd, max_bytes - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise OSError(errno.EFBIG, "sentinel exceeds the read cap")
            chunks.append(chunk)
        return b"".join(chunks).decode(encoding, errors=errors)
    finally:
        os.close(fd)


def normalize_reason_text(raw: Any, *, max_chars: int = DEFAULT_MAX_REASON_CHARS) -> str:
    """Collapse *raw* to one line, drop control characters, cap at *max_chars*.

    Never raises and applies no fallback string itself — the default each caller wants for an
    empty/blank reason differs (``worker_pause.read_pause`` wants a fixed sentence,
    ``estop.get_state`` wants ``None``), so callers apply their own ``or <default>`` on the
    result.
    """
    text = str(raw)
    for brk in REASON_BREAKS:
        text = text.replace(brk, " ")
    # Drop every remaining non-printable code point: all of category C (control, format —
    # including a bidi override such as U+202E, an isolate such as U+2066-U+2069, and
    # ZWJ/ZWNJ, which would otherwise split an emoji sequence or change how a Persian word
    # is spelled — plus private-use, unassigned and surrogate code points), and the Zl/Zp
    # separators. ``str.isprintable()`` is this same test, except it also treats every
    # category-Zs separator other than the ASCII space (NBSP, the CJK ideographic space,
    # ...) as non-printable; dropping those outright would run the words either side
    # together, so they are turned into a plain space instead.
    text = "".join(
        " " if unicodedata.category(ch) == "Zs" else ch
        for ch in text
        if unicodedata.category(ch) == "Zs" or ch.isprintable()
    )
    return text.strip()[:max_chars]
