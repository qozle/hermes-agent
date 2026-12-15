"""Cooperative pause for dispatcher-spawned kanban workers (LOCAL COMMIT, desktop).

The quota guard (``~/.hermes/scripts/quota_guard.py``) used to freeze a worker's cgroup and
SIGSTOP its agent loop at 95 % of the Anthropic usage window. The process woke at the window
reset to a dead model stream, an expired session turn lease and a liveness watchdog that had
seen no progress for the whole freeze: the turn died (exit 130), the board called it a crash
and the card restarted from whatever was on disk (the owner, 2026-11-16: "it should finish its
current turn and then just wait until the reset time").

Now the guard writes the ``WORKER_PAUSE`` sentinel next to the board (``kanban_home()``) and a
worker reads it before every model call (``begin_iteration``). While the sentinel holds the
worker stays awake and idle: it touches the activity clock so the liveness watchdog stays
quiet, its lease refresher keeps running on the usual timer, and it heartbeats the card with a
``paused:`` note that the guard reads as the acknowledgement. When the guard removes the
sentinel (or ``RESUME_GRACE_S`` after the recorded ``until``, should the guard be late or
dead) the same turn resumes with its context intact.

Any local process of the same user can create this file, so it is treated as untrusted input,
not just a guard signal: a sentinel naming no ``until`` (a bare touch, or JSON missing the
key) cannot hold a worker past ``MAX_PAUSE_S`` from when the wait started, and a sentinel this
worker cannot even read (permissions, I/O, or a non-regular file at the path — a FIFO, device
or directory) is dropped as absent after ``UNREADABLE_POLL_LIMIT`` polls rather than pausing on
it forever. The read itself is bounded too: ``read_pause`` opens the path non-blocking and
refuses anything but a regular file no larger than ``MAX_SENTINEL_BYTES``, so a FIFO planted at
the sentinel path cannot hang the read forever, and whatever ``reason`` comes out of any of its
branches (bare touch, plain text, or a JSON object) is capped at ``MAX_REASON_CHARS`` and
collapsed to one line before any caller sees it.

Only kanban workers pause (``HERMES_KANBAN_TASK`` set); the gateway's own chats never do.
"""
from __future__ import annotations

import errno
import json
import logging
import os
import stat
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

PAUSE_SENTINEL = "WORKER_PAUSE"
# A heartbeat note starting with this is the guard's acknowledgement match (quota_guard.acked_tasks).
NOTE_PREFIX = "paused:"
# Sentinel re-read + activity touch cadence; the liveness watchdog defaults to 600 s idle.
POLL_S = 20.0
# Noted board heartbeat cadence (the auto heartbeat from ``_touch_activity`` covers liveness).
NOTE_INTERVAL_S = 180.0
# Sentinel still present this long past its ``until``: the guard is late or dead, resume anyway.
RESUME_GRACE_S = 300.0
# Hard ceiling on total pause time from when the wait started, regardless of ``until`` — stops
# a sentinel with no parseable end time (a bare touch, or JSON missing ``until``) from holding
# a worker forever. About four hours.
MAX_PAUSE_S = 4.0 * 60.0 * 60.0
# Consecutive polls an unreadable sentinel (OSError on read) is tolerated before it is treated
# as absent — stops a file this worker lacks permission to read from pausing it forever.
UNREADABLE_POLL_LIMIT = 3

# Hard ceiling on bytes read from the sentinel in one shot. A sentinel bigger than this is
# treated the same as an unreadable one (``_unreadable: True``) rather than loaded into memory
# whole — bounds a multi-megabyte ``reason`` at the source, not just after parsing it.
MAX_SENTINEL_BYTES = 65536

# Cap on the ``reason`` every branch of read_pause returns, applied once after the branches
# converge (see _bound_reason) so no caller can receive a multi-line or unbounded reason.
MAX_REASON_CHARS = 120

# Line/paragraph breaks collapsed to a single space before the cap: LF, CR, CRLF, and the two
# Unicode separators (U+2028/U+2029) a JSON string can carry that plain newline-stripping misses.
_REASON_BREAKS = ("\r\n", "\n", "\r", "\u2028", "\u2029")


def pause_path() -> Path:
    from hermes_cli.kanban_db import kanban_home

    return kanban_home() / PAUSE_SENTINEL


def _read_sentinel_text(path: Any) -> str:
    """Open *path* non-blocking and refuse anything but a regular file, bounded by
    ``MAX_SENTINEL_BYTES``.

    Raises ``FileNotFoundError`` when absent — callers tell that apart from every other
    failure, which they treat as ``_unreadable``. Every other outcome (permissions, I/O, a
    FIFO/device/directory at the path, or a file over the size cap) raises plain ``OSError``.
    ``O_NONBLOCK`` is what stops a FIFO at this path from hanging the open forever: POSIX
    returns at once for a read-only non-blocking open regardless of whether a writer exists,
    instead of waiting for one that may never come — the platform may lack the flag (Windows),
    in which case a plain blocking open is the best available and FIFOs are not a concern there.
    """
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, "worker pause sentinel is not a regular file")
        if st.st_size > MAX_SENTINEL_BYTES:
            raise OSError(errno.EFBIG, "worker pause sentinel exceeds the read cap")
        chunks: list = []
        total = 0
        while True:
            chunk = os.read(fd, MAX_SENTINEL_BYTES - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_SENTINEL_BYTES:
                raise OSError(errno.EFBIG, "worker pause sentinel exceeds the read cap")
            chunks.append(chunk)
        return b"".join(chunks).decode("utf-8", errors="replace")
    finally:
        os.close(fd)


def _normalize_reason(raw: Any) -> str:
    """Collapse *raw* to one line, drop control characters, cap at ``MAX_REASON_CHARS``."""
    text = str(raw)
    for brk in _REASON_BREAKS:
        text = text.replace(brk, " ")
    # Drop any remaining control character (C0 minus the ones just turned into spaces, DEL,
    # C1); every other code point (including non-ASCII text) passes through untouched.
    text = "".join(
        ch for ch in text
        if ch == " " or ("\x20" <= ch and ch != "\x7f" and not ("\x80" <= ch <= "\x9f"))
    )
    return text.strip()[:MAX_REASON_CHARS] or "worker pause sentinel"


def _bound_reason(data: dict) -> dict:
    """Cap and neutralise ``data["reason"]`` once, after read_pause's branches converge — the
    same bound applies whether ``data`` came from a bare touch, plain text, or a JSON object, so
    no branch can hand a caller a multi-line or unbounded reason. Leaves a dict with no
    ``reason`` untouched; ``pause_note`` supplies its own default for that case."""
    reason = data.get("reason")
    if reason is None:
        return data
    return {**data, "reason": _normalize_reason(reason)}


def read_pause(path: Optional[Path] = None) -> Optional[dict]:
    """The sentinel's JSON (``reason``, ``until`` ISO-8601 or null); a reason-only dict when
    the file is not JSON (a bare touch holds too); a reason-only dict with ``_unreadable: True``
    when the file cannot be read at all (permissions, I/O, a non-regular file at the path, or a
    file over ``MAX_SENTINEL_BYTES``); None when absent. ``reason`` is always a single line of
    at most ``MAX_REASON_CHARS``, regardless of which branch produced it."""
    target = path or pause_path()
    try:
        raw = _read_sentinel_text(target)
    except FileNotFoundError:
        return None
    except OSError:
        return {"reason": "worker pause sentinel (unreadable)", "_unreadable": True}
    try:
        data = json.loads(raw)
    except ValueError:
        return _bound_reason({"reason": raw.strip() or "worker pause sentinel"})
    if not isinstance(data, dict):
        data = {"reason": str(data)}
    return _bound_reason(data)


def until_timestamp(info: dict) -> Optional[float]:
    raw = info.get("until")
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _local_clock(ts: float) -> str:
    local = datetime.fromtimestamp(ts).astimezone()
    return local.strftime("%I:%M %p %Z").lstrip("0")


def pause_note(info: dict) -> str:
    reason = str(info.get("reason") or "worker pause")
    until = until_timestamp(info)
    when = f"until {_local_clock(until)}" if until is not None else "until the guard releases it"
    return f"{NOTE_PREFIX} {reason} — waiting {when} between steps"


def _heartbeat_note(note: str) -> bool:
    """Board heartbeat carrying ``note`` for this worker's own run (the auto bridge in
    ``_touch_activity`` never carries one). Best-effort; never raises."""
    tid = os.environ.get("HERMES_KANBAN_TASK")
    if not tid:
        return False
    try:
        from hermes_cli import kanban_db_dispatch as kbd
        from tools.kanban_tools import _board, _worker_run_id

        with _board(None, quiet_close=True) as (kb, conn):
            kb.heartbeat_claim(conn, tid, claimer=os.environ.get("HERMES_KANBAN_CLAIM_LOCK"))
            return bool(kbd.heartbeat_worker(conn, tid, note=note, expected_run_id=_worker_run_id(tid)))
    except Exception:
        logger.debug("worker pause: noted heartbeat failed", exc_info=True)
        return False


def wait_out_worker_pause(
    agent: Any,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
    now_fn: Callable[[], float] = time.time,
    poll_s: float = POLL_S,
    heartbeat_fn: Callable[[str], bool] = _heartbeat_note,
) -> bool:
    """Block while the pause sentinel holds; True iff the turn was interrupted meanwhile.

    No-op (False) outside a dispatcher-spawned worker or when no sentinel is present, so the
    cost on every other model call is one ``stat``."""
    if not os.environ.get("HERMES_KANBAN_TASK"):
        return False
    info = read_pause()
    if info is None:
        return False
    started = now_fn()
    last_note: Optional[float] = None
    announced: Optional[str] = None
    unreadable_polls = 0
    while True:
        if getattr(agent, "_interrupt_requested", False):
            logger.info("worker pause: interrupted after %d s", now_fn() - started)
            return True
        info = read_pause()
        if info is None:
            break
        if info.get("_unreadable"):
            # Guard: stops a sentinel this worker cannot even read (permissions, I/O) from
            # pausing it forever — a few failed reads and it is treated the same as absent.
            unreadable_polls += 1
            if unreadable_polls >= UNREADABLE_POLL_LIMIT:
                logger.warning(
                    "worker pause: sentinel unreadable on %d consecutive polls; treating as absent",
                    unreadable_polls,
                )
                break
            sleep_fn(poll_s)
            continue
        unreadable_polls = 0
        now = now_fn()
        until = until_timestamp(info)
        if until is not None and now >= until + RESUME_GRACE_S:
            logger.warning(
                "worker pause: sentinel still present %d s past its until; resuming on the recorded time",
                now - until,
            )
            break
        # Guard: stops a sentinel with no parseable ``until`` (a bare touch, or one that never
        # resolves) from pausing a worker past this ceiling, measured from when the wait started.
        if now - started >= MAX_PAUSE_S:
            logger.warning(
                "worker pause: held the worker %d s, past the %d s maximum; resuming",
                now - started,
                MAX_PAUSE_S,
            )
            break
        note = pause_note(info)
        if note != announced:
            logger.info("worker pause: %s", note)
            announced = note
            last_note = None
        touch = getattr(agent, "_touch_activity", None)
        if callable(touch):
            touch(note)
        if last_note is None or now - last_note >= NOTE_INTERVAL_S:
            heartbeat_fn(note)
            last_note = now
        sleep_fn(poll_s)
    logger.info("worker pause: over after %d s; resuming the turn", now_fn() - started)
    return False
