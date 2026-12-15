"""Global emergency stop (ESTOP) — a resumable pause for NEW work only.

``hermes pause`` writes a sentinel at ``$HERMES_HOME/ESTOP``; ``hermes resume``
removes it. While it exists the cron scheduler, kanban dispatcher and new gateway
turns skip work; in-flight work is never killed. The check is one or two uncached
``os.stat`` calls (process home + fleet root when they differ). The body is optional
JSON ``{"reason", "engaged_at"}``; a corrupt/empty file still counts as engaged
(fail safe, e.g. ``touch ~/.hermes/ESTOP``). Ported from gastownhall/gastown estop.go (MIT).
"""

from __future__ import annotations

import json
import logging
import threading
from contextlib import suppress
from datetime import datetime, timezone, UTC
from pathlib import Path
from typing import Optional

# Same profile-aware / fleet-root resolvers the file-safety guards use (fail-open to ~/.hermes).
from agent.file_safety import _hermes_home_path as _hermes_home, _hermes_root_path as _canonical_root
from agent.sentinel_io import normalize_reason_text, read_bounded_regular_file

SENTINEL_NAME = "ESTOP"

# Hard ceiling on bytes read from the sentinel in one shot. An ESTOP file bigger than this is
# treated the same as unreadable (fails safe: still engaged, both fields None) rather than
# loaded into memory whole — this sentinel is writable by any local process of the same user,
# same as WORKER_PAUSE (agent/worker_pause.py).
MAX_SENTINEL_BYTES = 65536

# Cap on the ``reason`` get_state() returns, applied once so paused_reply() and check_paused()
# can never surface a multi-line or unbounded reason (agent/sentinel_io.py).
MAX_REASON_CHARS = 120

# Per-component "logged already for this engagement" flags: log once per engagement, not per tick.
_log_lock = threading.Lock()
_logged_components: set[str] = set()


def sentinel_path() -> Path:
    """Path of the ESTOP sentinel this process would write on `hermes pause`."""
    return _hermes_home() / SENTINEL_NAME


def _candidate_sentinel_paths() -> list:
    """Profile home first, then the fleet root if it is a different directory: a profile
    gateway (HERMES_HOME=~/.hermes/profiles/<n>) must still honor an operator's ~/.hermes/ESTOP."""
    primary = sentinel_path()
    try:
        root = _canonical_root() / SENTINEL_NAME
    except Exception:
        return [primary]
    try:
        distinct = root.resolve() != primary.resolve()
    except Exception:
        # Non-Path test doubles fail .resolve(); plain equality still dedupes.
        distinct = root != primary
    return [primary, root] if distinct else [primary]


def is_engaged() -> bool:
    """True if ANY candidate sentinel exists; fail SAFE (True) on stat errors."""
    saw_stat_error = False
    for path in _candidate_sentinel_paths():
        try:
            if path.exists():
                return True
        except OSError:
            saw_stat_error = True
    return saw_stat_error


def engage(reason: Optional[str] = None) -> Path:
    """Create the ESTOP sentinel. Idempotent; re-engaging updates the file."""
    path = sentinel_path()
    payload = {"engaged_at": datetime.now(UTC).isoformat(), "reason": reason or None}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    except OSError:
        with suppress(OSError):  # Best effort: an empty/partial sentinel still pauses (fail safe).
            path.touch(exist_ok=True)
    return path


def disengage() -> bool:
    """Remove every visible sentinel (process-local and fleet-root)."""
    lifted = False
    for path in _candidate_sentinel_paths():
        try:
            path.unlink()
            lifted = True
        except (OSError, AttributeError):
            continue
    return lifted


def get_state() -> Optional[dict]:
    """Return ``{"reason", "engaged_at"}`` or None when not engaged; an unreadable/corrupt
    body still reports engaged with both fields None.

    The read is bounded and non-blocking (``agent/sentinel_io.py``, capped at
    ``MAX_SENTINEL_BYTES``) — the sentinel is writable by any local process of the same user,
    so a FIFO or an oversized file planted at the path must not hang or balloon this call the
    way a plain ``read_text()`` would. ``reason`` is always a single line of at most
    ``MAX_REASON_CHARS`` (never the raw, possibly multi-line or multi-megabyte, file content),
    since it is interpolated straight into ``paused_reply()``'s user-facing notice.
    """
    if not is_engaged():
        return None
    state = {"reason": None, "engaged_at": None}
    found = False
    for path in _candidate_sentinel_paths():
        try:
            raw_text = read_bounded_regular_file(path, max_bytes=MAX_SENTINEL_BYTES, encoding="utf-8-sig")
        except FileNotFoundError:
            continue
        except (OSError, TypeError, AttributeError, ValueError):
            # Exists (is_engaged() already confirmed some candidate does) but cannot be read
            # cleanly: permissions, I/O, a non-regular file at the path, one over the size cap,
            # invalid-UTF-8 content (UnicodeDecodeError, a ValueError subclass), or (in tests) a
            # non-Path double. Fails safe — still engaged, try the next candidate, default
            # fields if none pans out.
            found = True
            continue
        found = True
        with suppress(ValueError, AttributeError):
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict):
                reason = parsed.get("reason")
                normalized = normalize_reason_text(reason, max_chars=MAX_REASON_CHARS) if reason else None
                state = {"reason": normalized or None, "engaged_at": parsed.get("engaged_at") or None}
                break
    return state if found else None


def paused_reply() -> Optional[str]:
    """Short user-facing notice for new gateway turns, or None if not paused."""
    state = get_state()
    if state is None:
        return None
    tag = f" ({state['reason']})" if state.get("reason") else ""
    return f"⏸️ Hermes is paused{tag}. New work is on hold; run `hermes resume` to pick things back up."


def check_paused(component: str, logger: logging.Logger) -> bool:
    """Return True when engaged, logging once per engagement per component (re-armed after a resume)."""
    if not is_engaged():
        with _log_lock:
            _logged_components.discard(component)
        return False
    with _log_lock:
        first = component not in _logged_components
        _logged_components.add(component)
    if first:
        reason = (get_state() or {}).get("reason")
        suffix = f" (reason: {reason})" if reason else ""
        logger.info(
            "%s dispatch paused by global emergency stop%s — remove with `hermes resume` (%s)",
            component, suffix, sentinel_path(),
        )
    return True
