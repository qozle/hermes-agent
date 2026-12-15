"""Scratch entries the prune cannot delete as this user: remembered once, skipped until fixed.

A container that ran as root and wrote into a bind mount under scratch (the Docker terminal
backend without ``docker_run_as_host_user``, a test or review lane's ``docker run -v``) leaves
files this user cannot unlink, or directories it cannot even read. ``rmtree(ignore_errors=True)``
removes what it can, the entry stays idle, and every hourly pass re-walked the whole subtree and
logged the same "could not fully remove" line again (218 times per entry on one host). Here such
an entry is recorded with the directories that refused access, the user gets ONE line naming the
command that clears it, and later passes skip it before walking it. A record is dropped (and
the entry judged normally again) when the entry is gone or its top directory changed, when
every recorded blocking directory is accessible now (``chown``/``chmod`` of a nested dir), when
it was made by another uid, or after :data:`RECHECK_AFTER_SECONDS` in any case. Nothing is
escalated or shelled out to: the hint is for the user to run.

POSIX only: without ``os.getuid`` (Windows) a PermissionError is usually a transient open
handle, so the prune keeps retrying there exactly as before.
"""
from __future__ import annotations

import contextlib
import errno
import json
import logging
import os
import shlex
import shutil
import sys
import tempfile
import time
from pathlib import Path

from agent.sentinel_io import read_bounded_regular_file

logger = logging.getLogger(__name__)

STUCK_STATE_NAME = ".prune_stuck.json"
STUCK_LOCK_NAME = STUCK_STATE_NAME + ".lock"
# Bounded retry: even a record whose blockers still look inaccessible is re-judged weekly, so a
# fix this module cannot see (ACLs, a sticky bit cleared, a changed group) is never skipped forever.
RECHECK_AFTER_SECONDS = 7 * 24 * 3600
# A record keeps this many blocking dirs; checking a subset can only re-judge early, never skip longer.
_MAX_BLOCKERS = 16
# One record per stuck entry -- a fingerprint, a timestamp, a uid, and up to _MAX_BLOCKERS short
# paths. The cap below holds any realistic count of stuck entries many times over, while still
# bounding the read to a fixed size: this file lives inside the very tree the prune is walking,
# so anything that can write an entry into that tree can plant an oversized or non-regular file
# at this name too.
_STUCK_STATE_MAX_BYTES = 512 * 1024
_PERMISSION_ERRNOS = frozenset({errno.EACCES, errno.EPERM})


def tracking_supported() -> bool:
    return os.name == "posix" and hasattr(os, "geteuid")


def is_permission_error(exc: BaseException) -> bool:
    return isinstance(exc, OSError) and exc.errno in _PERMISSION_ERRNOS


def _fingerprint(entry: Path) -> list[int] | None:
    try:
        st = os.lstat(entry)
    except OSError:
        return None
    # ctime too: ``sudo chown -R``/``chmod -R`` fixes the entry without touching its mtime.
    return [st.st_ino, st.st_mtime_ns, st.st_ctime_ns]


def _accessible(path: str) -> bool:
    """True when this user can now list and delete inside *path* (or it is gone)."""
    if not os.path.lexists(path):
        return True
    kw = {"effective_ids": True} if os.access in os.supports_effective_ids else {}
    return os.access(path, os.R_OK | os.W_OK | os.X_OK, **kw)


def _still_stuck(root: Path, name: str, rec: dict, now: float) -> bool:
    blockers = rec.get("blockers")
    return (
        rec.get("uid") == os.geteuid()  # windows-footgun: ok — only reached when tracking_supported()
        and now - float(rec.get("since") or 0) < RECHECK_AFTER_SECONDS
        and rec.get("fp") == _fingerprint(root / name)
        and isinstance(blockers, list) and bool(blockers)
        and not all(_accessible(b) for b in blockers if isinstance(b, str))
    )


def _read(root: Path) -> dict[str, dict]:
    """Read the stuck-entry state file as untrusted input: never blocks, never reads past the
    byte cap, and never raises out of a read, decode or parse failure (a torn write, a hand
    edit, a deliberately planted FIFO/oversized/deeply-nested file, or invalid UTF-8 bytes --
    ``UnicodeDecodeError`` is a ``ValueError``, not an ``OSError`` -- all take the same
    empty-result path; the worst case is one extra re-walk and one log line)."""
    path = root / STUCK_STATE_NAME
    try:
        raw_text = read_bounded_regular_file(path, max_bytes=_STUCK_STATE_MAX_BYTES, encoding="utf-8-sig")
    except FileNotFoundError:
        return {}
    except OSError as exc:
        if exc.errno == errno.EFBIG:
            logger.warning(
                "scratch prune: stuck-entry state in %s is over the %d-byte read cap; the "
                "file is treated as untrusted input and ignored for this pass",
                root, _STUCK_STATE_MAX_BYTES,
            )
        else:
            logger.debug("scratch prune: stuck-entry state in %s is unreadable: %s", root, exc)
        return {}
    except ValueError as exc:
        # A torn write that cuts a multi-byte UTF-8 character raises UnicodeDecodeError here --
        # no attacker needed. Same empty-result path as an unreadable or over-the-cap file.
        logger.debug("scratch prune: stuck-entry state in %s is not valid utf-8: %s", root, exc)
        return {}
    try:
        data = json.loads(raw_text)
    # health: allow BLE001 -- untrusted-input parse: json.loads can raise ValueError subclasses, RecursionError (deep nesting) or MemoryError, none an OSError/ValueError; any of them means a tampered/torn file, never a reason to crash the prune
    except Exception as exc:
        logger.warning(
            "scratch prune: stuck-entry state in %s could not be parsed (%s: %s); the file is "
            "treated as untrusted input and ignored for this pass",
            root, type(exc).__name__, exc,
        )
        return {}
    return {k: v for k, v in data.items() if isinstance(v, dict)} if isinstance(data, dict) else {}


def _write(root: Path, state: dict[str, dict]) -> None:
    """Publish *state* via a unique temp file + ``os.replace``: a reader sees old or new, never torn."""
    path = root / STUCK_STATE_NAME
    if not state:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)
        return
    try:
        fd, tmp = tempfile.mkstemp(dir=root, prefix=STUCK_STATE_NAME + ".", suffix=".tmp")
    except OSError:
        return
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1, sort_keys=True)
        os.replace(tmp, path)
    except OSError:
        with contextlib.suppress(OSError):
            os.unlink(tmp)


# Bounded retry for the lock below: a same-user process holding the flock (by accident or by
# planting the stuck-state file to provoke it) must never stall every future prune pass forever.
_LOCK_TIMEOUT_SECONDS = 2.0
_LOCK_POLL_SECONDS = 0.05


@contextlib.contextmanager
def _locked(root: Path):
    """Exclusive cross-process lock around a read-merge-write of the state file. Two pruners of
    one home (separate processes past the ``.last_prune`` throttle together) otherwise overwrite
    each other's records from stale snapshots. POSIX only, like the tracking itself.

    The lock file sits in the same untrusted scratch root the stuck-state file lives in (module
    doc), so it is taken non-blocking with a short bounded retry (``_LOCK_TIMEOUT_SECONDS``)
    instead of an unbounded ``LOCK_EX``: any same-user process that opens it and holds the flock
    must not be able to stall ``prune_idle_entries`` indefinitely, which is exactly what the old
    unbounded wait let it do. On timeout this raises ``BlockingIOError`` (an ``OSError``), which
    both callers already treat as "no skips this pass / skip the update"
    (``load_skips``'s ``except OSError``, ``record``'s ``contextlib.suppress(OSError)``).
    ``O_NOFOLLOW``: a dangling symlink planted at the lock name must not make ``O_CREAT`` create
    a file wherever the link points -- that failure is also an ``OSError``, handled the same way.
    """
    import fcntl

    fd = os.open(root / STUCK_LOCK_NAME, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        deadline = time.monotonic() + _LOCK_TIMEOUT_SECONDS
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(_LOCK_POLL_SECONDS)
        yield
    finally:
        os.close(fd)  # closing the descriptor releases the flock


def load_skips(root: Path, *, persist: bool = True) -> frozenset[str]:
    """Names to skip this pass. Records that no longer hold (see module doc) are dropped, so
    that entry is judged normally again."""
    if not tracking_supported() or not (root / STUCK_STATE_NAME).exists():
        return frozenset()
    now = time.time()
    if not persist:
        state = _read(root)
        return frozenset(n for n, rec in state.items() if _still_stuck(root, n, rec, now))
    try:
        with _locked(root):
            state = _read(root)
            live = {n: rec for n, rec in state.items() if _still_stuck(root, n, rec, now)}
            if live != state:
                _write(root, live)
    except OSError:
        return frozenset()
    return frozenset(live)


def rmtree_collecting_permission_errors(entry: Path) -> list[str]:
    """``rmtree`` that keeps going past errors (like ``ignore_errors=True``) and returns the
    directories that refused access with EACCES/EPERM (empty: nothing was denied)."""
    blockers: list[str] = []

    def _onexc(func, path, exc):
        if is_permission_error(exc):
            # scandir/open of a dir fails on the dir itself; unlink/rmdir on its parent's perms.
            blocker = path if func in (os.scandir, os.open, os.lstat) else os.path.dirname(path)
            if blocker not in blockers:
                blockers.append(blocker)

    if sys.version_info >= (3, 12):
        shutil.rmtree(entry, onexc=_onexc)
    else:  # pragma: no cover - 3.11
        shutil.rmtree(entry, onerror=lambda f, p, info: _onexc(f, p, info[1]))
    return blockers


def removal_hint(entry: Path) -> str:
    from hermes_platform.resolver import locate_command

    hint = f"sudo rm -rf {shlex.quote(os.fspath(entry))}"
    if locate_command("docker").command:
        hint += (
            f"  (or without sudo: docker run --rm -v {shlex.quote(os.fspath(entry.parent) + ':/s')}"
            f" alpine rm -rf {shlex.quote('/s/' + entry.name)})"
        )
    return hint


def record(root: Path, entry: Path, blockers: list[str], audit) -> None:
    """Remember *entry* as not removable by this user and log the one actionable line."""
    fp = _fingerprint(entry)
    if fp is None or not blockers:
        return
    rec = {"fp": fp, "since": time.time(), "uid": os.geteuid(), "blockers": blockers[:_MAX_BLOCKERS]}  # windows-footgun: ok — only reached when tracking_supported()
    with contextlib.suppress(OSError), _locked(root):
        state = _read(root)  # re-read under the lock: merge, never publish a stale snapshot
        state[entry.name] = rec
        _write(root, state)
    audit.info(
        "scratch prune: cannot remove %r: it holds files this user (uid %d) may not read or "
        "delete, usually root-owned output of a Docker container; skipping it until that is "
        "fixed (re-checked weekly). Remove it with: %s",
        os.fspath(entry), rec["uid"], removal_hint(entry),
    )


def stuck_entries(root: Path) -> list[Path]:
    """Entries the prune is currently skipping as not removable (for ``hermes doctor``)."""
    return [root / name for name in sorted(load_skips(root, persist=False))]
