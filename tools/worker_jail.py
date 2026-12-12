"""Bubblewrap jail for a dispatcher-owned kanban worker's subprocess spawns.

The board (``~/.hermes/kanban.db`` and its own kanban_* tools) is written by the
AGENT's own process in-process (see ``tools/kanban_tools.py``) — never through a
subprocess. So jailing the whole ``agent.managed_worker`` process cannot make the
board read-only without breaking ``kanban_complete``/``kanban_heartbeat``/etc; the
jail instead wraps every COMMAND a dispatcher-owned worker's terminal tool,
background-process spawn and ``execute_code`` kernel run: the filesystem is
read-only by default (board included, with no special-casing needed — it is just
another file under the read-only root) except an explicit writable allow-list the
command legitimately needs (its own workspace, temp dirs, worktrees under the home
folder, package-manager caches, and an operator-named extra list).

Gated by ``kanban.sandbox_workers`` (default True) and the ``HERMES_KANBAN_NO_SANDBOX=1``
escape hatch — the same names ``hermes_cli.kanban_db_dispatch._sandbox_worker_argv``
already uses for the receipt-poller wrapper, so one switch covers both jails.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Optional

_IS_LINUX = sys.platform.startswith("linux")

logger = logging.getLogger(__name__)


class WorkerJailUnavailable(RuntimeError):
    """The sandbox switch is on (and not escaped) but no working jail could be
    built (bwrap missing, or unprivileged user namespaces refused). The caller
    must refuse the command — never run it bare."""


_disabled_logged = False
_probe_lock = threading.Lock()
_probe_result: Optional[tuple[bool, str]] = None  # (usable, reason) — cached once per process


def is_dispatcher_owned_worker_process() -> bool:
    """True in a process the dispatcher spawned for a kanban card.

    This asks a different question than
    ``agent.delegation_context.is_dispatcher_owned_worker_context()``: that
    predicate answers "may this call mutate THIS board task" (False inside an
    in-process delegate_task child or a cron tick fired inside a worker) — a
    ContextVar question about board ownership. Jailing is about the PHYSICAL
    OS process: a delegate_task child shares the same process and the same
    filesystem access as the worker that spawned it, so its terminal/script
    commands must be jailed exactly like the worker's own. ``HERMES_KANBAN_TASK``
    is a real env var set once at process spawn (``gateway/session_managed_worker.py``),
    so a plain presence check is the correct, simple gate here.
    """
    return bool(os.environ.get("HERMES_KANBAN_TASK"))


def _sandbox_switch_enabled() -> bool:
    try:
        from hermes_cli.config_effective import load_user_config_effective
        cfg = load_user_config_effective() or {}
        return bool((cfg.get("kanban") or {}).get("sandbox_workers", True))
    except Exception:
        return True  # unreadable config: fail toward jailing, not away from it


def _escape_hatch_set() -> bool:
    return os.environ.get("HERMES_KANBAN_NO_SANDBOX") == "1"


def _log_bare_once(reason: str) -> None:
    global _disabled_logged
    if not _disabled_logged:
        _disabled_logged = True
        logger.info(
            "kanban worker subprocess sandbox disabled (%s); this worker's commands "
            "run unjailed", reason)


def jail_required() -> bool:
    """Whether subprocess spawns from THIS process must be jailed right now."""
    if not is_dispatcher_owned_worker_process():
        return False
    if not _IS_LINUX:
        # bwrap is a Linux-namespaces tool; this mirrors the existing receipt-poller
        # wrapper (bash + bwrap, already Linux-only) rather than refusing every
        # kanban worker command outright on a platform the jail cannot exist on.
        _log_bare_once(f"unsupported platform {sys.platform!r} (bwrap is Linux-only)")
        return False
    if _escape_hatch_set():
        _log_bare_once("HERMES_KANBAN_NO_SANDBOX=1 is set")
        return False
    if not _sandbox_switch_enabled():
        _log_bare_once("kanban.sandbox_workers is false")
        return False
    return True


# --- writable allow-list ---

def _existing_dir(path) -> Optional[str]:
    """The REAL (symlink-resolved) absolute path when *path* is a directory, else
    None. Resolving matters: a profile's scratch dir and the fork's own pytest temp
    roots are commonly symlinks onto a separately-mounted area (``/scratch``), and
    binding the symlink's own name is not enough — bwrap cannot create a mountpoint
    through a read-only symlink, and a write through it is, at the kernel level, a
    write to the TARGET, which must itself be the writable bind."""
    if not path:
        return None
    try:
        p = Path(path).expanduser()
        return str(p.resolve()) if p.is_dir() else None
    except (OSError, ValueError):
        return None


def writable_allowlist(extra: list[str] | None = None) -> list[str]:
    """Directories a jailed command may write to, order-preserved and de-duped.

    Built entirely from env the dispatcher already sets for this card (never a
    hardcoded repo/project path — those vary per install and come from the
    ``HERMES_KANBAN_SANDBOX_RW`` extension point below, the same convention the
    existing receipt-poller wrapper (``~/.hermes/scripts/kanban-worker-sandbox``)
    already uses for "extra writable paths a card genuinely needs").
    """
    home = Path.home()
    out: list[str] = []
    # System temp dirs real tools fall back to when they ignore TMPDIR.
    for d in ("/tmp", "/var/tmp"):
        found = _existing_dir(d)
        if found:
            out.append(found)
    # This card's own workspace (scratch / dir / worktree) — never the whole
    # workspaces root: a sibling card's workspace is not this command's to write.
    found = _existing_dir(os.environ.get("HERMES_KANBAN_WORKSPACE", ""))
    if found:
        out.append(found)
    # Per-card temp dir (fork local commit "card_temp_env" points TMPDIR/TMP/TEMP
    # at a folder unique to this task before any of this process's commands run).
    for var in ("TMPDIR", "TMP", "TEMP"):
        found = _existing_dir(os.environ.get(var, ""))
        if found:
            out.append(found)
    # Worktrees under the home folder: ~/wt/<card> and ~/wt-<card> (the repo
    # worker skills' documented convention for where a card's own worktree lives).
    wt = home / "wt"
    found = _existing_dir(wt)
    if found:
        out.append(found)
    try:
        out.extend(d for p in home.glob("wt-*") if (d := _existing_dir(p)))
    except OSError:
        pass
    # Package-manager caches a build/test genuinely needs (uv/pip/git under
    # ~/.cache, npm's default cache, bun's install cache).
    for rel in (".cache", ".npm", ".bun"):
        found = _existing_dir(home / rel)
        if found:
            out.append(found)
    # Operator/skill-named extra paths this card needs (e.g. a persistent dev-repo
    # clone's .git dir that a `git worktree add` run against it will write into —
    # the fork cannot know every installation's repo layout, so this is the escape
    # valve, not a guess). Colon-separated, same convention as the existing wrapper.
    for src in (extra or [], (os.environ.get("HERMES_KANBAN_SANDBOX_RW", "") or "").split(":")):
        for p in src:
            found = _existing_dir(p)
            if found:
                out.append(found)
    seen: set[str] = set()
    deduped = []
    for d in out:
        if d not in seen:
            seen.add(d)
            deduped.append(d)
    return deduped


# --- jail construction ---

# Never add --die-with-parent: a dispatcher-owned worker must outlive a gateway
# cycle (the restart-safe systemd scope exists for exactly that); the receipt
# poller's own wrapper omits it for the identical reason (see kanban-worker-sandbox).
_BASE_ARGS = [
    "--ro-bind", "/", "/",
    "--dev", "/dev",
    "--proc", "/proc",
    # A systemd-ssh-proxy drop-in under /etc/ssh/ssh_config.d is 0640 root and
    # unreadable to the jailed (unprivileged-mapped) user, which makes ssh refuse
    # to start at all. An empty tmpfs there is harmless: ssh has nothing else to
    # read from that directory by default.
    "--tmpfs", "/etc/ssh/ssh_config.d",
    "--new-session",
]


def _probe_bwrap(bwrap: str) -> tuple[bool, str]:
    """Actually try to build a minimal jail. Availability alone (``--version``)
    does not prove unprivileged user namespaces work — a kernel sysctl can allow
    them while an LSM (AppArmor's ``unprivileged_userns_restriction`` on newer
    Ubuntu) still refuses an unconfined caller. Cached for the process lifetime."""
    try:
        proc = subprocess.run(
            [bwrap, *_BASE_ARGS, "--", "true"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=10, text=True)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"bwrap probe failed to run: {exc}"
    if proc.returncode != 0:
        return False, f"bwrap probe exited {proc.returncode}: {(proc.stderr or '').strip()[:300]}"
    return True, ""


def _bwrap_usable() -> tuple[bool, str]:
    global _probe_result
    with _probe_lock:
        if _probe_result is not None:
            return _probe_result
        bwrap = shutil.which("bwrap")
        _probe_result = (False, "bwrap is not installed") if not bwrap else _probe_bwrap(bwrap)
        return _probe_result


def reset_probe_cache() -> None:
    """Test hook: force the next call to re-probe bwrap."""
    global _probe_result
    with _probe_lock:
        _probe_result = None


def build_jail_argv(command: list[str], *, extra_writable: list[str] | None = None) -> list[str]:
    """The real bwrap invocation wrapping *command*.

    Raises :class:`WorkerJailUnavailable` when bwrap is missing or a minimal jail
    fails to build — the caller must refuse the command rather than run it bare.
    """
    usable, reason = _bwrap_usable()
    if not usable:
        raise WorkerJailUnavailable(reason)
    bwrap = shutil.which("bwrap")
    args = [bwrap, *_BASE_ARGS]
    for d in writable_allowlist(extra_writable):
        args += ["--bind", d, d]
    args += ["--", *command]
    return args


def wrap_worker_subprocess_argv(command: list[str], *, extra_writable: list[str] | None = None) -> list[str]:
    """Entry point for every local-backend subprocess spawn (the terminal tool's
    foreground and background commands, the execute_code kernel): *command*
    unchanged outside a dispatcher-owned worker process or when the sandbox is
    switched off/escaped; otherwise the real bwrap wrapper — or a refusal
    (:class:`WorkerJailUnavailable`) when the switch is on but no working jail
    can be built. Never a silent bare run when jailing is required.
    """
    if not jail_required():
        return command
    return build_jail_argv(command, extra_writable=extra_writable)
