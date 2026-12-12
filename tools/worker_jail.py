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


_HIDDEN_TMP_ROOTS = ("/tmp/", "/var/tmp/")


def _existing_dir_pair(path) -> Optional[tuple[str, Optional[str]]]:
    """(resolved_real_dir, literal_dir_if_it_differs) when *path* is a directory,
    else None. _base_args() replaces /tmp and /var/tmp with an empty, private
    tmpfs (the escape-vector fix — see there), which erases any symlink a
    caller's own literal path would otherwise hop through: this profile's own
    scratch dir and the fork's pytest temp roots are commonly parked as
    ``/var/tmp/hermes-pytest-<uid> -> /scratch/...``. A caller that already
    built a child's argv from the literal, un-resolved path before any of this
    ran (``tempfile.mkdtemp()`` under ``TMPDIR``, the execute_code kernel's own
    staging dir) must still find its files — so when the literal form differs
    from the resolved one AND traverses one of those now-hidden roots, the
    caller binds the real content at BOTH names (see build_jail_argv)."""
    if not path:
        return None
    try:
        p = Path(path).expanduser()
        if not p.is_dir():
            return None
        real = str(p.resolve())
    except (OSError, ValueError):
        return None
    literal = str(p) if p.is_absolute() else None
    if literal and literal != real and literal.startswith(_HIDDEN_TMP_ROOTS):
        return real, literal
    return real, None


def _worktree_common_gitdir(workspace: str) -> Optional[str]:
    """When *workspace* is itself a git worktree checkout (its ``.git`` is a FILE
    pointing elsewhere, the convention for a project-linked task's workspace —
    ``<repo>/.worktrees/<task-id>``), return the resolved common git dir (the
    main repo's real ``.git``), so a jailed ``git commit`` inside the worktree
    can write HEAD/index/logs (in the per-worktree admin dir nested under it)
    and refs/objects (in the common dir itself). Read from the worktree's own
    ``.git`` file and its ``commondir`` — never guessed, since repo layout
    varies per install. Returns None for a plain (non-worktree) checkout.
    """
    git_file = Path(workspace) / ".git"
    try:
        if not git_file.is_file():
            return None
        content = git_file.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    prefix = "gitdir: "
    if not content.startswith(prefix):
        return None
    gitdir = Path(content[len(prefix):].strip())
    if not gitdir.is_absolute():
        gitdir = Path(workspace) / gitdir
    try:
        gitdir = gitdir.resolve()
    except OSError:
        return None
    commondir_file = gitdir / "commondir"
    try:
        if commondir_file.is_file():
            common = (gitdir / commondir_file.read_text(encoding="utf-8").strip()).resolve()
        else:
            common = gitdir
    except OSError:
        return None
    return str(common) if common.is_dir() else None


def writable_allowlist(extra: list[str] | None = None) -> list[str]:
    """Directories a jailed command may write to, order-preserved and de-duped
    (just the resolved real paths — see ``writable_allowlist_pairs`` for the
    literal-path aliases ``build_jail_argv`` also binds).

    Built entirely from env the dispatcher already sets for this card (never a
    hardcoded repo/project path — those vary per install and come from the
    ``HERMES_KANBAN_SANDBOX_RW`` extension point below, the same convention the
    existing receipt-poller wrapper (``~/.hermes/scripts/kanban-worker-sandbox``)
    already uses for "extra writable paths a card genuinely needs" — e.g. a
    *-worker skill's persistent repo-copy `.git` dir that a `git worktree add`
    run against it will write into; the fork cannot know every installation's
    repo layout, so an operator/skill-named path is the extension point for
    that case, documented per-skill where it applies, not guessed here).

    ``/tmp`` and ``/var/tmp`` are deliberately NOT bound real-writable here any
    more (see ``_base_args``): both get a private per-invocation tmpfs instead,
    so a jailed command still finds a writable fallback temp dir there without
    being able to reach another process's socket file parked in the real host
    ``/tmp`` (a tmux server's, for one). Durable/cross-call temp state belongs
    under ``TMPDIR`` (below), which the dispatcher already points at a
    per-card directory and which stays a real bind.
    """
    return [real for real, _literal in writable_allowlist_pairs(extra)]


def writable_allowlist_pairs(extra: list[str] | None = None) -> list[tuple[str, Optional[str]]]:
    """Like ``writable_allowlist`` but keeps each entry's literal-path alias
    (see ``_existing_dir_pair``), de-duped by the resolved (real) path."""
    home = Path.home()
    out: list[tuple[str, Optional[str]]] = []
    # This card's own workspace (scratch / dir / worktree) — never the whole
    # workspaces root: a sibling card's workspace is not this command's to write.
    pair = _existing_dir_pair(os.environ.get("HERMES_KANBAN_WORKSPACE", ""))
    if pair:
        out.append(pair)
        common_git = _worktree_common_gitdir(pair[0])
        if common_git and common_git not in (p[0] for p in out):
            out.append((common_git, None))
    # Per-card temp dir (fork local commit "card_temp_env" points TMPDIR/TMP/TEMP
    # at a folder unique to this task before any of this process's commands run).
    for var in ("TMPDIR", "TMP", "TEMP"):
        pair = _existing_dir_pair(os.environ.get(var, ""))
        if pair:
            out.append(pair)
    # Worktrees under the home folder: ~/wt/<card> and ~/wt-<card> (the repo
    # worker skills' documented convention for where a card's own worktree lives).
    wt = home / "wt"
    pair = _existing_dir_pair(wt)
    if pair:
        out.append(pair)
    try:
        out.extend(pair for p in home.glob("wt-*") if (pair := _existing_dir_pair(p)))
    except OSError:
        pass
    # Package-manager caches a build/test genuinely needs (uv/pip/git under
    # ~/.cache, npm's default cache, bun's install cache).
    for rel in (".cache", ".npm", ".bun"):
        pair = _existing_dir_pair(home / rel)
        if pair:
            out.append(pair)
    # Operator/skill-named extra paths this card needs (e.g. a persistent dev-repo
    # clone's .git dir that a `git worktree add` run against it will write into —
    # the fork cannot know every installation's repo layout, so this is the escape
    # valve, not a guess). Colon-separated, same convention as the existing wrapper.
    for src in (extra or [], (os.environ.get("HERMES_KANBAN_SANDBOX_RW", "") or "").split(":")):
        for p in src:
            pair = _existing_dir_pair(p)
            if pair:
                out.append(pair)
    seen: set[str] = set()
    deduped: list[tuple[str, Optional[str]]] = []
    for real, literal in out:
        if real not in seen:
            seen.add(real)
            deduped.append((real, literal))
    return deduped


# --- jail construction ---

# Never add --die-with-parent: a dispatcher-owned worker must outlive a gateway
# cycle (the restart-safe systemd scope exists for exactly that); the receipt
# poller's own wrapper omits it for the identical reason (see kanban-worker-sandbox).
#
# A read-only bind of "/" does not stop a jailed command from CONNECTING to a
# socket FILE that lives under it — three unjailed servers are reachable that
# way: the user's systemd manager bus (`systemd-run --user` reaches it and
# writes outside the allow-list through it), any tmux server whose socket sits
# in the real /tmp (bound writable below the old way), and the docker socket
# (root, via the docker group). All three are hidden, never guessed per-host:
# a private tmpfs over /run/user/<uid> and over /tmp + /var/tmp replaces their
# contents with an empty, writable-but-private area (ssh-agent's socket, the
# one legitimate thing commonly parked under /run/user/<uid>, is bound back
# explicitly when SSH_AUTH_SOCK names one there), and the docker socket (by
# whichever host path it resolves to — /var/run is a symlink to /run on every
# systemd host, so both candidate paths are deduped to one real bind) is
# replaced with /dev/null: a jailed command can still open it, but connecting
# to /dev/null as a socket fails immediately instead of reaching the daemon.
def _tiocsti_hardened() -> bool:
    """True when the kernel already refuses the TIOCSTI ioctl outright
    (``dev.tty.legacy_tiocsti=0``) — the same protection ``--new-session``
    exists to provide by taking away the controlling terminal entirely.
    With the sysctl already 0, keeping --new-session only cost the PTY path
    its terminal for no added safety; without it (older kernel, or the
    sysctl missing), --new-session stays the real protection.
    """
    try:
        with open("/proc/sys/dev/tty/legacy_tiocsti", encoding="utf-8") as f:
            return f.read().strip() == "0"
    except OSError:
        return False  # unreadable/missing: fail toward keeping --new-session


def _docker_socket_binds() -> list[str]:
    """``--bind /dev/null <sock>`` args for each distinct real docker socket
    path found (``/var/run`` is conventionally a symlink to ``/run``, so the
    two candidates usually resolve to one real path — bind it once)."""
    seen: set[str] = set()
    args: list[str] = []
    for candidate in ("/run/docker.sock", "/var/run/docker.sock"):
        if not os.path.exists(candidate):
            continue
        try:
            real = os.path.realpath(candidate)
        except OSError:
            real = candidate
        if real in seen:
            continue
        seen.add(real)
        args += ["--bind", "/dev/null", real]
    return args


def _ssh_auth_sock_bind(uid: int) -> list[str]:
    """Bind SSH_AUTH_SOCK back in when it lives under the /run/user/<uid> tmpfs
    this jail just emptied — the one legitimate socket a jailed git/ssh command
    needs there. Never widens to the whole directory."""
    sock = os.environ.get("SSH_AUTH_SOCK", "")
    if sock and sock.startswith(f"/run/user/{uid}/") and os.path.exists(sock):
        return ["--bind", sock, sock]
    return []


def _base_args() -> list[str]:
    """Built fresh each call: cheap stat/env checks, and the PTY controlling-
    terminal decision depends on the live kernel sysctl, so this must not be a
    frozen module-level constant."""
    uid = os.getuid()
    args = [
        "--ro-bind", "/", "/",
        "--dev", "/dev",
        "--proc", "/proc",
        # A systemd-ssh-proxy drop-in under /etc/ssh/ssh_config.d is 0640 root and
        # unreadable to the jailed (unprivileged-mapped) user, which makes ssh refuse
        # to start at all. An empty tmpfs there is harmless: ssh has nothing else to
        # read from that directory by default.
        "--tmpfs", "/etc/ssh/ssh_config.d",
        # Hide the user's systemd bus socket (systemd-run --user) and anything else
        # parked under /run/user/<uid> (see module docstring above).
        "--tmpfs", f"/run/user/{uid}",
        # Private, empty, per-invocation /tmp and /var/tmp: still writable (tools
        # that ignore TMPDIR keep working) but no longer the HOST's real /tmp, so a
        # tmux server's socket (or anything else live there) is not reachable.
        "--tmpfs", "/tmp",
        "--tmpfs", "/var/tmp",
    ]
    args += _ssh_auth_sock_bind(uid)
    args += _docker_socket_binds()
    if not _tiocsti_hardened():
        args.append("--new-session")
    return args


def _probe_bwrap(bwrap: str) -> tuple[bool, str]:
    """Actually try to build a minimal jail. Availability alone (``--version``)
    does not prove unprivileged user namespaces work — a kernel sysctl can allow
    them while an LSM (AppArmor's ``unprivileged_userns_restriction`` on newer
    Ubuntu) still refuses an unconfined caller. Cached for the process lifetime."""
    try:
        proc = subprocess.run(
            [bwrap, *_base_args(), "--", "true"],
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


def _protect_git_hooks_argv(writable_dirs: list[str]) -> list[str]:
    """After every writable dir is bound, re-protect ``<dir>/hooks`` read-only
    on top for anything that looks like a git common dir (has both ``hooks``
    and ``objects`` siblings) — a writable ``hooks`` in a repo the coordinator
    (or another card) also runs git in is a way to run arbitrary code outside
    this jail the moment anyone there next commits/checks out."""
    args: list[str] = []
    for d in writable_dirs:
        hooks = Path(d, "hooks")
        if hooks.is_dir() and Path(d, "objects").is_dir():
            args += ["--ro-bind", str(hooks), str(hooks)]
    return args


def build_jail_argv(command: list[str], *, extra_writable: list[str] | None = None) -> list[str]:
    """The real bwrap invocation wrapping *command*.

    Raises :class:`WorkerJailUnavailable` when bwrap is missing or a minimal jail
    fails to build — the caller must refuse the command rather than run it bare.
    """
    usable, reason = _bwrap_usable()
    if not usable:
        raise WorkerJailUnavailable(reason)
    bwrap = shutil.which("bwrap")
    pairs = writable_allowlist_pairs(extra_writable)
    writable_dirs = [real for real, _literal in pairs]
    args = [bwrap, *_base_args()]
    for real, literal in pairs:
        args += ["--bind", real, real]
        if literal:
            # Same real content, bound again at the literal (symlink-preserving)
            # path a caller may have already built a child's argv from — see
            # _existing_dir_pair.
            args += ["--bind", real, literal]
    args += _protect_git_hooks_argv(writable_dirs)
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
