"""Bubblewrap jail for a dispatcher-owned kanban worker's subprocess spawns.

The board (``~/.hermes/kanban.db`` and its own kanban_* tools) is written by the
AGENT's own process in-process (see ``tools/kanban_tools.py``) — never through a
subprocess. So jailing the whole ``agent.managed_worker`` process cannot make the
board read-only without breaking ``kanban_complete``/``kanban_heartbeat``/etc; the
jail instead wraps every COMMAND a dispatcher-owned worker's terminal tool,
background-process spawn, ``execute_code`` kernel run and ``browser_exec`` CLI
process (the harness subprocess that actually evaluates the model's own `code`
argument) run: the filesystem is read-only by default (board included, with no
special-casing needed — it is just another file under the read-only root) except
an explicit writable allow-list the command legitimately needs (its own workspace,
temp dirs, worktrees under one configured/home-folder root, a git repo's own
objects/refs/logs/worktrees (never its config/hooks — see
``_git_dir_writable_binds``), package-manager caches, and an operator/config-named
extra list).

Gated by ``kanban.sandbox_workers`` (default True) and the ``HERMES_KANBAN_NO_SANDBOX=1``
escape hatch — the same names ``hermes_cli.kanban_worker_sandbox_argv._sandbox_worker_argv``
already uses for the receipt-poller wrapper, so one switch covers both jails.

A read-only root bind does not stop a jailed command from CONNECTING to a socket
FILE under it (the user's systemd bus, a tmux server's socket, the docker socket,
the live gateway's control socket, ...): see ``_hidden_unix_socket_binds`` for the
generic fix (every currently-open AF_UNIX PATH socket outside the writable binds
is replaced with ``/dev/null``), on top of the explicit ``/tmp``+``/var/tmp``+
``/run/user/<uid>`` private tmpfs and the docker-socket-specific bind kept as a
belt-and-braces check. That fix covers PATH-bound sockets only. An
ABSTRACT-namespace AF_UNIX socket (its name starts with a NUL byte instead of
naming a filesystem path) lives in the kernel's NETWORK namespace, not the
filesystem a read-only root bind controls, and this jail never passes
``--unshare-net`` (card work needs the network) — so an abstract socket stays
reachable from inside the jail exactly as if there were no jail at all. A
local X11 display is the concrete case: it listens on both a path socket under
``/tmp/.X11-unix/`` (hidden by the private ``/tmp`` tmpfs above) AND an
abstract socket of the same name (not hidden by anything here). The two things
this filesystem-only jail CAN still do about that: unset the jailed command's
own DISPLAY/XAUTHORITY/WAYLAND_DISPLAY/DBUS_SESSION_BUS_ADDRESS (the HANDLE a
program reads to find the display and its cookie — see ``_base_args``), and
replace the X-authority cookie FILE itself with ``/dev/null`` wherever one of
THREE sources names it: XAUTHORITY or ``~/.Xauthority`` in the PARENT
(unjailed) process's own environment; a running Bot Desktop's own cookie —
``tools.bot_desktop.runtime.published_env()``'s XAUTHORITY and
``tools.bot_desktop.runtime.state_dir() / "Xauthority"`` directly, because
that cookie reaches a terminal-tool command's run_env (``tools/environments/
local.py``'s ``_make_run_env``) without ever touching this (or any) process's
own ``os.environ``; and the file named after ``-auth`` in the argv of any
running X server (``Xvfb``/``Xorg``/``Xvnc``/``Xtigervnc``/``Xwayland``, read
from ``/proc/<pid>/cmdline`` — the jail always gives the command its own PID
namespace (``_base_args``'s unconditional ``--unshare-pid``): a jailed
``ps``/``kill`` reaches only its own command's descendants, the
browser-harness daemon-ensure half-step included — see
``tools/browser_use_cli.py``'s ``_browser_exec_argvs``)
— the case the other two sources both miss: a display started with an
explicit, non-default ``-auth <file>`` whose cookie sits at neither the
env-named path nor any Bot Desktop location (see ``_x11_authority_binds`` and
``_x11_server_auth_files``). What still stays open even with all three
covered: a cookie COPY at a path none of the three sources names; a cookie
that happens to sit inside this invocation's own writable allow-list (left
alone on purpose — not this function's business); the X server's argv itself,
still visible to a jailed ``ps`` sharing the host PID namespace (today, only
the browser-harness wrap — see above); and
the abstract socket itself for a display with no authentication at all, or
one whose number a jailed command guesses (X11 access control is opt-in per
display) — a host configuration question (turn on real authentication for
that display, or stop leaving cookies where a command can still find them),
not something this filesystem-only jail can fix.

Finding F1506: a read-only root bind is a WRITE boundary, not a confinement
one — "read-only" still means every file under "/" is fully READABLE from
inside the jail, the account's own ssh private key material included, and
this jail shares the host's NETWORK namespace (the same ``--unshare-net``
gap the X11 paragraph above names). A jailed command that opens an ssh
session back to THIS SAME HOST is not asking this jail for anything: sshd
authenticates it and forks a brand-new process tree that starts completely
outside bwrap's mount namespace, with full read-write access to the real
filesystem — the confinement this file builds never applies to that second
process at all, because nothing here ever runs it inside the jail. Two
things make that specific route available today, neither a bug in the other
gap-closing code above: the readable root bind leaves every key under
``~/.ssh`` (or wherever the account's client config points) sitting in
plain reach of a ``cat``, and ``_ssh_auth_sock_bind`` deliberately binds
``SSH_AUTH_SOCK`` back in (the one legitimate socket a jailed git/ssh
command needs). Whether a dispatcher-owned worker may reach this host over
ssh at all is a separate POLICY question this file does not try to settle —
operators run card commands on this same host over ssh, so refusing the
local host would break a sanctioned path, not just an attack one. What this
paragraph promises instead: it bounds the FILESYSTEM WRITES of the wrapped
command and every process it forks locally; it hides only the listed paths
(the private ``/tmp``/``/var/tmp``/``/run/user/<uid>`` tmpfs, hidden path
sockets, replaced X cookies) from READS, and everything else under "/"
stays readable; and it does not bound a process started through a LOGIN —
on this host or any other — because that process starts completely outside
bwrap's mount namespace, exactly as the ssh paragraph above describes.
"""
from __future__ import annotations

import atexit
import hashlib
import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
import uuid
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
    """``kanban.sandbox_workers`` from the BOARD OWNER's config (round 3 item 1):
    a dispatched worker runs with HERMES_HOME rewritten to its tier profile
    (gateway/session_managed_worker.py), so ``load_user_config_effective()`` —
    which resolves from HERMES_HOME — reads the tier's own config.yaml, a file
    that carries no board policy; turning the switch off in the board config
    never reached this reader. ``board_kanban_config()`` is the same board-policy
    read every other kanban-policy key in this file already goes through
    (``_sandbox_worktree_root_candidate``, ``_configured_repo_copy_git_dirs``)."""
    try:
        from hermes_cli.kanban_db import board_kanban_config
        cfg = board_kanban_config() or {}
        return bool(cfg.get("sandbox_workers", True))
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
    and refs/objects (in the common dir itself). The admin dir is read from the
    worktree's own ``.git`` file, but the common dir itself is derived
    STRUCTURALLY (``<common>/worktrees/<name>`` is the one shape a real
    ``git worktree add`` ever creates) — never trusted from file CONTENT a
    jailed command could have planted. Returns None for a plain (non-worktree)
    checkout.

    Round 4 security finding 1: the FORWARD link alone (what this function used
    to trust) is exactly what a jailed command controls — ``workspace/.git`` is
    the one file every jailed command may overwrite, so a planted ``gitdir:
    <any existing directory>`` used to come straight back out as "the common
    git dir" and get bound writable (or, worse, fully read-write — see
    ``writable_allowlist_pairs``/``build_jail_argv``). This now verifies the
    real git-worktree protocol BOTH ways before trusting it: the named admin
    dir must be nested as ``<common>/worktrees/<name>`` (never an arbitrary
    directory), that admin dir's OWN ``gitdir`` file — written by the real
    ``git worktree add`` inside the directory being pointed to, not by anything
    under *workspace* — must resolve back to *this* workspace's ``.git`` file,
    and the resolved common dir must itself look like a real git dir
    (``_looks_like_git_dir``, i.e. have ``objects/``). A jailed command cannot
    forge any of that for a directory it does not already legitimately own: it
    cannot write the admin dir's back-link (that file lives inside the target
    directory, not in *workspace*), so even an existing OTHER git repo on the
    box (which does have ``objects/``, passing a bare ``_looks_like_git_dir``
    check) is refused unless its own worktree admin dir genuinely links back to
    this workspace.

    Round 5 security finding: the round-4 fix still read the common dir out of
    the admin dir's OWN ``commondir`` FILE — content a jailed command controls
    either way: a scratch-kind card can forge the whole admin-dir/back-link/
    commondir shape inside its own writable workspace in one command, and a
    worktree-kind card can rewrite its OWN admin dir's ``commondir`` in place
    (``<common>/worktrees`` as a whole is bound writable for the real `git
    worktree add` case). Either forgery redirected the writable
    objects/refs/logs/worktrees binds onto an arbitrary existing git repo on
    the box. The common dir is now taken from the *validated* worktree shape
    itself (``gitdir.parent.parent`` — the admin dir is already proven above to
    be ``<common>/worktrees/<name>``) and ``commondir`` is read back only as a
    CROSS-CHECK that can REFUSE (missing, unreadable, or naming anything else)
    — never one that can pick the directory.
    """
    git_file = Path(workspace) / ".git"
    try:
        if not git_file.is_file():
            return None
        content = git_file.read_text(encoding="utf-8").strip()
        workspace_git_file = git_file.resolve()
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
    if not gitdir.is_dir():
        return None
    # Must be a PER-WORKTREE admin dir (`<common>/worktrees/<name>`), the
    # shape `git worktree add` actually creates — never an arbitrary directory
    # a planted `.git` file could name.
    if gitdir.parent.name != "worktrees":
        return None
    back_link_file = gitdir / "gitdir"
    try:
        if not back_link_file.is_file():
            return None
        back_link = back_link_file.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    back_path = Path(back_link)
    if not back_path.is_absolute():
        back_path = gitdir / back_path
    try:
        back_path = back_path.resolve()
    except OSError:
        return None
    if back_path != workspace_git_file:
        return None
    # The common dir is derived STRUCTURALLY from the already-validated
    # worktree shape (`gitdir` is proven above to be `<common>/worktrees/
    # <name>`, so its grandparent IS the common dir) — never read out of the
    # admin dir's `commondir` FILE, which a jailed command controls either
    # way (round 5 security finding: forged whole inside its own workspace,
    # or rewritten in place for a real worktree whose `<common>/worktrees` is
    # bound writable). `commondir` is read back only as a CROSS-CHECK that
    # can REFUSE — missing, unreadable, or naming anything else — never one
    # that can pick the directory.
    common = gitdir.parent.parent
    try:
        common = common.resolve()
    except OSError:
        return None
    if not common.is_dir() or not _looks_like_git_dir(common):
        return None
    commondir_file = gitdir / "commondir"
    try:
        if not commondir_file.is_file():
            return None
        declared_common = (gitdir / commondir_file.read_text(encoding="utf-8").strip()).resolve()
    except OSError:
        return None
    if declared_common != common:
        return None
    return str(common)


def _sandbox_worktree_root_candidate() -> str:
    """The ONE directory a jailed ``git worktree add`` may create a NEW worktree
    under (round 2 item 3): the old allow-list only matched an ALREADY-EXISTING
    ``~/wt-<name>`` sibling directory (a glob can't match a name that doesn't
    exist yet), so a card's very FIRST ``git worktree add ~/wt-<name>`` always
    failed ("could not create leading directories ... Read-only file system") —
    the jail had nothing writable to create it under. A single reused root
    fixes that: once the root ITSELF is bound writable, any new
    ``<root>/<name>`` subdirectory can be created inside it.

    ``kanban.sandbox_worktree_root`` in the board owner's config.yaml (read
    through ``board_kanban_config()`` — a worker on a tier profile's own
    ``config.yaml`` carries no board policy, same reasoning as every other
    board-policy read in this codebase), else ``~/wt``. Returns the candidate
    path unconditionally (not guaranteed to exist) — only an EXISTING
    directory here is ever bound writable (``writable_allowlist_pairs`` calls
    ``_existing_dir_pair`` on it, same as every other allow-list entry):
    creating it is a one-time install step, never a side effect of evaluating
    the allow-list (which must stay side-effect-free — it runs on every
    jailed spawn, including from test processes that must not touch a real
    host's actual home directory).
    """
    configured = None
    try:
        from hermes_cli.kanban_db import board_kanban_config
        configured = (board_kanban_config() or {}).get("sandbox_worktree_root")
    except Exception:
        configured = None
    return str(Path(configured).expanduser()) if configured else str(Path.home() / "wt")


def _configured_repo_copy_git_dirs() -> list[str]:
    """Each persistent repo-copy's git dir named in ``kanban.sandbox_repo_copies``
    (the board owner's config.yaml, read the same way as
    ``_sandbox_worktree_root_candidate``) — the config-driven replacement for guessing an
    installation's repo layout: a *-worker skill's own persistent clone, one
    entry per repo, no repo/skill name baked into the fork. Each entry may name
    either the repo's ``.git`` dir directly or the repo root (its ``.git``
    subdirectory is used). This is additional to, never a replacement for, the
    existing ``HERMES_KANBAN_SANDBOX_RW`` extension point below.
    """
    try:
        from hermes_cli.kanban_db import board_kanban_config
        configured = (board_kanban_config() or {}).get("sandbox_repo_copies") or []
    except Exception:
        configured = []
    if isinstance(configured, str):
        configured = [configured]
    out: list[str] = []
    for raw in configured:
        try:
            p = Path(str(raw)).expanduser()
        except (TypeError, ValueError):
            continue
        git_dir = p / ".git" if (p / ".git").is_dir() else p
        try:
            if git_dir.is_dir():
                out.append(str(git_dir.resolve()))
        except OSError:
            continue
    return out


def writable_allowlist(extra: list[str] | None = None) -> list[str]:
    """Directories a jailed command may write to, order-preserved and de-duped
    (just the resolved real paths — see ``writable_allowlist_pairs`` for the
    literal-path aliases ``build_jail_argv`` also binds).

    Built entirely from env/config the dispatcher already sets for this card
    (never a hardcoded repo/project path — those vary per install and come from
    ``kanban.sandbox_repo_copies``/``HERMES_KANBAN_SANDBOX_RW``, the extension
    points for "extra writable paths a card genuinely needs" — e.g. a
    *-worker skill's own persistent repo-copy `.git` dir that a `git worktree
    add` run against it needs; the fork cannot know every installation's repo
    layout, so these are the deliberate extension points, not a guess). Note
    that a path detected as a git dir (``_looks_like_git_dir``) is NOT bound
    fully writable by ``build_jail_argv`` — only its ``objects``/``refs``/
    ``logs``/``worktrees`` subdirs are (see ``_git_dir_writable_binds``); this
    list only decides WHICH directories are in scope, not how much of each is
    actually bound writable.

    ``/tmp`` and ``/var/tmp`` are deliberately NOT bound real-writable here any
    more (see ``_base_args``): both get a private per-invocation tmpfs instead,
    so a jailed command still finds a writable fallback temp dir there without
    being able to reach another process's socket file parked in the real host
    ``/tmp`` (a tmux server's, for one). Durable/cross-call temp state belongs
    under ``TMPDIR`` (below), which the dispatcher already points at a
    per-card directory and which stays a real bind.
    """
    return [real for real, _literal, _git_dir_only in writable_allowlist_pairs(extra)]


def writable_allowlist_pairs(extra: list[str] | None = None) -> list[tuple[str, Optional[str], bool]]:
    """Like ``writable_allowlist`` but keeps each entry's literal-path alias
    (see ``_existing_dir_pair``) plus a ``git_dir_only`` flag, de-duped by the
    resolved (real) path. ``git_dir_only`` is True ONLY for the workspace's own
    worktree common git dir (round 4 security finding 1): that single entry is
    derived from CONTENT a jailed command itself can overwrite
    (``workspace/.git``), so — unlike every other entry here, which names a
    directory from env/config the dispatcher/operator controls — it must never
    be allowed to fall through to a full read-write ``--bind`` in
    ``build_jail_argv`` even if some future change to ``_worktree_common_gitdir``
    let a non-git-dir path slip past its own validation. See ``build_jail_argv``
    for the enforcement.
    """
    out: list[tuple[str, Optional[str], bool]] = []
    # This card's own workspace (scratch / dir / worktree) — never the whole
    # workspaces root: a sibling card's workspace is not this command's to write.
    pair = _existing_dir_pair(os.environ.get("HERMES_KANBAN_WORKSPACE", ""))
    if pair:
        out.append((pair[0], pair[1], False))
        common_git = _worktree_common_gitdir(pair[0])
        if common_git and common_git not in (p[0] for p in out):
            out.append((common_git, None, True))
    # Per-card temp dir (fork local commit "card_temp_env" points TMPDIR/TMP/TEMP
    # at a folder unique to this task before any of this process's commands run).
    for var in ("TMPDIR", "TMP", "TEMP"):
        pair = _existing_dir_pair(os.environ.get(var, ""))
        if pair:
            out.append((pair[0], pair[1], False))
    # The one place a jailed `git worktree add` may create a NEW worktree
    # (config-overridable, ~/wt by default — see _sandbox_worktree_root_candidate).
    # Included only when it already exists (same as every other entry here):
    # creating it is a one-time install step, never a side effect of evaluating
    # the allow-list (which must stay side-effect-free — it runs on every
    # jailed spawn, including from test processes that must not touch a real
    # host's actual home directory).
    pair = _existing_dir_pair(_sandbox_worktree_root_candidate())
    if pair:
        out.append((pair[0], pair[1], False))
    # Persistent repo-copy git dirs named in config (kanban.sandbox_repo_copies)
    # — a *-worker skill's own clone that a `git worktree add` runs against.
    for git_dir in _configured_repo_copy_git_dirs():
        pair = _existing_dir_pair(git_dir)
        if pair:
            out.append((pair[0], pair[1], False))
    # Package-manager caches a build/test genuinely needs (uv/pip/git under
    # ~/.cache, npm's default cache, bun's install cache).
    home = Path.home()
    for rel in (".cache", ".npm", ".bun"):
        pair = _existing_dir_pair(home / rel)
        if pair:
            out.append((pair[0], pair[1], False))
    # Operator/skill-named extra paths this card needs (e.g. a persistent dev-repo
    # clone's .git dir that a `git worktree add` run against it will write into —
    # the fork cannot know every installation's repo layout, so this is the escape
    # valve, not a guess). Colon-separated, same convention as the existing wrapper.
    for src in (extra or [], (os.environ.get("HERMES_KANBAN_SANDBOX_RW", "") or "").split(":")):
        for p in src:
            pair = _existing_dir_pair(p)
            if pair:
                out.append((pair[0], pair[1], False))
    seen: set[str] = set()
    deduped: list[tuple[str, Optional[str], bool]] = []
    for real, literal, git_dir_only in out:
        if real not in seen:
            seen.add(real)
            deduped.append((real, literal, git_dir_only))
    return deduped


# --- git dir: only what a commit / `git worktree add` actually write ---

# A commit writes new blobs/trees/commits (objects, shared across worktrees),
# updates a branch/tag (refs) and appends a reflog line (logs, including each
# worktree's own under worktrees/<name>/logs); `git worktree add` additionally
# creates worktrees/<name>/ (that worktree's own HEAD/index/commondir/gitdir/
# logs). That is the WHOLE set. Everything else in a git dir — config (where
# core.fsmonitor/core.hooksPath live), hooks (present or not: a writable hooks
# dir is how a jailed command runs code on the coordinator's next unjailed git
# command in the SAME repo), HEAD, index, info, packed-refs — stays read-only,
# inherited straight from the root ro-bind: never separately bound.
_GIT_DIR_WRITABLE_SUBDIRS = ("objects", "refs", "logs", "worktrees")


def _looks_like_git_dir(path: Path) -> bool:
    """True when *path* is a git (common) directory. ``objects`` is the one
    marker present on every real git dir (bare, non-bare, or a worktree's
    COMMON dir, which ``_worktree_common_gitdir`` already resolves to) and
    absent from an ordinary directory a card legitimately wants fully writable
    (its own workspace, a package cache, the worktree root)."""
    try:
        return (path / "objects").is_dir()
    except OSError:
        return False


def _git_dir_writable_binds(git_dir: Path, *, create: bool = True) -> list[str]:
    """Every subdir inside *git_dir* a commit or `git worktree add` actually
    writes: with *create* (the default — ``build_jail_argv``'s own use, which
    needs a real mountpoint to ``--bind`` onto), creates one that doesn't exist
    yet (a fresh repo has no ``logs/`` before its first commit, no ``worktrees/``
    before its first `worktree add`); with ``create=False`` (the confinement-CHECK
    path — see ``_confinement_roots_for_entry``), returns the identical candidate
    paths without touching the filesystem, because a check only needs to know
    WHERE the boundary is, never to materialize it (``writable_allowlist_pairs``'s
    own docstring: evaluating the allow-list "must stay side-effect-free" — true
    of that function in isolation, broken one call away from it when the mkdir
    ran on every check too; round 2 security review, non-blocking note 1). Never
    ``config``/``hooks``/``HEAD``/``index``/``info``/``packed-refs`` either way."""
    out: list[str] = []
    for name in _GIT_DIR_WRITABLE_SUBDIRS:
        sub = git_dir / name
        if create:
            try:
                sub.mkdir(exist_ok=True)
            except OSError:
                continue
        out.append(str(sub))
    return out


def _confinement_roots_for_entry(
        real: str, git_dir_only: bool, looks_like_git: Optional[bool] = None,
        *, create: bool = True) -> list[str]:
    """The directory (or directories) ONE ``writable_allowlist_pairs()`` entry
    *(real, _literal, git_dir_only)* actually contributes to "may write here",
    by the identical per-entry rule ``build_jail_argv`` already applies when it
    decides what to ``--bind``: a ``git_dir_only`` entry that is not a real git
    dir (``_looks_like_git_dir``) contributes nothing — round 4 security
    finding 1 says this entry must never fall through to a full writable root,
    even if a future change to ``_worktree_common_gitdir``'s own validation let
    a non-git-dir path slip past it; a real git dir (``git_dir_only`` or not —
    an entry named by ``kanban.sandbox_repo_copies``/``HERMES_KANBAN_SANDBOX_RW``
    gets the identical restriction, same as the workspace's own worktree common
    dir) contributes only its ``objects``/``refs``/``logs``/``worktrees``
    subdirs (``_git_dir_writable_binds`` — never ``config``/``hooks``/``HEAD``/
    ``index``/``info``/``packed-refs``: a writable hooks dir runs code on the
    coordinator's next unjailed git command, see the module docstring);
    anything else contributes the whole directory.

    *looks_like_git* lets a caller that already computed it (``build_jail_argv``)
    skip a second stat; left None, this stats *real* itself. *create* is forwarded
    to ``_git_dir_writable_binds`` unchanged — True (the default, ``build_jail_argv``'s
    own call) actually creates the git-dir subdirs bwrap needs to bind onto; False
    (every ``_confinement_roots`` call, i.e. every confinement CHECK) only reads
    candidate paths, never the filesystem — see that function's docstring.

    ``build_jail_argv`` (per entry, directly) and ``confined_write_refusal``
    (every entry flattened, via ``_confinement_roots``) both derive their
    writable-path decision from this ONE function, so the jailed command's own
    bind set and the in-process write-tool confinement can never drift apart —
    the bug this closes: the confinement check used to compare against
    ``writable_allowlist()``, which names a git folder's WHOLE directory as
    in-scope (that function's own docstring: "this list only decides WHICH
    directories are in scope, not how much of each is actually bound
    writable"), so a write into a writable-allow-listed git folder's own
    ``hooks``/``config`` — read-only to every jailed subprocess spawn — was
    refused by no file tool at all.
    """
    if looks_like_git is None:
        looks_like_git = _looks_like_git_dir(Path(real))
    if looks_like_git:
        return _git_dir_writable_binds(Path(real), create=create)
    if git_dir_only:
        return []
    return [real]


def _confinement_roots(pairs: list[tuple[str, Optional[str], bool]]) -> list[str]:
    """Every directory the in-process file tools (``confined_write_refusal``)
    may write to: each ``writable_allowlist_pairs()`` entry flattened through
    ``_confinement_roots_for_entry`` — see that function for the per-entry
    rule shared with ``build_jail_argv``. ``create=False``: a confinement CHECK
    never creates a git dir's subdirs as a side effect of being asked whether a
    path is in scope — only ``build_jail_argv`` (which needs a real mountpoint)
    does that."""
    out: list[str] = []
    for real, _literal, git_dir_only in pairs:
        out.extend(_confinement_roots_for_entry(real, git_dir_only, create=False))
    return out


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
# Everything else (the live gateway's own control socket under the Hermes
# home, any other service's socket file anywhere else on disk) is handled
# generically by _hidden_unix_socket_binds in build_jail_argv, not one place
# at a time.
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
    two candidates usually resolve to one real path — bind it once). Kept as
    an explicit belt-and-braces check alongside the generic
    ``_hidden_unix_socket_binds`` below (which also covers it when the daemon
    is actually listening) because a well-known path is worth checking even
    when a timing gap left it out of a point-in-time /proc/net/unix scan."""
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


_GUI_HANDLE_ENV_VARS = ("DISPLAY", "XAUTHORITY", "WAYLAND_DISPLAY", "DBUS_SESSION_BUS_ADDRESS")


def _base_args() -> list[str]:
    """Built fresh each call: cheap stat/env checks, and the PTY controlling-
    terminal decision depends on the live kernel sysctl, so this must not be a
    frozen module-level constant.

    Always adds ``--unshare-pid``: the jailed command gets its own PID
    namespace, so ``--proc /proc`` (already unconditional, below) mounts a
    procfs scoped to THAT namespace instead of the host's -- the 2026-12-15
    06:28 fix. Before this, a jailed command shared the host's
    PID namespace end to end: it could list and signal every process of the
    account, the gateway and the user's own ``systemd --user``
    included -- which is exactly how a jailed `pkill -u <user> -f "systemd
    --user"` (meant to stop a test daemon) also matched and stopped the real
    user service manager that morning, taking the gateway down with it until a
    human logged in over ssh. With the namespace, a jailed `ps`/`kill -0`/
    `/proc` listing sees only its own command's descendants; the X-server-argv
    residual the module docstring and ``_x11_server_auth_files`` used to name
    (\"still visible to a jailed ps because this jail has no PID namespace\")
    is closed by the same change, not a separate fix.

    Deliberately NOT paired with ``--die-with-parent`` (confirmed live,
    2026-12-15: bwrap's own docs say --die-with-parent kills every sandboxed
    process \"when bwrap OR bwrap's parent dies\", and the unprivileged outer
    bwrap process it actually spawns exits as soon as the given COMMAND exits
    -- long before any detached grandchild inside the new namespace is done.
    Measured directly: a `setsid long_runner &` backgrounded from inside an
    `--unshare-pid` jail survives past the wrapping bwrap call returning (the
    namespace's own internal reaper keeps it alive, exactly as bwrap's man
    page describes -- \"the pid 1 process exits ... when there are no other
    processes in the sandbox left\"); add --die-with-parent and it is SIGKILLed
    immediately instead, regardless of whether the worker process that spawned
    bwrap ever dies at all. A dispatcher-owned worker's own long-running
    background command (`terminal(background=true)`) needs exactly this
    survival -- the restart-safe systemd scope (``_memory_capped_scope_argv``)
    exists so it can keep running past the worker process's own exit, which
    --die-with-parent would silently defeat for every such command, not just
    the crash case the name suggests.

    Every jailed call gets this same isolated namespace, including the
    browser-harness daemon-ensure half-step (``tools/browser_use_cli.py``'s
    ``_browser_exec_argvs``): the harness (a separate, vendored package this fork
    does not control) self-daemonizes on its first call and publishes its own pid to
    a file so a LATER, separate jailed call can find and stop it
    (``harness_pid_file``/``_own_harness_daemon``/``stop_harness_daemons``), but
    nothing reads that pid from inside this call's own namespace: ``_own_harness_daemon``
    returns False before ever looking at it whenever ``is_worker_process()`` is true,
    which is true in exactly the processes this jail ever wraps
    (``is_dispatcher_owned_worker_process()``). A namespace-local pid (bwrap's own
    COMMAND always lands on pid 2 inside a fresh namespace — measured directly) is
    therefore never read by anything that would misinterpret it. The harness daemon
    itself still survives the ensure call returning: it self-daemonizes into its own
    detached session (``ipc.spawn_kwargs()``), and a detached child outlives bwrap's
    own top-level process exiting the same way any other backgrounded command does
    inside an ``--unshare-pid`` jail (measured directly: a ``setsid long_runner &``
    backgrounded from inside the jail keeps appending to a file on the shared
    writable bind for several seconds after the wrapping bwrap call itself has
    already returned). The ensure step also gets ``-P`` and its own cwd/
    ``BH_AGENT_WORKSPACE`` pinned at a fixed sentinel directory
    (``tools/browser_use_cli.py``'s ``_ensure_step_sentinel_dir``/``_ensure_step_env_and_cwd``),
    since a model-planted ``agent_helpers.py``/cwd module must never run even inside
    this call's own, isolated namespace; and the call that starts the daemon captures
    its own stdout/stderr through real files instead of pipes
    (``_run_cli_killing_process_group``'s own ``capture_via_files``), since the
    namespace's reaper process keeps a captured pipe's write end open for as long as
    the daemon lives, which would otherwise make that call wait for the DAEMON to
    exit rather than for itself.
    """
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
        # Own PID namespace: a jailed `ps`/`/proc` listing and `kill -0`/`kill`
        # reach only this command's own descendants, never the gateway, the
        # user's systemd --user, or any other process of the account (see this
        # function's own docstring for the incident this closes and why it is
        # deliberately never paired with --die-with-parent).
        "--unshare-pid",
    ]
    # Take away the HANDLE a jailed command would otherwise use to find a local
    # GUI display and its auth cookie by name (module docstring: this does not
    # close the display's abstract-namespace socket, only the discoverable
    # name/cookie-path pair a program normally reads from its own environment;
    # _x11_authority_binds below takes away the cookie FILE on top of this).
    for var in _GUI_HANDLE_ENV_VARS:
        args += ["--unsetenv", var]
    args += _ssh_auth_sock_bind(uid)
    args += _docker_socket_binds()
    if not _tiocsti_hardened():
        args.append("--new-session")
    return args


# --- generic path-socket hiding (round 2 item 2) ---

def _parse_unix_socket_paths(proc_net_unix_text: str) -> list[str]:
    """Every PATH-bound (not abstract, not unnamed) AF_UNIX socket path named in
    ``/proc/net/unix``'s own format (one row per currently-open socket,
    system-wide): ``sk RefCount Protocol Flags Type St Inode [Path]`` —
    whitespace-separated, the path (when the socket is bound to one) is the
    8th field. This is the generic source of truth for item 2's fix: a path
    socket this jailed command could otherwise connect to (the gateway's
    control socket, a tmux server's, a D-Bus bus) without any per-service
    enumeration, pure parsing so it is unit-testable without a real
    ``/proc/net/unix`` or real sockets."""
    paths = []
    for line in proc_net_unix_text.splitlines()[1:]:  # [0] is the header row
        fields = line.split()
        if len(fields) < 8:
            continue
        path = fields[7]
        if path.startswith("/"):
            paths.append(path)
    return paths


def _under_any(path: str, roots: tuple[str, ...]) -> bool:
    return any(path == r or path.startswith(r.rstrip("/") + "/") for r in roots)


# --- in-process file-tool write confinement (write_file / patch) ---

def confined_write_refusal(path: str) -> Optional[str]:
    """None when a dispatcher-owned worker's in-process file tools (``write_file``/
    ``patch``, via ``tools.file_operations``) may write *path*; otherwise a plain
    error string naming the path, for the caller to return as an ordinary tool
    error (never a traceback, never a silent no-op).

    This is the file-write half of what ``wrap_worker_subprocess_argv`` already
    gives every spawned COMMAND: ``tools/file_operations.py``'s write path never
    went near this module at all (``atomic_write`` writes through a symlink by
    design, and ``_native_path`` only joins a relative path against cwd — neither
    checks against anything), so a dispatched worker's ``write_file``/``patch``
    could create or replace any file the account owns.

    Gating mirrors ``jail_required()`` exactly (same escape hatch, same
    ``kanban.sandbox_workers`` switch, same Linux-only reach — bwrap, and so this
    confinement, do not exist elsewhere): outside a dispatcher-owned worker
    process, or with the switch off/escaped, this always returns None and the
    file tools behave exactly as they did before this function existed.

    Confinement is derived from ``writable_allowlist_pairs()`` through
    ``_confinement_roots`` — the SAME per-entry rule ``build_jail_argv`` applies
    when it decides what a jailed command's subprocess spawn may ``--bind``
    (skip a ``git_dir_only`` entry that isn't a real git dir; for a real git dir
    allow only its ``objects``/``refs``/``logs``/``worktrees`` subdirs, never
    ``config``/``hooks``; otherwise the whole directory) — never the plain
    ``writable_allowlist()`` list, which names a git folder's WHOLE directory as
    in-scope (that function's own docstring) and would let this check pass a
    write into a git folder's own ``hooks``/``config``, directories read-only to
    every jailed subprocess spawn. *path* is expected already resolved against
    the caller's own cwd
    (``_native_path``'s job for the native write path; the shell-script write
    path's own cwd-join is equivalent); this function resolves the REMAINING
    symlink chain itself (``os.path.realpath`` — the exact operation
    ``file_operations_native.atomic_write`` performs on its own target, see that
    function's docstring: "a symlink target is written through") before comparing
    against the allow-list, so a symlink planted inside the workspace that points
    outside it is judged by where it actually points, never by the link's own
    on-allowlist location; a ``..`` component is collapsed the same way.
    Resolution always happens before the check, never the reverse — checking the
    literal (pre-resolution) path first would let exactly this escape through.

    Called TWICE per native write, by design, as the one source of truth for
    "is this path in scope" (round 2 security finding): once as a cheap early
    gate in ``tools.file_operations.ShellFileOperations._atomic_write`` (also the
    only gate the shell-script write path gets), and again, unmodified, as the
    ``confine`` callback ``file_operations_native.atomic_write`` invokes AFTER it
    has already opened the target directory as a descriptor — so the second call
    judges the descriptor's OWN canonical path (read back from ``/proc/self/fd``),
    never the original argument, and the write that follows addresses that same
    descriptor by basename only. A directory component swapped between the two
    calls can therefore never separate "approved" from "written": the second
    call's answer is never stale by the time the bytes land, because nothing
    about the write's target can change after that descriptor was opened.
    """
    if not jail_required():
        return None
    try:
        real = os.path.realpath(path)
    except OSError:
        real = path
    if _under_any(real, tuple(_confinement_roots(writable_allowlist_pairs()))):
        return None
    return (
        f"Write refused: '{path}' resolves outside this card's writable "
        "workspace (a dispatcher-owned worker's file tools are confined to its "
        "own workspace/temp/worktree directories, the same allow-list a spawned "
        "command's jail already uses).")


def _hidden_unix_socket_binds(writable_dirs: list[str], uid: int) -> list[str]:
    """``--bind /dev/null <path>`` for every currently-open PATH AF_UNIX socket
    this jail's read-only root bind would otherwise leave reachable — the
    generic fix for item 2 (the live gateway's control socket, a D-Bus bus,
    anything else on disk), rather than enumerating one known service at a
    time. Excludes: SSH_AUTH_SOCK (the one legitimate socket a jailed git/ssh
    command needs); anything already inside a writable bind (this card's own
    socket, if it ever creates one); and anything already hidden behind the
    private /tmp, /var/tmp, /run/user/<uid> tmpfs mounts in ``_base_args``
    (redundant there, and that tmpfs is mounted earlier in the argv, so the
    real path wouldn't even exist inside it to bind onto).

    PATH sockets only, by construction: ``_parse_unix_socket_paths`` reads the
    8th ``/proc/net/unix`` field, present only for a socket bound to a
    filesystem path. An ABSTRACT-namespace AF_UNIX socket (name starts with a
    NUL byte) has no path to read there and lives in the NETWORK namespace,
    not the filesystem — this function (and the read-only root bind it
    patches around) cannot see or hide it, with or without the exclusions
    above; only ``--unshare-net`` would, and this jail never takes that
    (module docstring). A local X11 display's abstract twin of its
    ``/tmp/.X11-unix/`` path socket is the running example.

    Resolved to its real path before use (same reasoning as the docker-socket
    check below): ``/var/run`` is conventionally a symlink to ``/run``, and a
    socket the kernel reports through that symlinked prefix (fail2ban's
    ``/var/run/fail2ban/fail2ban.sock`` is a common example) makes bwrap refuse
    to build ANY bind target through it — "Can't mkdir parents ... No such
    file or directory" — which previously broke the ENTIRE jailed spawn, not
    just the one socket, whenever such a daemon happened to be running.
    """
    try:
        with open("/proc/net/unix", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return []
    ssh_sock = os.environ.get("SSH_AUTH_SOCK", "")
    hidden_roots = ("/tmp", "/var/tmp", f"/run/user/{uid}")
    args: list[str] = []
    seen: set[str] = set()
    for path in _parse_unix_socket_paths(text):
        if path == ssh_sock:
            continue
        try:
            real = os.path.realpath(path)
        except OSError:
            real = path
        if real in seen:
            continue
        if _under_any(real, hidden_roots) or _under_any(real, tuple(writable_dirs)):
            continue
        try:
            st = os.lstat(real)
        except OSError:
            continue
        if not stat.S_ISSOCK(st.st_mode):
            continue
        seen.add(real)
        args += ["--bind", "/dev/null", real]
    return args


_X11_SERVER_BASENAMES = ("Xvfb", "Xorg", "Xvnc", "Xtigervnc", "Xwayland")


def _parses_as_xauthority_entry(data: bytes) -> bool:
    """Cheap shape check, not a real Xau(3) parser: true when *data* opens
    with at least one well-formed length-prefixed entry (family, address,
    display number, auth name, auth data — each of the latter four is a
    16-bit big-endian length followed by that many bytes). It deliberately
    does not validate the family value itself (new address families get
    added over time and this has no business rejecting one) — only that the
    length fields are internally consistent and fit inside the data, which
    an arbitrary file named by an attacker essentially never satisfies by
    chance (a directory can't even reach this far — see
    ``_is_regular_xauth_like_file``), while a genuine cookie xauth itself
    wrote always does.
    """
    offset = 0

    def read_u16() -> int:
        nonlocal offset
        if offset + 2 > len(data):
            raise ValueError("short")
        value = int.from_bytes(data[offset:offset + 2], "big")
        offset += 2
        return value

    def skip_field() -> None:
        nonlocal offset
        length = read_u16()
        if offset + length > len(data):
            raise ValueError("short")
        offset += length

    try:
        read_u16()  # family
        skip_field()  # address
        skip_field()  # display number
        skip_field()  # auth name
        skip_field()  # auth data
    except ValueError:
        return False
    return True


def _is_regular_xauth_like_file(path: str) -> bool:
    """True only when *path* (after resolving symlinks) names a REGULAR file
    whose content parses as an X-authority entry. Both checks exist because
    the only caller passes in a value taken straight from a process's own
    argv (see ``_x11_server_auth_files``'s docstring: that value is chosen
    by whoever started the process, i.e. the party this jail exists to
    confine) — a directory, device node or fifo named there must never
    reach bwrap's ``--bind`` (binding one onto an unrelated path breaks
    every LATER jailed spawn that path's identity check would otherwise have
    protected, not just this one bind), and a regular file that is not even
    shaped like a cookie is refused outright as the cheapest guard against
    naming some arbitrary readable file (a card's own source file, say) as
    the thing to hide.
    """
    try:
        real = os.path.realpath(path)
        st = os.stat(real)
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode):
        return False
    try:
        with open(real, "rb") as f:
            data = f.read(4096)
    except OSError:
        return False
    return _parses_as_xauthority_entry(data)


def _x11_server_auth_files(proc_root: str = "/proc") -> list[str]:
    """The file named after ``-auth`` in the argv of every running X server
    process, read straight from ``<proc_root>/<pid>/cmdline`` (the NUL-
    separated argv Linux exposes per process — this function itself runs at
    the HOST level, while building the jail's own argv, so it sees every
    process regardless of which namespace spawned it, the same as any other
    system-wide ``/proc`` scan; a jailed ``ps`` sees it too only when that
    jailed command shares the host's PID namespace — today, only the
    browser-harness CLI wrap, see ``_base_args``'s docstring. This function
    exists only to hide the FILE that argv names, never the argv itself —
    see ``_x11_authority_binds``).

    Both the process's identity and the ``-auth`` value itself are input
    THE PROCESS BEING SCANNED CHOSE, not a fact this jail can trust on its
    own: ``argv[0]`` is one `exec -a NAME` away from reading ``Xvfb`` for a
    process that is nothing of the kind, and the ``-auth`` argument is free
    text that needs no file on disk at all (round 3 security review — a
    command running inside ANY jailed command's own process tree can start
    such a process, and it is still visible to this HOST-level scanner
    regardless of whether that jailed command's own PID namespace is shared
    or private: an ancestor namespace always sees every descendant namespace's
    processes, by construction). So a process counts as an X server only when BOTH
    ``os.path.basename(argv[0])`` AND ``os.path.basename(os.readlink(.../exe))``
    are one of ``_X11_SERVER_BASENAMES`` (Xvfb, Xorg, Xvnc, Xtigervnc,
    Xwayland) — ``argv[0]`` is forgeable, ``/proc/<pid>/exe`` names the real
    binary the kernel executed and is not — and a candidate ``-auth`` value
    is kept only when it is an absolute path AND
    ``_is_regular_xauth_like_file`` accepts it (a regular file whose content
    parses as an X-authority entry). A relative value is dropped rather than
    resolved against this (the builder's) cwd, which would let a forged
    process cover an unrelated file there.

    *proc_root* defaults to the real ``/proc`` and is a parameter purely so a
    test can point it at a fake tree instead of the real, system-wide process
    list — which would make a test's outcome depend on whatever happens to be
    running on whatever host it executes on.

    Best-effort throughout: a PID directory that disappears between the
    listdir and the read (the process exited), or a ``cmdline``/``exe`` this
    process cannot read, is silently skipped rather than raising — the
    caller must still get a jail even on a host whose /proc is actively
    changing underneath it. What these checks do NOT close: a forger that
    controls a real X-server binary's PID (none of these processes run as
    this jail's confined party in the first place) still passes every check
    here, and the argv of a genuine or forged candidate alike stays visible
    to a jailed ``ps`` that shares the host PID namespace (today, only the
    browser-harness wrap — see the module and
    ``_x11_authority_binds`` docstrings for the full residual.
    """
    found: list[str] = []
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return found
    for name in entries:
        if not name.isdigit():
            continue
        pid_dir = os.path.join(proc_root, name)
        try:
            with open(os.path.join(pid_dir, "cmdline"), "rb") as f:
                raw = f.read()
        except OSError:
            continue
        argv = [p.decode("utf-8", "replace") for p in raw.split(b"\x00") if p]
        if not argv:
            continue
        if os.path.basename(argv[0]) not in _X11_SERVER_BASENAMES:
            continue
        try:
            exe_target = os.readlink(os.path.join(pid_dir, "exe"))
        except OSError:
            continue
        if os.path.basename(exe_target) not in _X11_SERVER_BASENAMES:
            continue
        for i, arg in enumerate(argv):
            if arg != "-auth" or i + 1 >= len(argv):
                continue
            candidate = argv[i + 1]
            if not os.path.isabs(candidate):
                continue
            if _is_regular_xauth_like_file(candidate):
                found.append(candidate)
    return found


def _x11_authority_binds(writable_dirs: list[str], uid: int, proc_root: str = "/proc") -> list[str]:
    """``--bind /dev/null <path>`` for every X-authority cookie FILE this
    jail's read-only root bind would otherwise leave readable, from THREE
    sources: the path ``XAUTHORITY`` names in the PARENT (unjailed)
    environment when it is set, or ``~/.Xauthority`` (the default xauth
    falls back to when XAUTHORITY is unset); a running Bot Desktop's own
    cookie; and the file named after ``-auth`` in the argv of any running X
    server (``_x11_server_auth_files``, round 2 review).

    The Bot Desktop source is not a special case of the first:
    ``tools/environments/local.py``'s ``_make_run_env`` merges
    ``tools.bot_desktop.runtime.published_env()`` into the spawned CHILD's
    run_env only — it never touches this (or any) process's own
    ``os.environ`` (see that module's own docstring on why: it is called
    from every browser/cua-driver env builder and must stay a pure read) —
    so reading ``os.environ["XAUTHORITY"]`` alone misses the Bot Desktop's
    cookie entirely while still handing it to the jailed command's
    environment. Two more candidates cover it: ``published_env()``'s own
    XAUTHORITY value (the live path, when a desktop is actually running) and
    ``tools.bot_desktop.runtime.state_dir() / "Xauthority"`` directly (the
    cookie file by its fixed location, covering a stale cookie left on disk
    after the desktop has stopped publishing). Both imports are best-effort:
    an installation without the Bot Desktop feature (or one where importing
    it fails for any other reason) simply contributes no extra candidate,
    same as every other optional integration point in this file.

    The X-server-argv source covers the case the other two both miss: a
    display started with an explicit, non-default ``-auth <file>`` whose
    cookie sits at neither the env-named path, ``~/.Xauthority``, nor any Bot
    Desktop location — the live case the round 2 review measured (a host
    with no Bot Desktop and no XAUTHORITY set, where a real X server still
    listens with its own ``-auth`` cookie). A jailed ``ps`` sharing the host's
    PID namespace (today, only the browser-harness CLI wrap — see
    ``_base_args``'s docstring) already shows that server's argv; reading
    ``/proc/<pid>/cmdline`` here only to hide the FILE
    it names, not the argv itself. Unlike the other two, THIS source is input
    a process running inside a jail can choose (round 3 security review: one
    ``exec -a Xvfb ... -auth <anything>`` line, no file on disk required) —
    ``_x11_server_auth_files`` is where that is handled, by requiring
    ``/proc/<pid>/exe`` (not just the forgeable ``argv[0]``) to name a real
    X-server binary and the ``-auth`` value to be an absolute path to an
    existing regular file that parses as an X-authority entry; a directory,
    device, fifo or relative path never reaches this function's own
    candidate list at all, so it can never reach bwrap's ``--bind``.

    ``_base_args`` already strips DISPLAY/XAUTHORITY/WAYLAND_DISPLAY/
    DBUS_SESSION_BUS_ADDRESS from the JAILED command's own environment — that
    takes away the HANDLE a program reads to find the cookie by name; this
    takes away the COOKIE FILE itself, so a command that already knows (or
    guesses) a display's socket cannot still authenticate against it by
    reading the file straight off disk. What this still leaves open, even
    with all three sources covered and the round 3 shape checks in place: a
    cookie COPY at a path none of the three names; a cookie inside this
    invocation's own writable allow-list (excluded below on purpose — not
    this function's business); a GENUINE X server's own real cookie file can
    still be named by a forged process and gets hidden (working as intended,
    not a gap); the X server's argv itself, still visible to a jailed ``ps``
    that shares the host PID namespace (today, only the browser-harness
    wrap); and the display's
    abstract-namespace socket itself for a display with no authentication at
    all, or one whose number a jailed command guesses (module docstring) —
    none of that is something this filesystem-only jail can close.

    Same two exclusions as ``_hidden_unix_socket_binds``: a path already
    inside this invocation's own writable allow-list is left alone (not this
    function's business), and a path already under the private /tmp,
    /var/tmp, /run/user/<uid> tmpfs ``_base_args`` mounts earlier in the argv
    is skipped — that tmpfs has already emptied it, and binding onto a path
    that no longer exists there would fail to build the jailed spawn at all,
    not just this one bind.
    """
    candidates: list[str] = []
    xauth_env = os.environ.get("XAUTHORITY", "")
    if xauth_env:
        candidates.append(xauth_env)
    candidates.append(str(Path.home() / ".Xauthority"))
    try:
        from tools.bot_desktop.runtime import published_env, state_dir
        bot_xauth = published_env().get("XAUTHORITY", "")
        if bot_xauth:
            candidates.append(bot_xauth)
        candidates.append(str(state_dir() / "Xauthority"))
    except Exception:
        pass  # no Bot Desktop integration on this install: no extra candidate
    candidates.extend(_x11_server_auth_files(proc_root))
    hidden_roots = ("/tmp", "/var/tmp", f"/run/user/{uid}")
    seen: set[str] = set()
    args: list[str] = []
    for candidate in candidates:
        try:
            real = os.path.realpath(candidate)
        except OSError:
            real = candidate
        if real in seen:
            continue
        if _under_any(real, hidden_roots) or _under_any(real, tuple(writable_dirs)):
            continue
        if not os.path.exists(real):
            continue
        seen.add(real)
        args += ["--bind", "/dev/null", real]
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


def build_jail_argv(command: list[str], *, extra_writable: list[str] | None = None) -> list[str]:
    """The real bwrap invocation wrapping *command*.

    Raises :class:`WorkerJailUnavailable` when bwrap is missing or a minimal jail
    fails to build — the caller must refuse the command rather than run it bare.
    Every caller gets the same isolated PID namespace (``_base_args``'s own,
    unconditional ``--unshare-pid``) — there is no shared-namespace escape hatch.
    """
    usable, reason = _bwrap_usable()
    if not usable:
        raise WorkerJailUnavailable(reason)
    bwrap = shutil.which("bwrap")
    pairs = writable_allowlist_pairs(extra_writable)
    writable_dirs: list[str] = []
    args = [bwrap, *_base_args()]
    for real, literal, git_dir_only in pairs:
        real_path = Path(real)
        looks_like_git = _looks_like_git_dir(real_path)
        # _confinement_roots_for_entry carries the per-entry rule (round 4
        # security finding 1's git_dir_only skip, and the git-dir subdir-only
        # restriction) — the SAME function confined_write_refusal applies to
        # the in-process file tools, so the two can never drift apart.
        roots = _confinement_roots_for_entry(real, git_dir_only, looks_like_git)
        if not roots:
            # Either a rejected git_dir_only entry, or (impossible today, since
            # a real dir always yields at least [real]) an empty result.
            continue
        if looks_like_git:
            # Only the subdirs a commit/`worktree add` actually write — never
            # the whole git dir (config/hooks/HEAD/index/info/packed-refs stay
            # read-only; see _git_dir_writable_binds).
            for sub in roots:
                args += ["--bind", sub, sub]
            writable_dirs.append(real)
        else:
            args += ["--bind", real, real]
            if literal:
                # Same real content, bound again at the literal (symlink-preserving)
                # path a caller may have already built a child's argv from — see
                # _existing_dir_pair.
                args += ["--bind", real, literal]
            writable_dirs.append(real)
    args += _hidden_unix_socket_binds(writable_dirs, os.getuid())
    args += _x11_authority_binds(writable_dirs, os.getuid())
    args += ["--", *command]
    return args


def wrap_worker_subprocess_argv(command: list[str], *, extra_writable: list[str] | None = None) -> list[str]:
    """Entry point for every local-backend subprocess spawn (the terminal tool's
    foreground and background commands, the execute_code kernel, browser_exec's
    harness CLI process): *command* unchanged outside a dispatcher-owned worker
    process or when the sandbox is switched off/escaped; otherwise the real
    bwrap wrapper — or a refusal (:class:`WorkerJailUnavailable`) when the
    switch is on but no working jail can be built. Never a silent bare run when
    jailing is required.

    Every call site gets the same isolated PID namespace (forwarded to
    ``build_jail_argv`` / ``_base_args``) — there is no shared-namespace
    exception anywhere in this codebase.

    The jailed argv is additionally wrapped in its own ``systemd-run --user
    --scope`` with a ``MemoryMax`` cap (``_memory_capped_scope_argv``), so a
    command that eats memory is stopped at a cap in its own cgroup instead of
    sharing the enclosing ``hermes-gateway.service`` cgroup a kanban worker
    process runs in today — the 2026-12-15 incident this closes: a `bun test`
    run from a kanban worker grew to ~8.5 GB six times in an hour, the kernel
    OOM-killed it, and systemd's ``OOMPolicy=stop`` took the whole gateway down
    with it every time, because nothing had given that one command its own
    cgroup. Same mechanism ``tools.process_registry.ProcessRegistry._scope_argv``
    already uses for a background executor (``terminal(background=true)``),
    now covering the three spawn sites that had no scope wrapping at all:
    the terminal tool's FOREGROUND commands, the execute_code kernel, and
    browser_exec's harness process. Each scope actually built is recorded
    (``_record_worker_command_scope``) and stopped once this worker run ends
    (``stop_recorded_worker_command_scopes``) or the gateway stops/restarts
    (``stop_all_worker_command_scopes``) — see those functions' own docstrings
    for why a leftover detached process (``setsid sleep 93``) used to survive
    both indefinitely.
    """
    if not jail_required():
        return command
    argv = build_jail_argv(command, extra_writable=extra_writable)
    return _memory_capped_scope_argv(argv)


_memory_scope_unavailable_logged = False


def _log_memory_scope_unavailable_once(reason: str) -> None:
    """Warn once per process — the condition (no systemd-run, no reachable user
    D-Bus session) is host-level and the probe verdict this reuses is itself
    cached (``tools.process_registry``'s own bounded TTL), so this would
    otherwise fire on every single command a worker runs."""
    global _memory_scope_unavailable_logged
    if _memory_scope_unavailable_logged:
        return
    _memory_scope_unavailable_logged = True
    logger.info(
        "kanban worker command memory-cap scope unavailable (%s); this worker's "
        "commands still run jailed, just without a per-command MemoryMax cap", reason)


def _memory_capped_scope_argv(argv: list[str]) -> list[str]:
    """Wrap *argv* (already bwrap-jailed) in its own transient ``systemd-run
    --user --scope`` with ``MemoryMax`` set, so the kernel OOM-killer can only
    ever take this ONE command's cgroup, never the enclosing service's.

    A command that detaches a process past its own lifetime (``setsid sleep 93``,
    a tool that daemonises itself) leaves that process running inside THIS scope's
    cgroup even after the wrapped command's own argv exits -- cgroup membership is
    inherited through fork/setsid, and nothing SIGTERMs the scope just because its
    original main process is gone (a systemd scope's lifetime tracks every process
    in its cgroup, not the one it was invoked with). Before this, nothing ever
    recorded the unit name anywhere, so nothing ever stopped it either (the security
    review's caveat on PR #23). Every scope actually built here
    is now recorded (``_record_worker_command_scope``) so it is stopped once this
    WORKER RUN ends (``stop_recorded_worker_command_scopes``, registered as an
    ``atexit`` hook on the first scope recorded) -- never at the end of the single
    command that built it, so a command's own intentionally-detached daemon (the
    browser-harness daemon ``tools/browser_use_cli.py`` starts on its first call)
    keeps serving every later command in the same run. ``stop_all_worker_command_scopes``
    is the separate, gateway-owned belt-and-braces net for a worker that never got to
    run its own exit hook (killed, crashed, OOM'd) -- see that function's docstring.

    Reuses ``tools/process_registry.py``'s existing probe (cached, bounded
    TTL — ``_systemd_run_user_scope_available``), its memory-bound math
    (``_worker_memory_max_bytes``: min of the enclosing cgroup's own
    ``memory.max`` and half of physical RAM, capped at 4 GiB;
    ``TERMINAL_LOCAL_MEMORY_MAX_MB`` only tightens that bound, never widens
    it) and its scope-argv builder (``_build_systemd_scope_argv``). Adds no
    second knob. systemd-run wraps the ALREADY-jailed bwrap argv, never the
    reverse — the same order ``ProcessRegistry._scope_argv`` documents:
    systemd-run itself needs its own user-bus socket, simplest left unjailed,
    and bwrap stays the innermost layer around the real command.

    Also adds ``OOMPolicy=continue`` to THIS scope only (round 1 review fix,
    #114892 follow-up), probed once via
    ``_systemd_scope_oompolicy_continue_available`` and applied only when
    this host's systemd actually accepts the property on a transient scope
    (systemd before 253 rejects it outright, #102486 — the probe's own
    failure degrades to running without it, never a refusal). Without this,
    systemd's default ``OOMPolicy=stop`` on the scope SIGTERMs the whole
    scope — the worker's shell included — right after the kernel OOM-kills
    the one process that actually grew past the cap: the worker then sees
    -15/SIGTERM (reported as "terminated by SIGTERM (kill/timeout or
    shutdown requested it to stop)") instead of the killed command's own
    exit 137, and anything chained after the killed command (``cmd; echo
    after=$?``) never runs. ``OOMPolicy=continue`` lets every OTHER process
    in the scope keep running after the kernel's kill, so the shell survives
    to report the real exit code and run what comes next. Never applied to
    ``ProcessRegistry._scope_argv``'s own gateway-cgroup scope (that call
    never passes ``extra_properties``), which keeps systemd's plain
    ``OOMPolicy=stop`` default on purpose.

    Never changes the background executor's own wrapping in ``_scope_argv``:
    that path's ``in_supervised_gateway`` check is true only for the literal
    supervised gateway process (a PID match against the running gateway's own
    PID file) and false inside any dispatcher-owned worker process (a
    different PID entirely), so the two wraps can never stack.

    Degrades exactly like the existing background path: when ``systemd-run``
    is missing, the user D-Bus session is unreachable, or anything in this
    best-effort wrap raises, this logs once per process and returns *argv*
    UNCHANGED — never a refusal. A command this jail is required for must
    still run; losing the memory cap is a degradation, not a reason to block
    a kanban card.
    """
    try:
        from tools.process_registry import (
            _build_systemd_scope_argv,
            _systemd_run_user_scope_available,
            _systemd_scope_oompolicy_continue_available,
        )
    except Exception as exc:
        _log_memory_scope_unavailable_once(f"could not import the scope helpers: {exc}")
        return argv
    try:
        available = _systemd_run_user_scope_available()
    except Exception as exc:
        _log_memory_scope_unavailable_once(f"scope availability probe errored: {exc}")
        return argv
    if not available:
        _log_memory_scope_unavailable_once("systemd-run --user --scope is unavailable")
        return argv
    try:
        oom_continue = _systemd_scope_oompolicy_continue_available()
    except Exception as exc:
        logger.debug(
            "OOMPolicy=continue probe errored (%s); this command's scope keeps "
            "systemd's default OOMPolicy=stop", exc)
        oom_continue = False
    extra_properties = ["OOMPolicy=continue"] if oom_continue else None
    owner_token = _sanitize_scope_token(os.environ.get(GATEWAY_WORKER_SCOPE_OWNER_ENV, ""), "unscoped")
    task_token = _sanitize_scope_token(os.environ.get("HERMES_KANBAN_TASK", ""), "notask")
    unit_suffix = f"cmd-{owner_token}-{task_token}-{uuid.uuid4().hex[:12]}"
    try:
        wrapped = _build_systemd_scope_argv(
            argv, unit_suffix=unit_suffix, extra_properties=extra_properties)
    except Exception as exc:
        _log_memory_scope_unavailable_once(f"scope wrap errored: {exc}")
        return argv
    if wrapped == argv:
        # _build_systemd_scope_argv degrades internally (systemd-run disappeared
        # between the availability probe above and this call) by returning *argv*
        # unchanged -- nothing was actually wrapped, so there is no scope to record.
        return argv
    _record_worker_command_scope(f"hermes-worker-{unit_suffix}.scope")
    return wrapped


_recorded_command_scopes: list[str] = []
_recorded_command_scopes_lock = threading.Lock()
_command_scope_exit_hook_registered = False

# Every _memory_capped_scope_argv-built unit name starts with this prefix (see that
# function's own docstring) -- a systemctl UNIT-NAME GLOB, not a systemd slice: a
# transient scope's cgroup is reaped by naming the scope unit itself
# (process_registry._stop_systemd_unit, which already forwards straight to
# ``systemctl --user stop <name>`` and that command accepts a glob matching every
# currently-loaded unit), so no slice membership is needed to find every one of
# them later, whichever worker process created it.
_WORKER_COMMAND_SCOPE_PREFIX = "hermes-worker-cmd-"

# Characters systemd accepts bare in a unit name, conservatively: no escaping needed,
# so a glob built from a sanitized token can never be misread as a shell/systemd
# metacharacter. Anything else collapses to "_".
_SCOPE_TOKEN_UNSAFE_RE = re.compile(r"[^A-Za-z0-9_.:-]")


def _sanitize_scope_token(raw: str, fallback: str) -> str:
    """*raw* made safe to embed bare in a systemd unit name, or *fallback* when *raw*
    is empty after sanitizing (never an empty segment -- that would widen a glob built
    from it into matching more than intended)."""
    cleaned = _SCOPE_TOKEN_UNSAFE_RE.sub("_", raw.strip())
    return cleaned or fallback


# Env var the OWNER (the gateway process itself) sets once at worker spawn time (see
# gateway/session_managed_worker.py::_bootstrap, gateway/session_kanban.py::bind_worker_context)
# so a worker's own commands embed the SAME owner token the gateway's startup/shutdown
# sweeps and ManagedWorker.close() use to build their stop globs -- computed exactly
# once, by the gateway, via ``gateway_worker_scope_owner_token`` below, rather than
# re-derived inside the worker (whose HERMES_HOME may be a routed/tiered profile under
# multiplex and so would not reliably match the physical gateway process's own identity).
GATEWAY_WORKER_SCOPE_OWNER_ENV = "HERMES_GATEWAY_WORKER_SCOPE_OWNER"

_gateway_worker_scope_owner_token_cache: Optional[str] = None


_OWNER_TOKEN_HASH_HEXLEN = 16  # hex chars (64 bits) -- see _owner_token_from_service_name


def _owner_token_from_service_name(raw: str) -> str:
    """Fixed-length hex digest of *raw* (``hermes_cli.gateway.get_service_name()``'s value)
    that can never prefix-match a DIFFERENT raw name's digest -- unlike embedding the
    sanitized service name verbatim. The default install's name (``hermes-gateway``) is a
    literal string prefix of every profile's (``hermes-gateway-<profile>``), so an unhashed
    token would let the default gateway's own ``hermes-worker-cmd-hermes-gateway-*``
    sweep/close() glob also match a PROFILE gateway's worker-command scopes, and a profile's
    own glob could likewise reach another profile's scopes whenever one name prefixes another.

    A hex digest at one FIXED length can never be a literal prefix of a DIFFERENT digest of
    the same fixed length: two equal-length strings where one starts with the other must be
    the same string. Hashing removes the whole class of collision (any one owner's name
    being a substring-from-the-start of another's), not just the instance a test happens to
    construct -- a separator character could still collide on a token embedding its own
    separator post-sanitize, a fixed-length hash cannot.
    """
    cleaned = _sanitize_scope_token(raw, "default")
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:_OWNER_TOKEN_HASH_HEXLEN]


def gateway_worker_scope_owner_token() -> str:
    """This GATEWAY PROCESS's own identity token for worker-command-scope naming --
    called by the OWNER side only (gateway startup/shutdown sweeps, ManagedWorker.close(),
    and the spawn-time env builder that hands the same value down to each worker).

    Derived from ``hermes_cli.gateway.get_service_name()`` (``hermes-gateway`` for the
    default install, ``hermes-gateway-<profile>``/``-<hash>`` otherwise -- see that
    function's own docstring) via ``_owner_token_from_service_name``: stable across this
    gateway's restarts (so a STARTUP sweep can still find a crashed previous run's leftovers
    by the same token) and -- because it is a FIXED-LENGTH hash, never the raw name itself --
    unable to prefix-match any other install's token, whether that is another PROFILE's
    gateway or the bare default install: the default's name is a literal prefix of every
    profile's (``hermes-gateway`` vs. ``hermes-gateway-<profile>``), so an unhashed token
    would let one install's sweep/close() glob also reach another's in-flight worker
    commands. Hermes runs one gateway per profile but they all share one user systemd
    manager, so this separation matters for every pair of installs, default included.
    Cached for the life of this process -- the service name cannot change without
    a restart.
    """
    global _gateway_worker_scope_owner_token_cache
    if _gateway_worker_scope_owner_token_cache is None:
        try:
            from hermes_cli.gateway import get_service_name
            raw = get_service_name()
        except Exception:
            raw = ""
        _gateway_worker_scope_owner_token_cache = _owner_token_from_service_name(raw)
    return _gateway_worker_scope_owner_token_cache


def _reset_gateway_worker_scope_owner_token_cache_for_tests() -> None:
    global _gateway_worker_scope_owner_token_cache
    _gateway_worker_scope_owner_token_cache = None


def _worker_command_scope_glob(owner_token: str, task_token: Optional[str] = None) -> str:
    """Unit-name glob for every scope tagged with *owner_token* (this gateway's own),
    optionally narrowed further to one worker's *task_token*. Never a bare, host-wide
    ``hermes-worker-cmd-*`` -- see ``gateway_worker_scope_owner_token``'s docstring for
    why that used to reach every other gateway sharing this host's user systemd manager."""
    owner = _sanitize_scope_token(owner_token, "unscoped")
    if task_token is None:
        return f"{_WORKER_COMMAND_SCOPE_PREFIX}{owner}-*"
    task = _sanitize_scope_token(task_token, "notask")
    return f"{_WORKER_COMMAND_SCOPE_PREFIX}{owner}-{task}-*"


def _record_worker_command_scope(unit_name: str) -> None:
    """Track *unit_name* -- a per-command scope THIS process's own commands just
    built -- so ``stop_recorded_worker_command_scopes`` stops it once this WORKER
    RUN ends. ``is_dispatcher_owned_worker_process`` already answers "jailing" as a
    property of the physical OS process, not of one call (see its own docstring);
    the same identity is the right boundary for this cleanup, since a worker run IS
    one OS process end to end.

    Registers ``stop_recorded_worker_command_scopes`` as an ``atexit`` hook lazily,
    once, on the FIRST scope this process ever records — most processes (an
    interactive session, a worker with sandboxing off/escaped) never reach this at
    all and pay nothing for it.
    """
    global _command_scope_exit_hook_registered
    with _recorded_command_scopes_lock:
        _recorded_command_scopes.append(unit_name)
        if not _command_scope_exit_hook_registered:
            _command_scope_exit_hook_registered = True
            atexit.register(stop_recorded_worker_command_scopes)


def stop_recorded_worker_command_scopes() -> None:
    """Stop every per-command scope THIS process's worker commands have built so
    far, then forget them -- the worker-run-END half of the cleanup. Never called
    per-command (a command's own intentionally-detached daemon, e.g. the
    browser-harness daemon, must keep serving every later command in the same
    run — see ``_memory_capped_scope_argv``): only at the end of the run itself,
    registered once as an ``atexit`` hook by ``_record_worker_command_scope`` for a
    real worker process, or called directly by a test simulating the run ending.

    Best-effort and order-independent: ``_stop_systemd_unit`` already degrades
    silently when systemd is unavailable (logged once, never a refusal — the same
    contract every other best-effort step in this file keeps), and one scope
    failing to stop must not block the rest.
    """
    with _recorded_command_scopes_lock:
        units, _recorded_command_scopes[:] = list(_recorded_command_scopes), []
    if not units:
        return
    from tools.process_registry import _stop_systemd_unit
    for unit in units:
        _stop_systemd_unit(unit)


def stop_all_worker_command_scopes(owner_token: str) -> bool:
    """Stop EVERY per-command scope THIS GATEWAY's own workers have built, by the
    ``hermes-worker-cmd-<owner_token>-*`` glob (``_stop_systemd_unit`` forwards it
    straight to ``systemctl --user stop``, which accepts a unit-name glob matching
    every currently loaded unit).

    This is the GATEWAY's own startup/stop/restart belt-and-braces net -- never a single
    worker's own cleanup (``stop_recorded_worker_command_scopes``), which must only
    ever touch the scopes it personally recorded, and never a single worker's
    owner-side reap (``stop_worker_command_scopes_for_task``), which only ever touches
    ONE worker's own scopes. It exists for the worker that never got to run its own exit
    hook at all: SIGKILLed, OOM-killed, or crashed hard enough that ``atexit`` never
    fired -- called both at gateway shutdown/restart AND at gateway startup (a crash,
    the shutdown watchdog's ``os._exit``, or a SIGKILL past ``TimeoutStopSec`` all skip
    the graceful shutdown sweep, and ``Restart=always`` means those leftovers outlive
    the restart unless startup sweeps them too).

    *owner_token* -- always this gateway's own (``gateway_worker_scope_owner_token()``)
    -- keeps the glob from reaching another install's gateway: Hermes runs one gateway
    PER PROFILE, all sharing one user systemd manager, so a bare ``hermes-worker-cmd-*``
    glob would stop every OTHER profile's in-flight worker commands too the instant any
    one profile's gateway stopped or restarted. The owner token itself is a fixed-length
    hash, never the raw service name embedded verbatim, so the DEFAULT install's token
    can never prefix-match a PROFILE's either (``hermes-gateway`` is a literal string
    prefix of ``hermes-gateway-<profile>``, so an unhashed default token's own glob would
    reach a profile gateway's scopes too).
    A gateway stop/restart/startup only ever needs to interrupt the workers IT spawned.

    True when the sweep landed (stopped something, or there was nothing to stop);
    False only when ``systemctl`` itself is unavailable.
    """
    from tools.process_registry import _stop_systemd_unit
    return _stop_systemd_unit(_worker_command_scope_glob(owner_token))


def stop_worker_command_scopes_for_task(owner_token: str, task_token: str) -> bool:
    """Stop every per-command scope ONE worker run (*task_token*, its kanban task id)
    built, by the ``hermes-worker-cmd-<owner_token>-<task_token>-*`` glob -- the OWNER
    (gateway) side's per-worker belt-and-braces net, called from
    ``gateway/session_managed_worker.py::ManagedWorker.close()`` right after the owner
    has reaped the worker process, whichever way that worker's run ended.

    A worker ended by SIGTERM or SIGKILL (a Stop, a runtime timeout, a reclaim) never
    runs its own ``atexit``-registered ``stop_recorded_worker_command_scopes`` -- only
    a clean interpreter exit does -- so without this, its scopes would stay active until
    the next gateway-wide sweep (``stop_all_worker_command_scopes``), which can be days
    away. Safe to call unconditionally on every worker close (a clean exit already
    stopped its own scopes, so this glob then matches nothing and is a harmless no-op):
    the caller only needs to know the worker was a kanban-sourced one (*task_token* set).

    True when the sweep landed (stopped something, or there was nothing to stop);
    False only when ``systemctl`` itself is unavailable.
    """
    from tools.process_registry import _stop_systemd_unit
    return _stop_systemd_unit(_worker_command_scope_glob(owner_token, task_token))


def _reset_worker_command_scope_tracking_for_tests() -> None:
    """Test hook: forget every recorded scope and the exit-hook-registered latch.

    Never unregisters the already-queued ``atexit`` callback (harmless to leave
    queued more than once — it is idempotent, and simply finds nothing left to
    stop on a second invocation).
    """
    global _command_scope_exit_hook_registered
    with _recorded_command_scopes_lock:
        _recorded_command_scopes.clear()
        _command_scope_exit_hook_registered = False


def worker_subprocess_scope_env(env: dict) -> dict:
    """*env* augmented with the ``XDG_RUNTIME_DIR``/``DBUS_SESSION_BUS_ADDRESS``
    pair a dispatcher-owned worker's systemd-run-wrapped command (see
    ``wrap_worker_subprocess_argv``/``_memory_capped_scope_argv``) needs so
    ``systemd-run`` itself can reach the user bus and register the scope.

    Every local-backend spawn site builds its own sanitized env, which can
    silently drop those two variables even though the availability PROBE that
    approved the wrap passed its own freshly-derived pair (see
    ``tools.process_registry.systemd_user_bus_env``) — without this, the real
    spawn's ``systemd-run`` would fail to register the scope despite the probe
    having just proven it reachable. Call this on the env a caller is about to
    pass to ``Popen`` alongside ``wrap_worker_subprocess_argv`` for the argv.

    A no-op outside a dispatcher-owned worker process or when jailing is not
    required (escape hatch, sandbox switched off, non-Linux): nothing in that
    argv will ever be a ``systemd-run`` invocation, so there is nothing for
    these two variables to serve. Harmless even when the argv this env ends
    up paired with could not actually be scope-wrapped (``systemd-run``
    unavailable): the pair only matters to a ``systemd-run`` binary that is
    actually present in the argv, and bwrap unconditionally strips
    ``DBUS_SESSION_BUS_ADDRESS`` from whatever reaches the jailed command
    itself regardless of what this adds to the outer ``Popen`` env (see
    ``_base_args``'s ``_GUI_HANDLE_ENV_VARS``).
    """
    if not jail_required():
        return env
    try:
        from tools.process_registry import systemd_user_bus_env
    except Exception:
        return env
    return systemd_user_bus_env(env)
