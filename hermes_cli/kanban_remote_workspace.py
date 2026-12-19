"""SSH-remote workspace management for kanban dispatch.

A card whose ASSIGNEE PROFILE configures ``terminal.backend: ssh`` gets its scratch/worktree/dir
workspace made on that profile's configured remote host (``ssh_host``/``ssh_user``/``ssh_key``),
not on the dispatcher's local filesystem -- so every one of its commands and files live on the
host the work is meant to run on, taking repo-card load off the dispatcher host. Profiles without
the ssh backend are untouched. ``hermes_cli/kanban_db_workspace.py``'s ``resolve_workspace`` /
``_resolve_worktree_workspace`` / ``_cleanup_workspace`` / ``_try_cleanup_parent_workspaces`` are
the entry points that check :func:`ssh_backend_config_for_assignee` and call into this module
instead of touching the local filesystem.

Repo cards clone once per repo at ``REMOTE_REPOS_ROOT/<owner>/<name>`` on the remote host (clone
if missing, ``git fetch`` on every card) and ``git worktree add`` a card-specific checkout under
it; scratch cards get a plain directory under ``REMOTE_SCRATCH_ROOT``. Cleanup mirrors
``kanban_db_workspace.py``'s local rules (dirty/unpushed worktrees and shared-branch children are
preserved; only paths under the managed scratch root are ever ``rm -rf``'d) but runs every check
and removal over the same ssh connection instead of the local filesystem.

Every remote command goes through the module-level ``_RUNNER`` seam (:func:`set_ssh_runner`), so
tests exercise the full resolve/cleanup logic against a fake transport -- no live ssh connection
in the suite.
"""

from __future__ import annotations

import logging
import posixpath
import re
import shlex
import subprocess
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

# Fixed layout on the remote host -- not a second config surface: every worker profile pointed
# at the same host agrees on where a repo/scratch dir lives.
REMOTE_REPOS_ROOT = "/data/work/repos"
REMOTE_SCRATCH_ROOT = "/data/work/scratch"

_DEFAULT_REMOTE_TIMEOUT = 60
_CLONE_FETCH_TIMEOUT = 300


class RemoteWorkspaceError(RuntimeError):
    """A remote ssh workspace operation (connect, clone, worktree, cleanup) failed."""


@dataclass(frozen=True)
class SshWorkspaceConfig:
    """The ssh-backend fields of one profile's ``terminal:`` config."""

    host: str
    user: str
    port: int = 22
    key_path: str = ""
    timeout: int = _DEFAULT_REMOTE_TIMEOUT

    @property
    def target(self) -> str:
        return f"{self.user}@{self.host}"


def _default_runner(config: SshWorkspaceConfig, command: str, *, timeout: int):
    """Real transport: a one-shot ``ssh user@host '<command>'``. Replaced in tests via
    :func:`set_ssh_runner` -- no live ssh connection runs in the suite."""
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
           "-o", "ConnectTimeout=10"]
    if config.port and config.port != 22:
        cmd += ["-p", str(config.port)]
    if config.key_path:
        cmd += ["-i", config.key_path]
    cmd.append(config.target)
    cmd.append(command)
    return subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, check=False, stdin=subprocess.DEVNULL,
    )


_RUNNER = _default_runner


def set_ssh_runner(fn) -> None:
    """Test seam: replace the callable that executes one remote command.

    *fn* takes ``(config, command, *, timeout)`` and returns an object with
    ``.returncode`` / ``.stdout`` / ``.stderr`` (a ``subprocess.CompletedProcess`` or a fake).
    Pass ``None`` to restore the real ssh transport.
    """
    global _RUNNER
    _RUNNER = fn or _default_runner


def _run(config: SshWorkspaceConfig, command: str, *, timeout: Optional[int] = None):
    return _RUNNER(config, command, timeout=timeout or config.timeout)


def run_remote(config: SshWorkspaceConfig, command: str, *, timeout: Optional[int] = None) -> str:
    """Run *command* on the configured remote host; return stdout, raising on a nonzero exit."""
    result = _run(config, command, timeout=timeout)
    if result.returncode != 0:
        raise RemoteWorkspaceError(
            f"remote command failed (rc={result.returncode}) on {config.target}: "
            f"{(result.stderr or result.stdout or '').strip()}"
        )
    return result.stdout or ""


def remote_path_exists(config: SshWorkspaceConfig, path: str, *, kind_flag: str = "-e") -> bool:
    result = _run(config, f"test {kind_flag} {shlex.quote(path)}", timeout=config.timeout)
    return result.returncode == 0


def ensure_remote_dir(config: SshWorkspaceConfig, path: str) -> None:
    run_remote(config, f"mkdir -p {shlex.quote(path)}")


# ---------------------------------------------------------------------------
# Profile config resolution
# ---------------------------------------------------------------------------

def ssh_backend_config_for_assignee(assignee: Optional[str]) -> Optional[SshWorkspaceConfig]:
    """The assignee profile's ssh remote-workspace config, or ``None`` when that profile uses
    the local backend (or does not exist / cannot be read -- never raises, so a profile the
    dispatcher cannot resolve just behaves as local, exactly as it does today)."""
    if not assignee:
        return None
    try:
        from hermes_cli.profiles import normalize_profile_name, resolve_profile_env
        profile_home = resolve_profile_env(normalize_profile_name(assignee))
    except Exception:
        return None
    try:
        from hermes_cli.config import load_config
        from hermes_cli.kanban_db_dispatch import _worker_profile_scope
        with _worker_profile_scope(profile_home):
            cfg = load_config()
    except Exception:
        logger.debug(
            "kanban remote workspace: could not read config for profile %r", assignee, exc_info=True,
        )
        return None
    terminal = cfg.get("terminal") if isinstance(cfg, dict) else None
    if not isinstance(terminal, dict) or str(terminal.get("backend") or "").strip().lower() != "ssh":
        return None
    host = str(terminal.get("ssh_host") or "").strip()
    user = str(terminal.get("ssh_user") or "").strip()
    if not host or not user:
        return None
    try:
        port = int(terminal.get("ssh_port") or 22)
    except (TypeError, ValueError):
        port = 22
    try:
        timeout = int(terminal.get("timeout") or _DEFAULT_REMOTE_TIMEOUT)
    except (TypeError, ValueError):
        timeout = _DEFAULT_REMOTE_TIMEOUT
    return SshWorkspaceConfig(
        host=host, user=user, port=port,
        key_path=str(terminal.get("ssh_key") or "").strip(), timeout=timeout,
    )


# ---------------------------------------------------------------------------
# Repo identity parsing
# ---------------------------------------------------------------------------

_OWNER_NAME_RE = re.compile(r"^[\w.\-]+/[\w.\-]+$")
_GITHUB_HTTPS_RE = re.compile(r"^https://github\.com/(?P<owner>[\w.\-]+)/(?P<name>[\w.\-]+?)(?:\.git)?/?$")
_GITHUB_SSH_RE = re.compile(r"^git@github\.com:(?P<owner>[\w.\-]+)/(?P<name>[\w.\-]+?)(?:\.git)?$")


def _parse_repo_spec(spec: str) -> Optional[tuple[str, str]]:
    spec = spec.strip()
    m = _GITHUB_HTTPS_RE.match(spec)
    if m:
        return m.group("owner"), m.group("name")
    m = _GITHUB_SSH_RE.match(spec)
    if m:
        return m.group("owner"), m.group("name")
    if spec.count("/") == 1 and _OWNER_NAME_RE.match(spec):
        owner, name = spec.split("/", 1)
        return owner, name
    return None


def _repo_spec_from_local_remote(local_repo_path: str) -> Optional[tuple[str, str]]:
    """Best-effort ``owner/name`` read from a LOCAL git checkout's ``origin`` remote (the board's
    ``default_workdir`` anchor), for a worktree card with no explicit ``workspace_path``."""
    try:
        result = subprocess.run(
            ["git", "-C", local_repo_path, "remote", "get-url", "origin"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return _parse_repo_spec(result.stdout.strip())


def repo_spec_for_task(task, board_default_workdir: Optional[str]) -> tuple[str, str]:
    """``(owner, name)`` for an ssh-backed worktree task: the task's own ``workspace_path`` when
    it names a repo, else the board's ``default_workdir`` checkout's ``origin`` remote."""
    raw = (task.workspace_path or "").strip()
    if raw:
        parsed = _parse_repo_spec(raw)
        if parsed is None:
            raise RemoteWorkspaceError(
                f"task {task.id} has workspace_path {raw!r}, which is not a recognized repo spec "
                "for an ssh-backed worktree card -- use 'owner/name' or a GitHub URL "
                "(https://github.com/owner/name or git@github.com:owner/name.git)"
            )
        return parsed
    if board_default_workdir:
        parsed = _repo_spec_from_local_remote(board_default_workdir)
        if parsed is not None:
            return parsed
    raise RemoteWorkspaceError(
        f"task {task.id} has workspace_kind=worktree on an ssh-backed profile but no "
        "workspace_path, and the board's default_workdir does not resolve to a GitHub "
        "'owner/name' -- create it with --workspace worktree:<owner>/<name>"
    )


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------

def resolve_remote_scratch(config: SshWorkspaceConfig, task_id: str, workspace_path: Optional[str]) -> str:
    raw = (workspace_path or "").strip()
    if raw:
        if not posixpath.isabs(raw):
            raise RemoteWorkspaceError(
                f"task {task_id} has non-absolute workspace_path {raw!r}; workspace paths must be absolute"
            )
        path = raw
    else:
        path = posixpath.join(REMOTE_SCRATCH_ROOT, task_id)
    ensure_remote_dir(config, path)
    return path


def resolve_remote_dir(config: SshWorkspaceConfig, task_id: str, workspace_path: Optional[str]) -> str:
    raw = (workspace_path or "").strip()
    if not raw:
        raise RemoteWorkspaceError(f"task {task_id} has workspace_kind=dir but no workspace_path")
    if not posixpath.isabs(raw):
        raise RemoteWorkspaceError(
            f"task {task_id} has non-absolute workspace_path {raw!r}; use an absolute path"
        )
    ensure_remote_dir(config, raw)
    return raw


def _remote_git(config: SshWorkspaceConfig, repo_root: str, *args: str, timeout: Optional[int] = None):
    command = f"git -C {shlex.quote(repo_root)} " + " ".join(shlex.quote(a) for a in args)
    return _run(config, command, timeout=timeout)


def _ensure_remote_repo(config: SshWorkspaceConfig, owner: str, name: str) -> str:
    repo_root = posixpath.join(REMOTE_REPOS_ROOT, owner, name)
    ensure_remote_dir(config, posixpath.join(REMOTE_REPOS_ROOT, owner))
    if remote_path_exists(config, posixpath.join(repo_root, ".git")):
        result = _remote_git(config, repo_root, "fetch", "--all", "--prune", timeout=_CLONE_FETCH_TIMEOUT)
        if result.returncode != 0:
            raise RemoteWorkspaceError(
                f"remote git fetch failed for {owner}/{name} on {config.target}: "
                f"{(result.stderr or result.stdout or '').strip()}"
            )
    else:
        url = f"https://github.com/{owner}/{name}.git"
        result = _run(config, f"git clone {shlex.quote(url)} {shlex.quote(repo_root)}", timeout=_CLONE_FETCH_TIMEOUT)
        if result.returncode != 0:
            raise RemoteWorkspaceError(
                f"remote git clone failed for {owner}/{name} on {config.target}: "
                f"{(result.stderr or result.stdout or '').strip()}"
            )
    return repo_root


def _remote_default_branch_ref(config: SshWorkspaceConfig, repo_root: str) -> str:
    """The remote's default branch after the clone/fetch in :func:`_ensure_remote_repo`.

    ``origin/HEAD`` tracks it: a plain ``fetch`` never repoints the symbolic ref itself, but it
    does move the commit that ref *resolves to*, so it reflects the latest upstream state right
    after a fetch even on a repo that was cloned long ago. Falls back to local ``HEAD`` exactly
    as ``hermes_cli/worktree_ops.py``'s own base-ref resolution does when there is nothing to ask
    (no remote, or ``origin/HEAD`` was never set).
    """
    result = _remote_git(config, repo_root, "rev-parse", "--verify", "--quiet", "origin/HEAD")
    if result.returncode == 0 and (result.stdout or "").strip():
        return "origin/HEAD"
    return "HEAD"


def _ensure_remote_worktree(config: SshWorkspaceConfig, repo_root: str, target: str, branch: str) -> None:
    exists = _remote_git(config, repo_root, "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}")
    if exists.returncode == 0:
        result = _remote_git(config, repo_root, "worktree", "add", target, branch)
    else:
        base_ref = _remote_default_branch_ref(config, repo_root)
        result = _remote_git(config, repo_root, "worktree", "add", "-b", branch, target, base_ref)
    if result.returncode != 0:
        raise RemoteWorkspaceError(
            f"remote git worktree add failed for {target} on branch {branch} ({config.target}): "
            f"{(result.stderr or result.stdout or '').strip()}"
        )


def resolve_remote_worktree(
    config: SshWorkspaceConfig, task, *, board_default_workdir: Optional[str] = None,
) -> tuple[str, str]:
    """Materialize the remote ``<repo>/.worktrees/<task-id>`` worktree; returns ``(path, branch)``."""
    owner, name = repo_spec_for_task(task, board_default_workdir)
    repo_root = _ensure_remote_repo(config, owner, name)
    branch = (task.branch_name or "").strip() or f"wt/{task.id}"
    target = posixpath.join(repo_root, ".worktrees", task.id)
    if remote_path_exists(config, target, kind_flag="-d"):
        return target, branch
    _ensure_remote_worktree(config, repo_root, target, branch)
    return target, branch


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------

def is_managed_remote_scratch_path(path: str) -> bool:
    """Lexical containment only: a remote path has no local symlinks to resolve against."""
    norm = posixpath.normpath(path)
    root = posixpath.normpath(REMOTE_SCRATCH_ROOT)
    return norm != root and (norm == root or norm.startswith(root + "/"))


def cleanup_remote_scratch(config: SshWorkspaceConfig, path: str) -> None:
    if not is_managed_remote_scratch_path(path):
        logger.warning(
            "Refusing to remove out-of-scratch remote workspace %s on %s (outside %s)",
            path, config.target, REMOTE_SCRATCH_ROOT,
        )
        return
    result = _run(config, f"rm -rf {shlex.quote(path)}")
    if result.returncode != 0:
        logger.warning(
            "remote rm -rf failed for %s on %s: %s",
            path, config.target, (result.stderr or result.stdout or "").strip(),
        )


def _remote_worktree_is_dirty(config: SshWorkspaceConfig, target: str) -> bool:
    result = _remote_git(config, target, "status", "--porcelain")
    if result.returncode != 0:
        return True  # fail safe toward preserving
    return bool((result.stdout or "").strip())


def _remote_worktree_has_unpushed_commits(config: SshWorkspaceConfig, target: str) -> bool:
    remotes = _remote_git(config, target, "for-each-ref", "--format=%(refname)", "refs/remotes")
    if remotes.returncode != 0:
        return True
    if not (remotes.stdout or "").strip():
        return True  # never pushed anywhere -- nothing to compare against, preserve
    unpushed = _remote_git(config, target, "log", "--oneline", "HEAD", "--not", "--remotes")
    if unpushed.returncode != 0:
        return True
    return bool((unpushed.stdout or "").strip())


def cleanup_remote_worktree(
    config: SshWorkspaceConfig, task_id: str, target: str, branch_name: Optional[str],
) -> None:
    """Remove a finished task's linked remote worktree when it holds no work. Mirrors
    ``kanban_db_workspace._cleanup_worktree_workspace``'s safety rules, checked over ssh."""
    if not remote_path_exists(config, target, kind_flag="-d"):
        return
    common = _remote_git(config, target, "rev-parse", "--path-format=absolute", "--git-common-dir")
    if common.returncode != 0:
        return  # not a git worktree at all -- never guess
    lines = (common.stdout or "").strip().splitlines()
    common_dir = lines[-1].strip() if lines else ""
    if not common_dir or posixpath.basename(common_dir) != ".git":
        return
    repo_root = posixpath.dirname(common_dir)
    if posixpath.normpath(target) == posixpath.normpath(repo_root):
        return  # never remove the main checkout
    if _remote_worktree_is_dirty(config, target) or _remote_worktree_has_unpushed_commits(config, target):
        logger.info(
            "Preserving remote worktree for task %s: dirty or unpushed work at %s (%s)",
            task_id, target, config.target,
        )
        return
    result = _remote_git(config, repo_root, "worktree", "remove", target)
    if result.returncode != 0:
        logger.warning(
            "remote git worktree remove failed for task %s at %s (%s): %s",
            task_id, target, config.target, (result.stderr or result.stdout or "").strip(),
        )
        return
    branch = (branch_name or "").strip() or f"wt/{task_id}"
    if branch.startswith("wt/"):
        _remote_git(config, repo_root, "branch", "-D", branch)
