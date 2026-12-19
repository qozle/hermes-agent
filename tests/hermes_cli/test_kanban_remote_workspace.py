"""Tests for ssh-backend kanban remote workspaces (hermes_cli/kanban_remote_workspace.py).

A card whose ASSIGNEE PROFILE configures ``terminal.backend: ssh`` gets its scratch/worktree/dir
workspace materialized on that profile's remote host instead of the dispatcher's local filesystem.
Every remote operation is exercised here against a scripted fake transport
(:func:`hermes_cli.kanban_remote_workspace.set_ssh_runner`) -- no live ssh connection runs in this
suite -- plus the local-side wiring in ``kanban_db_workspace.py`` (resolve/cleanup dispatch to the
remote module for an ssh-backed assignee, local filesystem untouched) and
``gateway/session_kanban.py::_chdir_to_card_workspace`` (the ssh-aware chdir guard).
"""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_workspace as kbw
from hermes_cli import kanban_remote_workspace as krw

# ---------------------------------------------------------------------------
# Fake ssh transport
# ---------------------------------------------------------------------------


class FakeResult:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = ""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class ScriptedRunner:
    """Fake :func:`krw.set_ssh_runner` transport.

    Every remote command is recorded verbatim; a response for a specific command is registered
    by its exact argv (``runner.set("test", "-d", path, returncode=1)``); anything unregistered
    gets ``default_returncode`` (success) so routine ``mkdir -p`` / clone / fetch / worktree-add
    calls need no setup -- only existence/state checks a test cares about are scripted.
    """

    def __init__(self, default_returncode: int = 0):
        self.calls: list[str] = []
        self._responses: dict[tuple[str, ...], FakeResult] = {}
        self.default_returncode = default_returncode

    def set(self, *argv: str, returncode: int = 0, stdout: str = "", stderr: str = "") -> None:
        self._responses[tuple(argv)] = FakeResult(returncode, stdout, stderr)

    def __call__(self, config: krw.SshWorkspaceConfig, command: str, *, timeout: int) -> FakeResult:
        self.calls.append(command)
        argv = tuple(shlex.split(command))
        if argv in self._responses:
            return self._responses[argv]
        return FakeResult(returncode=self.default_returncode)


def _argv_calls(runner: ScriptedRunner) -> list[tuple[str, ...]]:
    return [tuple(shlex.split(c)) for c in runner.calls]


class RealGitRunner:
    """A :func:`krw.set_ssh_runner` replacement that executes each command through a local
    ``bash -c`` instead of a scripted fake -- for tests that must exercise git's own real
    behaviour (no network/ssh involved: every path used in these tests is a local temp dir)."""

    def __call__(self, config: krw.SshWorkspaceConfig, command: str, *, timeout: int):
        return subprocess.run(
            ["bash", "-c", command], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout, check=False,
        )


def _init_repo(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    _git("init", "-q", "-b", "main", cwd=str(path))
    _git("config", "user.email", "test@example.com", cwd=str(path))
    _git("config", "user.name", "Test", cwd=str(path))


@pytest.fixture(autouse=True)
def _reset_ssh_runner():
    """``_RUNNER`` is a module global -- never let one test's fake leak into the next."""
    yield
    krw.set_ssh_runner(None)


def _set_worktree_identity(runner: ScriptedRunner, target: str, repo_root: str) -> None:
    """Script the two calls :func:`krw.cleanup_remote_worktree` uses to identify *target* as a
    linked worktree of *repo_root* (exists, and ``git-common-dir`` resolves to its ``.git``)."""
    runner.set("test", "-d", target, returncode=0)
    runner.set(
        "git", "-C", target, "rev-parse", "--path-format=absolute", "--git-common-dir",
        returncode=0, stdout=f"{repo_root}/.git\n",
    )


def _git(*args: str, cwd: str) -> None:
    result = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=30, check=False,
    )
    assert result.returncode == 0, f"git {' '.join(args)} failed: {result.stderr}"


def _git_out(args: list[str], *, cwd: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=30, check=False,
    )
    assert result.returncode == 0, f"git {' '.join(args)} failed: {result.stderr}"
    return result.stdout.strip()


# ---------------------------------------------------------------------------
# ssh_backend_config_for_assignee
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake HOME/HERMES_HOME so ``profiles/`` never resolves to the live install."""
    launch = tmp_path / "fakehome" / ".hermes"
    (launch / "profiles").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome"))
    monkeypatch.setenv("HERMES_HOME", str(launch))
    return launch


def _write_profile(launch: Path, name: str, config_yaml: str) -> Path:
    profile_dir = launch / "profiles" / name
    profile_dir.mkdir(parents=True)
    (profile_dir / "config.yaml").write_text(config_yaml, encoding="utf-8")
    return profile_dir


def test_ssh_backend_config_for_assignee_reads_ssh_profile(fake_home: Path) -> None:
    _write_profile(
        fake_home, "sshprof",
        "terminal:\n  backend: ssh\n  ssh_host: test-remote-host.example\n  ssh_user: worker\n"
        "  ssh_port: 2222\n  ssh_key: /keys/id_worker\n  timeout: 45\n",
    )
    config = krw.ssh_backend_config_for_assignee("sshprof")
    assert config == krw.SshWorkspaceConfig(
        host="test-remote-host.example", user="worker", port=2222,
        key_path="/keys/id_worker", timeout=45,
    )


def test_ssh_backend_config_for_assignee_ssh_profile_defaults_port_and_key(fake_home: Path) -> None:
    _write_profile(
        fake_home, "sshdefaults",
        "terminal:\n  backend: ssh\n  ssh_host: test-remote-host.example\n  ssh_user: worker\n",
    )
    config = krw.ssh_backend_config_for_assignee("sshdefaults")
    assert config is not None
    assert config.port == 22
    assert config.key_path == ""
    # terminal.timeout is not itself ssh-specific config: it comes from the profile's merged
    # DEFAULT_CONFIG (``terminal.timeout: 180``), not krw's own fallback constant.
    assert config.timeout == 180
    assert config.target == "worker@test-remote-host.example"


def test_ssh_backend_config_for_assignee_unparseable_timeout_falls_back(fake_home: Path) -> None:
    """A ``terminal.timeout`` that fails ``int()`` (hand-edited config) falls back to the
    module's own default rather than raising."""
    _write_profile(
        fake_home, "sshbadtimeout",
        "terminal:\n  backend: ssh\n  ssh_host: test-remote-host.example\n  ssh_user: worker\n"
        "  timeout: not-a-number\n",
    )
    config = krw.ssh_backend_config_for_assignee("sshbadtimeout")
    assert config is not None
    assert config.timeout == krw._DEFAULT_REMOTE_TIMEOUT


def test_ssh_backend_config_for_assignee_local_profile_is_none(fake_home: Path) -> None:
    _write_profile(fake_home, "localprof", "terminal:\n  backend: local\n")
    assert krw.ssh_backend_config_for_assignee("localprof") is None


def test_ssh_backend_config_for_assignee_no_terminal_section_is_none(fake_home: Path) -> None:
    _write_profile(fake_home, "plainprof", "toolsets:\n  - kanban\n")
    assert krw.ssh_backend_config_for_assignee("plainprof") is None


def test_ssh_backend_config_for_assignee_ssh_without_host_or_user_is_none(fake_home: Path) -> None:
    _write_profile(fake_home, "halfssh", "terminal:\n  backend: ssh\n  ssh_host: only-a-host\n")
    assert krw.ssh_backend_config_for_assignee("halfssh") is None


def test_ssh_backend_config_for_assignee_missing_profile_never_raises(fake_home: Path) -> None:
    """A profile the dispatcher cannot resolve just behaves as local."""
    assert krw.ssh_backend_config_for_assignee("does-not-exist-anywhere") is None


def test_ssh_backend_config_for_assignee_empty_or_none_assignee(fake_home: Path) -> None:
    assert krw.ssh_backend_config_for_assignee(None) is None
    assert krw.ssh_backend_config_for_assignee("") is None


# ---------------------------------------------------------------------------
# _parse_repo_spec / repo_spec_for_task
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spec,expected", [
    ("qozle/hermes-agent", ("qozle", "hermes-agent")),
    ("https://github.com/qozle/hermes-agent", ("qozle", "hermes-agent")),
    ("https://github.com/qozle/hermes-agent.git", ("qozle", "hermes-agent")),
    ("https://github.com/qozle/hermes-agent/", ("qozle", "hermes-agent")),
    ("git@github.com:qozle/hermes-agent.git", ("qozle", "hermes-agent")),
])
def test_parse_repo_spec_recognized_forms(spec: str, expected: tuple[str, str]) -> None:
    assert krw._parse_repo_spec(spec) == expected


@pytest.mark.parametrize("spec", ["not a repo spec", "too/many/slashes/here", "", "onlyowner"])
def test_parse_repo_spec_unrecognized_forms_return_none(spec: str) -> None:
    assert krw._parse_repo_spec(spec) is None


def test_repo_spec_for_task_from_explicit_workspace_path() -> None:
    task = SimpleNamespace(id="t_1", workspace_path="acme/widgets")
    assert krw.repo_spec_for_task(task, board_default_workdir=None) == ("acme", "widgets")


def test_repo_spec_for_task_invalid_spec_raises() -> None:
    task = SimpleNamespace(id="t_1", workspace_path="not a repo spec")
    with pytest.raises(krw.RemoteWorkspaceError):
        krw.repo_spec_for_task(task, board_default_workdir=None)


def test_repo_spec_for_task_falls_back_to_board_default_workdir_origin(tmp_path: Path) -> None:
    repo = tmp_path / "project"
    repo.mkdir()
    _git("init", cwd=str(repo))
    _git("remote", "add", "origin", "https://github.com/acme/widgets.git", cwd=str(repo))
    task = SimpleNamespace(id="t_1", workspace_path=None)
    assert krw.repo_spec_for_task(task, board_default_workdir=str(repo)) == ("acme", "widgets")


def test_repo_spec_for_task_no_path_and_unresolvable_default_raises(tmp_path: Path) -> None:
    task = SimpleNamespace(id="t_1", workspace_path=None)
    with pytest.raises(krw.RemoteWorkspaceError):
        krw.repo_spec_for_task(task, board_default_workdir=None)
    not_a_repo = tmp_path / "not-a-repo"
    not_a_repo.mkdir()
    with pytest.raises(krw.RemoteWorkspaceError):
        krw.repo_spec_for_task(task, board_default_workdir=str(not_a_repo))


# ---------------------------------------------------------------------------
# resolve_remote_scratch / resolve_remote_dir
# ---------------------------------------------------------------------------


def test_resolve_remote_scratch_default_path_and_mkdir() -> None:
    runner = ScriptedRunner()
    krw.set_ssh_runner(runner)
    config = krw.SshWorkspaceConfig(host="h", user="u")
    path = krw.resolve_remote_scratch(config, "t_abc", None)
    assert path == f"{krw.REMOTE_SCRATCH_ROOT}/t_abc"
    assert ("mkdir", "-p", path) in _argv_calls(runner)


def test_resolve_remote_scratch_explicit_absolute_path() -> None:
    runner = ScriptedRunner()
    krw.set_ssh_runner(runner)
    config = krw.SshWorkspaceConfig(host="h", user="u")
    path = krw.resolve_remote_scratch(config, "t_abc", "/custom/scratch/dir")
    assert path == "/custom/scratch/dir"
    assert ("mkdir", "-p", "/custom/scratch/dir") in _argv_calls(runner)


def test_resolve_remote_scratch_relative_path_raises() -> None:
    config = krw.SshWorkspaceConfig(host="h", user="u")
    with pytest.raises(krw.RemoteWorkspaceError):
        krw.resolve_remote_scratch(config, "t_abc", "relative/dir")


def test_resolve_remote_dir_requires_workspace_path() -> None:
    config = krw.SshWorkspaceConfig(host="h", user="u")
    with pytest.raises(krw.RemoteWorkspaceError):
        krw.resolve_remote_dir(config, "t_abc", None)
    with pytest.raises(krw.RemoteWorkspaceError):
        krw.resolve_remote_dir(config, "t_abc", "relative/dir")


def test_resolve_remote_dir_absolute_path_ensures_dir() -> None:
    runner = ScriptedRunner()
    krw.set_ssh_runner(runner)
    config = krw.SshWorkspaceConfig(host="h", user="u")
    path = krw.resolve_remote_dir(config, "t_abc", "/abs/shared/dir")
    assert path == "/abs/shared/dir"
    assert ("mkdir", "-p", "/abs/shared/dir") in _argv_calls(runner)


# ---------------------------------------------------------------------------
# resolve_remote_worktree
# ---------------------------------------------------------------------------


def test_resolve_remote_worktree_clones_missing_repo_and_creates_new_branch() -> None:
    repo_root = f"{krw.REMOTE_REPOS_ROOT}/acme/widgets"
    target = f"{repo_root}/.worktrees/t_abc123"
    runner = ScriptedRunner()
    runner.set("test", "-e", f"{repo_root}/.git", returncode=1)  # repo not cloned yet
    runner.set("test", "-d", target, returncode=1)  # no existing worktree dir
    runner.set(
        "git", "-C", repo_root, "rev-parse", "--verify", "--quiet", "refs/heads/wt/t_abc123",
        returncode=1,  # branch does not exist yet
    )
    krw.set_ssh_runner(runner)
    config = krw.SshWorkspaceConfig(host="h", user="u")
    task = SimpleNamespace(id="t_abc123", workspace_path="acme/widgets", branch_name=None)

    result_target, branch = krw.resolve_remote_worktree(config, task)

    assert result_target == target
    assert branch == "wt/t_abc123"
    calls = _argv_calls(runner)
    assert ("git", "clone", "https://github.com/acme/widgets.git", repo_root) in calls
    assert ("git", "-C", repo_root, "worktree", "add", "-b", "wt/t_abc123", target, "HEAD") in calls
    assert not any(c[:3] == ("git", "-C", repo_root) and "fetch" in c for c in calls)


def test_resolve_remote_worktree_fetches_existing_repo_and_reuses_branch() -> None:
    repo_root = f"{krw.REMOTE_REPOS_ROOT}/acme/widgets"
    target = f"{repo_root}/.worktrees/t_abc456"
    runner = ScriptedRunner()
    runner.set("test", "-e", f"{repo_root}/.git", returncode=0)  # repo already cloned
    runner.set("test", "-d", target, returncode=1)
    runner.set(
        "git", "-C", repo_root, "rev-parse", "--verify", "--quiet", "refs/heads/wt/t_abc456",
        returncode=0,  # branch already exists
    )
    krw.set_ssh_runner(runner)
    config = krw.SshWorkspaceConfig(host="h", user="u")
    task = SimpleNamespace(id="t_abc456", workspace_path="acme/widgets", branch_name=None)

    result_target, branch = krw.resolve_remote_worktree(config, task)

    assert result_target == target
    assert branch == "wt/t_abc456"
    calls = _argv_calls(runner)
    assert ("git", "-C", repo_root, "fetch", "--all", "--prune") in calls
    assert ("git", "-C", repo_root, "worktree", "add", target, "wt/t_abc456") in calls
    assert not any(c[:2] == ("git", "clone") for c in calls)


def test_resolve_remote_worktree_reuses_existing_target_directory() -> None:
    """An existing worktree dir short-circuits: no fresh ``worktree add``."""
    repo_root = f"{krw.REMOTE_REPOS_ROOT}/acme/widgets"
    target = f"{repo_root}/.worktrees/t_abc789"
    runner = ScriptedRunner()
    runner.set("test", "-e", f"{repo_root}/.git", returncode=0)
    runner.set("test", "-d", target, returncode=0)  # already materialized
    krw.set_ssh_runner(runner)
    config = krw.SshWorkspaceConfig(host="h", user="u")
    task = SimpleNamespace(id="t_abc789", workspace_path="acme/widgets", branch_name="feature/custom")

    result_target, branch = krw.resolve_remote_worktree(config, task)

    assert result_target == target
    assert branch == "feature/custom"
    calls = _argv_calls(runner)
    assert not any("worktree" in c for c in calls)


def test_new_worktree_branches_from_the_fetched_remote_not_the_clone_time_head(tmp_path: Path) -> None:
    """A real repo: upstream moves between the first clone and a later card's worktree add.

    ``_ensure_remote_repo`` always re-``fetch``es an already-cloned repo, but a plain fetch never
    moves the managed clone's own local branch -- only its remote-tracking refs. A new worktree
    branched off local ``HEAD`` would therefore start every later card from the commit the repo
    had at clone time, however old. It must instead start from ``origin/HEAD`` (the remote
    default branch), which a fetch *does* move.
    """
    upstream = tmp_path / "upstream"
    _init_repo(upstream)
    (upstream / "f.txt").write_text("one\n")
    _git("add", ".", cwd=str(upstream))
    _git("commit", "-q", "-m", "one", cwd=str(upstream))
    one_sha = _git_out(["rev-parse", "HEAD"], cwd=str(upstream))

    config = krw.SshWorkspaceConfig(host="h", user="u")
    krw.set_ssh_runner(RealGitRunner())
    # _ensure_remote_repo always clones from the GitHub URL; redirect it to the local upstream by
    # cloning by hand first (same on-disk layout _ensure_remote_repo expects) and then relying on
    # its "already cloned -> fetch" branch for every call after this one.
    repo_root = tmp_path / "repos" / "acme" / "widgets"
    repo_root.parent.mkdir(parents=True, exist_ok=True)
    _git("clone", "-q", str(upstream), str(repo_root), cwd=str(tmp_path))
    _git("config", "user.email", "test@example.com", cwd=str(repo_root))
    _git("config", "user.name", "Test", cwd=str(repo_root))

    # Upstream moves AFTER the clone -- exactly the scenario a long-lived managed clone hits on
    # every card after the first.
    (upstream / "f.txt").write_text("two\n")
    _git("add", ".", cwd=str(upstream))
    _git("commit", "-q", "-m", "two", cwd=str(upstream))
    two_sha = _git_out(["rev-parse", "HEAD"], cwd=str(upstream))
    assert one_sha != two_sha

    target = repo_root / ".worktrees" / "t_new"
    # Exercise exactly what _ensure_remote_repo does for an already-cloned repo (fetch), then the
    # worktree-add logic under test, without reaching out to GitHub.
    krw._remote_git(config, str(repo_root), "fetch", "--all", "--prune")
    krw._ensure_remote_worktree(config, str(repo_root), str(target), "wt/t_new")

    worktree_head = _git_out(["rev-parse", "HEAD"], cwd=str(target))
    assert worktree_head == two_sha, "new worktree must start from the fetched upstream, not the stale clone-time HEAD"


# ---------------------------------------------------------------------------
# cleanup_remote_scratch
# ---------------------------------------------------------------------------


def test_cleanup_remote_scratch_removes_in_root_path() -> None:
    runner = ScriptedRunner()
    krw.set_ssh_runner(runner)
    config = krw.SshWorkspaceConfig(host="h", user="u")
    path = f"{krw.REMOTE_SCRATCH_ROOT}/t_abc"
    krw.cleanup_remote_scratch(config, path)
    assert ("rm", "-rf", path) in _argv_calls(runner)


@pytest.mark.parametrize("path", ["/etc/passwd", "/data/other-root/x", "/data/work/scratch-evil/x"])
def test_cleanup_remote_scratch_refuses_outside_root(path: str) -> None:
    runner = ScriptedRunner()
    krw.set_ssh_runner(runner)
    config = krw.SshWorkspaceConfig(host="h", user="u")
    krw.cleanup_remote_scratch(config, path)
    assert not any(c[:2] == ("rm", "-rf") for c in _argv_calls(runner))


def test_cleanup_remote_scratch_refuses_the_root_itself() -> None:
    runner = ScriptedRunner()
    krw.set_ssh_runner(runner)
    config = krw.SshWorkspaceConfig(host="h", user="u")
    krw.cleanup_remote_scratch(config, krw.REMOTE_SCRATCH_ROOT)
    assert not any(c[:2] == ("rm", "-rf") for c in _argv_calls(runner))


# ---------------------------------------------------------------------------
# cleanup_remote_worktree
# ---------------------------------------------------------------------------


def test_cleanup_remote_worktree_missing_target_is_noop() -> None:
    runner = ScriptedRunner()
    krw.set_ssh_runner(runner)
    config = krw.SshWorkspaceConfig(host="h", user="u")
    target = f"{krw.REMOTE_REPOS_ROOT}/acme/widgets/.worktrees/t_x"
    runner.set("test", "-d", target, returncode=1)
    krw.cleanup_remote_worktree(config, "t_x", target, None)
    assert "remove" not in " ".join(runner.calls)


def test_cleanup_remote_worktree_not_a_worktree_is_noop() -> None:
    """``git-common-dir`` failing means *target* is not a git worktree -- never guess."""
    runner = ScriptedRunner()
    krw.set_ssh_runner(runner)
    config = krw.SshWorkspaceConfig(host="h", user="u")
    target = f"{krw.REMOTE_REPOS_ROOT}/acme/widgets/.worktrees/t_x"
    runner.set("test", "-d", target, returncode=0)
    runner.set(
        "git", "-C", target, "rev-parse", "--path-format=absolute", "--git-common-dir",
        returncode=1,
    )
    krw.cleanup_remote_worktree(config, "t_x", target, None)
    assert "remove" not in " ".join(runner.calls)


def test_cleanup_remote_worktree_common_dir_not_git_is_noop() -> None:
    runner = ScriptedRunner()
    krw.set_ssh_runner(runner)
    config = krw.SshWorkspaceConfig(host="h", user="u")
    target = f"{krw.REMOTE_REPOS_ROOT}/acme/widgets/.worktrees/t_x"
    runner.set("test", "-d", target, returncode=0)
    runner.set(
        "git", "-C", target, "rev-parse", "--path-format=absolute", "--git-common-dir",
        returncode=0, stdout="/some/odd/path\n",
    )
    krw.cleanup_remote_worktree(config, "t_x", target, None)
    assert "remove" not in " ".join(runner.calls)


def test_cleanup_remote_worktree_main_checkout_never_removed() -> None:
    runner = ScriptedRunner()
    krw.set_ssh_runner(runner)
    config = krw.SshWorkspaceConfig(host="h", user="u")
    repo_root = f"{krw.REMOTE_REPOS_ROOT}/acme/widgets"
    target = repo_root  # the main checkout IS the repo root
    _set_worktree_identity(runner, target, repo_root)
    krw.cleanup_remote_worktree(config, "t_x", target, None)
    assert "remove" not in " ".join(runner.calls)


def test_cleanup_remote_worktree_dirty_preserved() -> None:
    runner = ScriptedRunner()
    krw.set_ssh_runner(runner)
    config = krw.SshWorkspaceConfig(host="h", user="u")
    repo_root = f"{krw.REMOTE_REPOS_ROOT}/acme/widgets"
    target = f"{repo_root}/.worktrees/t_x"
    _set_worktree_identity(runner, target, repo_root)
    runner.set("git", "-C", target, "status", "--porcelain", returncode=0, stdout=" M file.py\n")
    krw.cleanup_remote_worktree(config, "t_x", target, None)
    assert "remove" not in " ".join(runner.calls)


def test_cleanup_remote_worktree_never_pushed_anywhere_preserved() -> None:
    runner = ScriptedRunner()
    krw.set_ssh_runner(runner)
    config = krw.SshWorkspaceConfig(host="h", user="u")
    repo_root = f"{krw.REMOTE_REPOS_ROOT}/acme/widgets"
    target = f"{repo_root}/.worktrees/t_x"
    _set_worktree_identity(runner, target, repo_root)
    runner.set("git", "-C", target, "status", "--porcelain", returncode=0, stdout="")
    runner.set(
        "git", "-C", target, "for-each-ref", "--format=%(refname)", "refs/remotes",
        returncode=0, stdout="",  # no remote-tracking refs at all -- nothing to compare against
    )
    krw.cleanup_remote_worktree(config, "t_x", target, None)
    assert "remove" not in " ".join(runner.calls)


def test_cleanup_remote_worktree_unpushed_commits_preserved() -> None:
    runner = ScriptedRunner()
    krw.set_ssh_runner(runner)
    config = krw.SshWorkspaceConfig(host="h", user="u")
    repo_root = f"{krw.REMOTE_REPOS_ROOT}/acme/widgets"
    target = f"{repo_root}/.worktrees/t_x"
    _set_worktree_identity(runner, target, repo_root)
    runner.set("git", "-C", target, "status", "--porcelain", returncode=0, stdout="")
    runner.set(
        "git", "-C", target, "for-each-ref", "--format=%(refname)", "refs/remotes",
        returncode=0, stdout="refs/remotes/origin/main\n",
    )
    runner.set(
        "git", "-C", target, "log", "--oneline", "HEAD", "--not", "--remotes",
        returncode=0, stdout="abc1234 local work not yet pushed\n",
    )
    krw.cleanup_remote_worktree(config, "t_x", target, None)
    assert "remove" not in " ".join(runner.calls)


def test_remote_worktree_has_unpushed_commits_exercises_real_git(tmp_path: Path) -> None:
    """Real temp repo, not a scripted fake: proves git's own behaviour for the exact command
    the guard runs, rather than a fake that happens to agree with whatever argv the code sends.

    ``git log --oneline --not --remotes`` (no positive revision) lists NOTHING, pushed or not --
    the guard must pass ``HEAD`` explicitly, or an unpushed commit is invisible and gets deleted.
    """
    origin = tmp_path / "origin"
    _init_repo(origin)
    (origin / "f.txt").write_text("one\n")
    _git("add", ".", cwd=str(origin))
    _git("commit", "-q", "-m", "one", cwd=str(origin))

    clone = tmp_path / "clone"
    _git("clone", "-q", str(origin), str(clone), cwd=str(tmp_path))
    _git("config", "user.email", "test@example.com", cwd=str(clone))
    _git("config", "user.name", "Test", cwd=str(clone))

    config = krw.SshWorkspaceConfig(host="h", user="u")
    krw.set_ssh_runner(RealGitRunner())

    # Clean and fully pushed: nothing unpushed.
    assert krw._remote_worktree_has_unpushed_commits(config, str(clone)) is False

    # One local commit never pushed anywhere.
    (clone / "local.txt").write_text("local work\n")
    _git("add", ".", cwd=str(clone))
    _git("commit", "-q", "-m", "local unpushed", cwd=str(clone))
    assert krw._remote_worktree_has_unpushed_commits(config, str(clone)) is True


def test_cleanup_remote_worktree_clean_and_pushed_removes_and_deletes_auto_branch() -> None:
    runner = ScriptedRunner()
    krw.set_ssh_runner(runner)
    config = krw.SshWorkspaceConfig(host="h", user="u")
    repo_root = f"{krw.REMOTE_REPOS_ROOT}/acme/widgets"
    target = f"{repo_root}/.worktrees/t_x"
    _set_worktree_identity(runner, target, repo_root)
    runner.set("git", "-C", target, "status", "--porcelain", returncode=0, stdout="")
    runner.set(
        "git", "-C", target, "for-each-ref", "--format=%(refname)", "refs/remotes",
        returncode=0, stdout="refs/remotes/origin/main\n",
    )
    runner.set("git", "-C", target, "log", "--oneline", "HEAD", "--not", "--remotes", returncode=0, stdout="")
    krw.cleanup_remote_worktree(config, "t_x", target, None)
    calls = _argv_calls(runner)
    assert ("git", "-C", repo_root, "worktree", "remove", target) in calls
    assert ("git", "-C", repo_root, "branch", "-D", "wt/t_x") in calls


def test_cleanup_remote_worktree_custom_branch_survives() -> None:
    runner = ScriptedRunner()
    krw.set_ssh_runner(runner)
    config = krw.SshWorkspaceConfig(host="h", user="u")
    repo_root = f"{krw.REMOTE_REPOS_ROOT}/acme/widgets"
    target = f"{repo_root}/.worktrees/t_x"
    _set_worktree_identity(runner, target, repo_root)
    runner.set("git", "-C", target, "status", "--porcelain", returncode=0, stdout="")
    runner.set(
        "git", "-C", target, "for-each-ref", "--format=%(refname)", "refs/remotes",
        returncode=0, stdout="refs/remotes/origin/main\n",
    )
    runner.set("git", "-C", target, "log", "--oneline", "HEAD", "--not", "--remotes", returncode=0, stdout="")
    krw.cleanup_remote_worktree(config, "t_x", target, "feature/custom")
    calls = _argv_calls(runner)
    assert ("git", "-C", repo_root, "worktree", "remove", target) in calls
    assert not any(c[:4] == ("git", "-C", repo_root, "branch") for c in calls)


# ---------------------------------------------------------------------------
# End-to-end: kanban_db_workspace.resolve_workspace / _cleanup_workspace
# ---------------------------------------------------------------------------


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _patch_ssh_assignee(
    monkeypatch: pytest.MonkeyPatch, assignee_name: str, config: krw.SshWorkspaceConfig,
) -> None:
    """Monkeypatch the remote module's assignee resolver directly (per the card body's
    suggested seam), decoupling these tests from the profile-scope plumbing already covered
    by the ``ssh_backend_config_for_assignee`` tests above."""
    def fake(name):
        return config if name == assignee_name else None
    monkeypatch.setattr(kbw._krw, "ssh_backend_config_for_assignee", fake)


def test_resolve_workspace_scratch_ssh_backend_creates_no_local_dir(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = krw.SshWorkspaceConfig(host="h", user="u")
    _patch_ssh_assignee(monkeypatch, "sshworker", config)
    runner = ScriptedRunner()
    krw.set_ssh_runner(runner)
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="ssh scratch", assignee="sshworker")
        task = kb.get_task(conn, tid)
        resolved = kbw.resolve_workspace(task)
    assert str(resolved) == f"{krw.REMOTE_SCRATCH_ROOT}/{tid}"
    assert not resolved.exists()  # nothing created on THIS filesystem
    assert ("mkdir", "-p", str(resolved)) in _argv_calls(runner)


def test_resolve_workspace_worktree_ssh_backend_creates_no_local_dir(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = krw.SshWorkspaceConfig(host="h", user="u")
    _patch_ssh_assignee(monkeypatch, "sshworker", config)
    repo_root = f"{krw.REMOTE_REPOS_ROOT}/acme/widgets"
    runner = ScriptedRunner()
    runner.set("test", "-e", f"{repo_root}/.git", returncode=1)
    krw.set_ssh_runner(runner)
    with kbc.connect_closing() as conn:
        tid = kb.create_task(
            conn, title="ssh worktree", assignee="sshworker",
            workspace_kind="worktree", workspace_path="acme/widgets",
        )
        task = kb.get_task(conn, tid)
        resolved = kbw.resolve_workspace(task)
    expected = f"{repo_root}/.worktrees/{tid}"
    assert str(resolved) == expected
    assert not resolved.exists()
    calls = _argv_calls(runner)
    assert ("git", "clone", "https://github.com/acme/widgets.git", repo_root) in calls


def test_cleanup_workspace_ssh_scratch_calls_remote_cleanup_not_local(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = krw.SshWorkspaceConfig(host="h", user="u")
    _patch_ssh_assignee(monkeypatch, "sshworker", config)
    runner = ScriptedRunner()
    krw.set_ssh_runner(runner)
    remote_path = f"{krw.REMOTE_SCRATCH_ROOT}/t_fake_remote"
    rmtree_calls: list = []
    monkeypatch.setattr(kbw.shutil, "rmtree", lambda *a, **k: rmtree_calls.append((a, k)))
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="ssh scratch cleanup", assignee="sshworker")
        kbw.set_workspace_path(conn, tid, remote_path)
        kbw._cleanup_workspace(conn, tid)
    assert rmtree_calls == []
    assert ("rm", "-rf", remote_path) in _argv_calls(runner)


def test_cleanup_workspace_ssh_worktree_calls_remote_cleanup_not_local(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = krw.SshWorkspaceConfig(host="h", user="u")
    _patch_ssh_assignee(monkeypatch, "sshworker", config)
    with kbc.connect_closing() as conn:
        tid = kb.create_task(
            conn, title="ssh worktree cleanup", assignee="sshworker",
            workspace_kind="worktree", workspace_path="acme/widgets",
        )
    repo_root = f"{krw.REMOTE_REPOS_ROOT}/acme/widgets"
    target = f"{repo_root}/.worktrees/{tid}"
    runner = ScriptedRunner()
    _set_worktree_identity(runner, target, repo_root)
    runner.set("git", "-C", target, "status", "--porcelain", returncode=0, stdout="")
    runner.set(
        "git", "-C", target, "for-each-ref", "--format=%(refname)", "refs/remotes",
        returncode=0, stdout="refs/remotes/origin/main\n",
    )
    runner.set("git", "-C", target, "log", "--oneline", "HEAD", "--not", "--remotes", returncode=0, stdout="")
    krw.set_ssh_runner(runner)
    local_remove_calls: list = []
    monkeypatch.setattr(kbw, "_cleanup_worktree_workspace", lambda *a, **k: local_remove_calls.append((a, k)))
    with kbc.connect_closing() as conn:
        kbw.set_workspace_path(conn, tid, target)
        kbw._cleanup_workspace(conn, tid)
    assert local_remove_calls == []
    calls = _argv_calls(runner)
    assert ("git", "-C", repo_root, "worktree", "remove", target) in calls
    assert ("git", "-C", repo_root, "branch", "-D", f"wt/{tid}") in calls


def test_cleanup_workspace_ssh_defers_when_sibling_task_still_running(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_defer_shared_workspace_cleanup`` / ``_workspace_in_use_by_other`` are pure DB +
    lexical ``Path(...).resolve(strict=False)`` checks, so they must behave correctly for a
    REMOTE path string even though that path does not exist on this host."""
    config = krw.SshWorkspaceConfig(host="h", user="u")
    _patch_ssh_assignee(monkeypatch, "sshworker", config)
    shared_path = f"{krw.REMOTE_SCRATCH_ROOT}/shared-sibling-dir"
    runner = ScriptedRunner()
    krw.set_ssh_runner(runner)
    with kbc.connect_closing() as conn:
        finishing = kb.create_task(conn, title="finishing task", assignee="sshworker")
        kbw.set_workspace_path(conn, finishing, shared_path)
        sibling = kb.create_task(conn, title="still running sibling", assignee="sshworker")
        kbw.set_workspace_path(conn, sibling, shared_path)
        assert kb.claim_task(conn, sibling, claimer="worker") is not None
        assert kb.get_task(conn, sibling).status == "running"

        kbw._cleanup_workspace(conn, finishing)

        events = conn.execute(
            "SELECT kind FROM task_events WHERE task_id = ?", (finishing,),
        ).fetchall()
    assert not any(c[:2] == ("rm", "-rf") for c in _argv_calls(runner))
    assert any(row["kind"] == "workspace_cleanup_deferred_shared" for row in events)


# ---------------------------------------------------------------------------
# gateway/session_kanban.py::_chdir_to_card_workspace
# ---------------------------------------------------------------------------


def test_chdir_to_card_workspace_local_backend_chdirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gateway import session_kanban

    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text("terminal:\n  backend: local\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    workspace = tmp_path / "ws"
    workspace.mkdir()
    cwd_before = Path.cwd()
    try:
        session_kanban._chdir_to_card_workspace(str(workspace))
        assert Path.cwd().resolve() == workspace.resolve()
    finally:
        os.chdir(cwd_before)


def test_chdir_to_card_workspace_ssh_backend_skips_chdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gateway import session_kanban

    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(
        "terminal:\n  backend: ssh\n  ssh_host: h\n  ssh_user: u\n", encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    cwd_before = Path.cwd()
    nonexistent_remote_path = "/data/work/scratch/t_doesnotexist_on_this_host"
    # Must not raise FileNotFoundError, and must not chdir anywhere.
    session_kanban._chdir_to_card_workspace(nonexistent_remote_path)
    assert Path.cwd() == cwd_before


def test_chdir_to_card_workspace_config_read_failure_falls_back_to_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gateway import session_kanban
    import hermes_cli.config as cli_config

    def boom():
        raise RuntimeError("config unreadable")

    monkeypatch.setattr(cli_config, "load_config", boom)
    workspace = tmp_path / "ws2"
    workspace.mkdir()
    cwd_before = Path.cwd()
    try:
        session_kanban._chdir_to_card_workspace(str(workspace))
        assert Path.cwd().resolve() == workspace.resolve()
    finally:
        os.chdir(cwd_before)
