"""Tests for the dispatcher-owned worker subprocess jail (tools/worker_jail.py).

Three layers:
  - argv-construction unit tests: no real bwrap needed, run everywhere.
  - a live probe through the real spawn path (build_jail_argv / wrap_worker_subprocess_argv,
    and the three real call sites: LocalEnvironment._run_bash, ProcessRegistry._scope_argv,
    code_kernel._spawn), skipped when bwrap or unprivileged user namespaces are not usable.
  - escape-vector regression tests (systemd-run --user, a tmux socket under /tmp, the
    docker socket, the PTY controlling terminal) proving the specific holes a round-1
    review found are actually closed, not just that the allow-list write tests pass.
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from tools import worker_jail as wj

_REPO_ROOT = str(Path(__file__).resolve().parents[2])


# --- gating ---

def test_not_jailed_outside_worker_process(monkeypatch):
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    assert wj.is_dispatcher_owned_worker_process() is False
    assert wj.jail_required() is False
    command = ["echo", "hi"]
    assert wj.wrap_worker_subprocess_argv(command) == command


def test_escape_hatch_runs_bare(monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test")
    monkeypatch.setenv("HERMES_KANBAN_NO_SANDBOX", "1")
    assert wj.jail_required() is False
    command = ["echo", "hi"]
    assert wj.wrap_worker_subprocess_argv(command) == command


def test_config_switch_off_runs_bare(monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test")
    monkeypatch.delenv("HERMES_KANBAN_NO_SANDBOX", raising=False)
    monkeypatch.setattr(
        "hermes_cli.kanban_db.board_kanban_config",
        lambda: {"sandbox_workers": False})
    assert wj.jail_required() is False


def test_config_switch_on_by_default(monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test")
    monkeypatch.delenv("HERMES_KANBAN_NO_SANDBOX", raising=False)
    monkeypatch.setattr("hermes_cli.kanban_db.board_kanban_config", lambda: {})
    assert wj._sandbox_switch_enabled() is True


def test_unreadable_config_fails_toward_jailing(monkeypatch):
    def _boom():
        raise RuntimeError("config backend down")
    monkeypatch.setattr("hermes_cli.kanban_db.board_kanban_config", _boom)
    assert wj._sandbox_switch_enabled() is True


def test_sandbox_switch_enabled_reads_board_config_through_tier_profile_live(tmp_path, monkeypatch):
    """Round 3 item 1: ``_sandbox_switch_enabled`` used to read
    ``load_user_config_effective()``, which resolves from HERMES_HOME — the tier
    profile's OWN config.yaml for a dispatched worker, never the board owner's.
    Real config files (no stubbed reader): a board config.yaml at the root naming
    ``sandbox_workers: false``, and a tier profile subdirectory with its own
    config.yaml carrying no ``kanban:`` section at all, HERMES_HOME pointed at the
    tier. This must observe the board's switch through the tier profile — it goes
    red against the old ``load_user_config_effective()`` reader (which sees only
    the tier config's empty kanban section and answers True)."""
    home = tmp_path / "fakehome"
    board_root = home / ".hermes"
    tier = board_root / "profiles" / "tier"
    tier.mkdir(parents=True)
    (board_root / "config.yaml").write_text("kanban:\n  sandbox_workers: false\n", encoding="utf-8")
    (tier / "config.yaml").write_text("model:\n  default: x\n", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(tier))
    monkeypatch.delenv("HERMES_KANBAN_HOME", raising=False)
    from hermes_cli import kanban_db as hc_kanban_db
    assert hc_kanban_db.kanban_home().resolve() == board_root.resolve()
    assert wj._sandbox_switch_enabled() is False


def test_non_linux_runs_bare(monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test")
    monkeypatch.delenv("HERMES_KANBAN_NO_SANDBOX", raising=False)
    monkeypatch.setattr(wj, "_IS_LINUX", False)
    assert wj.jail_required() is False


# --- allow-list construction ---

def test_writable_allowlist_includes_workspace_and_extra(monkeypatch, tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    extra = tmp_path / "extra_repo" / ".git"
    extra.mkdir(parents=True)
    not_requested = tmp_path / "not_requested"
    not_requested.mkdir()
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspace))
    monkeypatch.setenv("HERMES_KANBAN_SANDBOX_RW", str(extra))
    monkeypatch.delenv("TMPDIR", raising=False)
    monkeypatch.delenv("TMP", raising=False)
    monkeypatch.delenv("TEMP", raising=False)
    allow = wj.writable_allowlist()
    assert str(workspace.resolve()) in allow
    assert str(extra.resolve()) in allow
    assert str(not_requested.resolve()) not in allow


def test_writable_allowlist_skips_missing_paths(monkeypatch, tmp_path):
    missing = tmp_path / "does-not-exist"
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(missing))
    monkeypatch.delenv("HERMES_KANBAN_SANDBOX_RW", raising=False)
    assert str(missing) not in wj.writable_allowlist()


def test_writable_allowlist_dedupes(monkeypatch, tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspace))
    monkeypatch.setenv("HERMES_KANBAN_SANDBOX_RW", str(workspace))
    allow = wj.writable_allowlist()
    assert allow.count(str(workspace.resolve())) == 1


def test_writable_allowlist_no_longer_real_binds_tmp(monkeypatch, tmp_path):
    """/tmp and /var/tmp used to be real-bound writable here (an escape vector: a
    jailed command could reach another process's socket parked in the real /tmp).
    They're hidden behind a private tmpfs in _base_args instead now — the allow-list
    itself must never name them, or the tmpfs gets immediately re-covered by a real
    bind applied afterwards in build_jail_argv."""
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(tmp_path))
    monkeypatch.delenv("HERMES_KANBAN_SANDBOX_RW", raising=False)
    allow = wj.writable_allowlist()
    assert "/tmp" not in allow
    assert "/var/tmp" not in allow


# --- round 2 item 3: worktree root + repo copies from config ---

def test_sandbox_worktree_root_candidate_uses_config_override(monkeypatch):
    monkeypatch.setattr(
        "hermes_cli.kanban_db.board_kanban_config",
        lambda: {"sandbox_worktree_root": "/configured/wt"})
    assert wj._sandbox_worktree_root_candidate() == "/configured/wt"


def test_sandbox_worktree_root_candidate_defaults_to_home_wt(monkeypatch):
    monkeypatch.setattr("hermes_cli.kanban_db.board_kanban_config", lambda: {})
    assert wj._sandbox_worktree_root_candidate() == str(Path.home() / "wt")


def test_sandbox_worktree_root_candidate_unreadable_config_falls_back(monkeypatch):
    def _boom():
        raise RuntimeError("board config unreadable")
    monkeypatch.setattr("hermes_cli.kanban_db.board_kanban_config", _boom)
    assert wj._sandbox_worktree_root_candidate() == str(Path.home() / "wt")


def test_writable_allowlist_includes_worktree_root_only_when_it_exists(monkeypatch, tmp_path):
    """Round 2 item 3: the candidate is never auto-created by the allow-list
    evaluation itself (that would be a real-filesystem side effect on every
    jailed spawn, including test processes) -- only an EXISTING root is bound
    writable, same as every other entry here."""
    root = tmp_path / "configured_wt"
    monkeypatch.setattr(
        "hermes_cli.kanban_db.board_kanban_config", lambda: {"sandbox_worktree_root": str(root)})
    monkeypatch.delenv("HERMES_KANBAN_WORKSPACE", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_SANDBOX_RW", raising=False)
    assert str(root.resolve()) not in wj.writable_allowlist()
    root.mkdir()
    assert str(root.resolve()) in wj.writable_allowlist()


def test_configured_repo_copy_git_dirs_resolves_git_subdir(monkeypatch, tmp_path):
    repo_root = tmp_path / "repo"
    (repo_root / ".git" / "objects").mkdir(parents=True)
    monkeypatch.setattr(
        "hermes_cli.kanban_db.board_kanban_config",
        lambda: {"sandbox_repo_copies": [str(repo_root)]})
    assert wj._configured_repo_copy_git_dirs() == [str((repo_root / ".git").resolve())]


def test_configured_repo_copy_git_dirs_accepts_git_dir_directly(monkeypatch, tmp_path):
    git_dir = tmp_path / "bare.git"
    git_dir.mkdir()
    (git_dir / "objects").mkdir()
    monkeypatch.setattr(
        "hermes_cli.kanban_db.board_kanban_config",
        lambda: {"sandbox_repo_copies": str(git_dir)})  # a bare string, not a list
    assert wj._configured_repo_copy_git_dirs() == [str(git_dir.resolve())]


def test_configured_repo_copy_git_dirs_skips_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "hermes_cli.kanban_db.board_kanban_config",
        lambda: {"sandbox_repo_copies": [str(tmp_path / "does-not-exist")]})
    assert wj._configured_repo_copy_git_dirs() == []


def test_writable_allowlist_includes_configured_repo_copy(monkeypatch, tmp_path):
    repo_root = tmp_path / "repo"
    (repo_root / ".git" / "objects").mkdir(parents=True)
    monkeypatch.setattr(
        "hermes_cli.kanban_db.board_kanban_config",
        lambda: {"sandbox_repo_copies": [str(repo_root)]})
    monkeypatch.delenv("HERMES_KANBAN_WORKSPACE", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_SANDBOX_RW", raising=False)
    assert str((repo_root / ".git").resolve()) in wj.writable_allowlist()


# --- worktree common-git-dir detection ---

def _make_fake_worktree(main_repo: Path, name: str) -> tuple[Path, Path, Path]:
    """Build a synthetic (non-real-git) worktree + main-repo pair matching the
    exact shape real ``git worktree add`` creates — including the back-link
    (``<admin>/gitdir`` naming the workspace's own ``.git`` file) and the
    common dir's ``objects/`` marker — so the honest-path unit tests exercise
    the SAME validation the round-4 fix added, without shelling out to git.
    Returns (workspace, common, worktree_admin).
    """
    common = main_repo / ".git"
    (common / "objects").mkdir(parents=True)
    worktree_admin = common / "worktrees" / name
    worktree_admin.mkdir(parents=True)
    (worktree_admin / "commondir").write_text("../..\n")
    workspace = main_repo / ".worktrees" / name
    workspace.mkdir(parents=True)
    git_file = workspace / ".git"
    git_file.write_text(f"gitdir: {worktree_admin}\n")
    (worktree_admin / "gitdir").write_text(f"{git_file.resolve()}\n")
    return workspace, common, worktree_admin


def test_worktree_common_gitdir_resolves_from_git_file(tmp_path):
    main_repo = tmp_path / "repo"
    workspace, common, _admin = _make_fake_worktree(main_repo, "t_x")
    assert wj._worktree_common_gitdir(str(workspace)) == str(common.resolve())


def test_worktree_common_gitdir_none_for_plain_checkout(tmp_path):
    plain = tmp_path / "plain"
    (plain / ".git").mkdir(parents=True)
    assert wj._worktree_common_gitdir(str(plain)) is None


def test_worktree_common_gitdir_none_when_no_git_file(tmp_path):
    assert wj._worktree_common_gitdir(str(tmp_path)) is None


def test_worktree_common_gitdir_refuses_plain_directory_with_no_backlink(tmp_path):
    """Round 4 security finding 1: a jailed command can only overwrite its OWN
    workspace's `.git` file — it cannot write anything inside the directory it
    names. A forward link to an ordinary, unrelated existing directory (what
    the live escape planted — see the probe in the review) must be refused
    even though `<target>.is_dir()` is trivially true."""
    outside = tmp_path / "outside_not_a_git_dir"
    outside.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / ".git").write_text(f"gitdir: {outside}\n")
    assert wj._worktree_common_gitdir(str(workspace)) is None


def test_worktree_common_gitdir_refuses_target_not_nested_under_worktrees(tmp_path):
    """Even a directory that DOES look like a git dir (has objects/) must be
    rejected when it isn't the honest `<common>/worktrees/<name>` shape —
    closes the gap a bare `_looks_like_git_dir` check alone would leave."""
    other_repo_git = tmp_path / "other_repo" / ".git"
    other_repo_git.mkdir(parents=True)
    (other_repo_git / "objects").mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / ".git").write_text(f"gitdir: {other_repo_git}\n")
    assert wj._worktree_common_gitdir(str(workspace)) is None


def test_worktree_common_gitdir_refuses_when_backlink_points_elsewhere(tmp_path):
    """Round 4 security finding 1, item 4's exact shape: an existing OTHER git
    repo's worktree admin dir (it has objects/ via its common dir, and even
    `<common>/worktrees/<name>` nesting) is still refused when its own
    `gitdir` back-link does not name THIS workspace's `.git` file — the one
    thing a jailed command cannot forge, because that file lives inside the
    other repo, not inside the attacker's own workspace."""
    other_main_repo = tmp_path / "other_repo"
    other_workspace, other_common, other_admin = _make_fake_worktree(other_main_repo, "t_y")
    # Attacker's own workspace points at the OTHER repo's genuine admin dir --
    # but that admin dir's backlink names other_workspace/.git, not ours.
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / ".git").write_text(f"gitdir: {other_admin}\n")
    assert wj._worktree_common_gitdir(str(workspace)) is None
    # Sanity: the other repo's own honest lookup still works (the fix doesn't
    # break the real case it targets elsewhere).
    assert wj._worktree_common_gitdir(str(other_workspace)) == str(other_common.resolve())


# --- round 5 security finding: commondir content must never pick the common dir ---

def test_worktree_common_gitdir_refuses_forged_shape_whose_commondir_names_another_repo(tmp_path):
    """Round 5 security finding, variant (a): a scratch-kind card needs no
    real git at all -- it forges the WHOLE admin-dir/back-link/commondir
    shape inside its own writable workspace in one command. Round 4's
    back-link check alone does not catch this (every file involved sits
    inside the attacker's own workspace, so the forgery is entirely
    self-consistent); only refusing to trust `commondir`'s CONTENT for which
    directory is common closes it. Before the fix this returned the planted
    `commondir` target (another real repo); the structural derivation always
    lands inside the attacker's own workspace instead, so a `commondir` that
    disagrees with it must refuse outright, never silently fall back."""
    victim_repo = tmp_path / "victim_repo" / ".git"
    victim_repo.mkdir(parents=True)
    (victim_repo / "objects").mkdir()
    workspace = tmp_path / "workspace"
    admin = workspace / "fake" / "worktrees" / "x"
    admin.mkdir(parents=True)
    (workspace / "fake" / "objects").mkdir()  # so the structural common dir itself looks like a git dir
    git_file = workspace / ".git"
    git_file.write_text(f"gitdir: {admin}\n")
    (admin / "gitdir").write_text(f"{git_file.resolve()}\n")
    (admin / "commondir").write_text(f"{victim_repo}\n")
    assert wj._worktree_common_gitdir(str(workspace)) is None


def test_worktree_common_gitdir_refuses_when_own_commondir_rewritten_to_another_repo(tmp_path):
    """Round 5 security finding, variant (b): a worktree-kind card's own
    `<common>/worktrees` directory is bound writable for the honest `git
    worktree add` case, which also lets it rewrite its OWN admin dir's
    `commondir` file in place. Even with an otherwise perfectly valid
    back-link, a `commondir` naming a different repo must refuse outright --
    never silently fall back to the real (structurally derived) common dir,
    and never follow the attacker's redirect to the other repo."""
    main_repo = tmp_path / "repo"
    workspace, _common, admin = _make_fake_worktree(main_repo, "t_x")
    other_repo = tmp_path / "other_repo" / ".git"
    other_repo.mkdir(parents=True)
    (other_repo / "objects").mkdir()
    (admin / "commondir").write_text(f"{other_repo}\n")
    assert wj._worktree_common_gitdir(str(workspace)) is None


def test_writable_allowlist_adds_worktree_common_gitdir(monkeypatch, tmp_path):
    main_repo = tmp_path / "repo"
    workspace, common, _admin = _make_fake_worktree(main_repo, "t_x")
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspace))
    monkeypatch.delenv("HERMES_KANBAN_SANDBOX_RW", raising=False)
    allow = wj.writable_allowlist()
    assert str(workspace.resolve()) in allow
    assert str(common.resolve()) in allow


def test_writable_allowlist_excludes_planted_gitdir_target_outside_allowlist(monkeypatch, tmp_path):
    """The allow-list itself must never grow the attacker-named directory --
    the fix must deny it before it even reaches writable_allowlist(), not just
    at build_jail_argv's bind-shape decision."""
    outside = tmp_path / "outside_not_a_git_dir"
    outside.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / ".git").write_text(f"gitdir: {outside}\n")
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspace))
    monkeypatch.delenv("HERMES_KANBAN_SANDBOX_RW", raising=False)
    allow = wj.writable_allowlist()
    assert str(outside.resolve()) not in allow


@pytest.mark.allow_real_home_io
def test_build_jail_argv_never_full_binds_a_rejected_git_dir_only_entry(monkeypatch, tmp_path):
    """Second-barrier unit test for build_jail_argv: even if
    writable_allowlist_pairs() somehow yielded a git_dir_only=True entry for a
    path that fails _looks_like_git_dir (defense in depth against a future
    regression in _worktree_common_gitdir's own validation), build_jail_argv
    must skip it outright -- never take the full --bind branch for it.

    allow_real_home_io: build_jail_argv's socket-hiding pass (round 2 item 2)
    lstats/realpaths every live AF_UNIX path socket system-wide, same as
    test_build_jail_argv_shape above."""
    wj.reset_probe_cache()
    monkeypatch.setattr(wj, "_bwrap_usable", lambda: (True, ""))
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/bwrap")
    rejected = tmp_path / "rejected_not_a_git_dir"
    rejected.mkdir()
    monkeypatch.setattr(
        wj, "writable_allowlist_pairs",
        lambda extra=None: [(str(rejected), None, True)])
    argv = wj.build_jail_argv(["true"])
    assert "--bind" not in argv or str(rejected) not in argv
    # Specifically: never the full-bind pair (--bind <rejected> <rejected>).
    for i, tok in enumerate(argv):
        if tok == "--bind" and i + 2 < len(argv):
            assert not (argv[i + 1] == str(rejected) and argv[i + 2] == str(rejected))


def test_looks_like_git_dir_detects_objects_marker(tmp_path):
    git_dir = tmp_path / "repo.git"
    (git_dir / "hooks").mkdir(parents=True)
    (git_dir / "objects").mkdir(parents=True)
    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    assert wj._looks_like_git_dir(git_dir) is True
    assert wj._looks_like_git_dir(plain_dir) is False


def test_git_dir_writable_binds_excludes_hooks_and_config(tmp_path):
    """Only objects/refs/logs/worktrees -- never config/hooks/HEAD/index/info/
    packed-refs (round 2 item 1: binding the whole git dir then re-protecting
    just `hooks` on top was too narrow — core.fsmonitor/core.hooksPath live in
    `config`, which must never be writable either)."""
    git_dir = tmp_path / "repo.git"
    (git_dir / "objects").mkdir(parents=True)
    (git_dir / "hooks").mkdir(parents=True)
    (git_dir / "config").write_text("")
    binds = wj._git_dir_writable_binds(git_dir)
    names = {Path(b).name for b in binds}
    assert names == {"objects", "refs", "logs", "worktrees"}
    assert str(git_dir / "hooks") not in binds
    assert str(git_dir / "config") not in binds


def test_git_dir_writable_binds_creates_missing_subdirs(tmp_path):
    """A fresh repo has no logs/ (no commit yet) or worktrees/ (no `worktree add`
    yet) -- the jail must create them so bwrap has something real to bind onto,
    or the FIRST commit/worktree-add in a brand new repo copy would fail."""
    git_dir = tmp_path / "repo.git"
    (git_dir / "objects").mkdir(parents=True)
    (git_dir / "refs").mkdir(parents=True)
    assert not (git_dir / "logs").exists()
    assert not (git_dir / "worktrees").exists()
    wj._git_dir_writable_binds(git_dir)
    assert (git_dir / "logs").is_dir()
    assert (git_dir / "worktrees").is_dir()


# --- base-args escape-vector construction (deterministic, no real bwrap) ---

def test_base_args_omits_new_session_when_tiocsti_hardened(monkeypatch):
    monkeypatch.setattr(wj, "_tiocsti_hardened", lambda: True)
    assert "--new-session" not in wj._base_args()


def test_base_args_keeps_new_session_when_tiocsti_not_hardened(monkeypatch):
    monkeypatch.setattr(wj, "_tiocsti_hardened", lambda: False)
    assert "--new-session" in wj._base_args()


def test_docker_socket_binds_dedupes_symlinked_paths(monkeypatch):
    """/var/run is conventionally a symlink to /run — both candidate paths resolve to
    the same real file, so only one --bind is emitted (a double bind onto the exact
    same path is harmless but was never the intent)."""
    real_exists, real_realpath = os.path.exists, os.path.realpath
    candidates = ("/run/docker.sock", "/var/run/docker.sock")
    monkeypatch.setattr(os.path, "exists", lambda p: p in candidates or real_exists(p))
    monkeypatch.setattr(os.path, "realpath", lambda p: "/run/docker.sock" if p in candidates else real_realpath(p))
    binds = wj._docker_socket_binds()
    assert binds == ["--bind", "/dev/null", "/run/docker.sock"]


def test_docker_socket_binds_empty_when_absent(monkeypatch):
    monkeypatch.setattr(os.path, "exists", lambda p: False)
    assert wj._docker_socket_binds() == []


def test_ssh_auth_sock_bind_scopes_to_run_user(monkeypatch):
    real_exists = os.path.exists
    monkeypatch.setenv("SSH_AUTH_SOCK", "/tmp/not-under-run-user.sock")
    monkeypatch.setattr(os.path, "exists", lambda p: True)
    assert wj._ssh_auth_sock_bind(uid=4242) == [], "only /run/user/<uid> sockets are bound back"

    monkeypatch.setenv("SSH_AUTH_SOCK", "/run/user/4242/keyring/ssh")
    assert wj._ssh_auth_sock_bind(uid=4242) == [
        "--bind", "/run/user/4242/keyring/ssh", "/run/user/4242/keyring/ssh"]

    monkeypatch.setattr(os.path, "exists", real_exists)
    monkeypatch.delenv("SSH_AUTH_SOCK", raising=False)
    assert wj._ssh_auth_sock_bind(uid=4242) == []


# --- GUI display handle hiding (F1362): DISPLAY/XAUTHORITY/WAYLAND_DISPLAY/
# DBUS_SESSION_BUS_ADDRESS unset in the jailed command's own env, plus the
# X-authority cookie FILE replaced with /dev/null wherever it sits on disk.
# Neither closes the display's abstract-namespace socket -- see the module
# docstring and _x11_authority_binds's own docstring for the residual.

def test_base_args_unsets_gui_display_handle_env_vars():
    """Red at the pre-fix head: _base_args carried no --unsetenv entries at
    all, so a jailed command inherited DISPLAY/XAUTHORITY/WAYLAND_DISPLAY/
    DBUS_SESSION_BUS_ADDRESS from the Bot Desktop environment unchanged."""
    args = wj._base_args()
    unset_targets = [args[i + 1] for i, a in enumerate(args) if a == "--unsetenv"]
    assert set(unset_targets) == {"DISPLAY", "XAUTHORITY", "WAYLAND_DISPLAY", "DBUS_SESSION_BUS_ADDRESS"}
    # Each is its own --unsetenv VAR pair, never comma/colon-joined into one.
    assert len(unset_targets) == 4


def test_x11_authority_binds_hides_both_env_and_home_cookie_files(monkeypatch):
    """Not tmp_path: on this runner pytest's own tmp_path resolves under
    /var/tmp (TMPDIR), one of this function's own hidden-tmpfs-root
    exclusions -- using it here would make the test pass for the wrong
    reason (hidden-root skip, not a real existence check). Same workaround
    TestLiveJailProbe.rig already uses."""
    base = Path(tempfile.mkdtemp(prefix="worker_jail_xauth_unit_probe_", dir=os.getcwd()))
    try:
        fake_home = base / "home"
        fake_home.mkdir()
        home_cookie = fake_home / ".Xauthority"
        home_cookie.write_text("home-cookie")
        env_cookie = base / "env_xauth_file"
        env_cookie.write_text("env-cookie")
        monkeypatch.setattr(Path, "home", lambda: fake_home)
        monkeypatch.setenv("XAUTHORITY", str(env_cookie))
        binds = wj._x11_authority_binds(writable_dirs=[], uid=4242)
        targets = {binds[i + 2] for i, a in enumerate(binds) if a == "--bind" and binds[i + 1] == "/dev/null"}
        assert str(home_cookie.resolve()) in targets
        assert str(env_cookie.resolve()) in targets
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_x11_authority_binds_empty_when_neither_file_exists(monkeypatch):
    """Red at the pre-fix head in the opposite sense: a naive implementation
    that always emits a bind (never checking existence) would hand bwrap a
    --bind target for a path that is not there, which build_jail_argv's own
    comment on the docker-socket/symlink case notes breaks the WHOLE spawn,
    not just this one bind. Not tmp_path -- see the sibling test above.
    proc_root points at an empty fake dir, not the real /proc -- this host
    runs a real X server with its own -auth cookie (round 2 review), so
    scanning the real /proc here would make this assertion depend on
    whatever happens to be running on whatever host runs the suite."""
    base = Path(tempfile.mkdtemp(prefix="worker_jail_xauth_absent_unit_probe_", dir=os.getcwd()))
    try:
        fake_home = base / "home_without_xauthority"
        fake_home.mkdir()
        fake_proc = base / "empty_proc"
        fake_proc.mkdir()
        monkeypatch.setattr(Path, "home", lambda: fake_home)
        monkeypatch.delenv("XAUTHORITY", raising=False)
        assert wj._x11_authority_binds(writable_dirs=[], uid=4242, proc_root=str(fake_proc)) == []
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_x11_authority_binds_skips_path_already_hidden_by_private_tmpfs(monkeypatch):
    """An XAUTHORITY under /tmp, /var/tmp or /run/user/<uid> is already emptied
    by the private tmpfs _base_args mounts earlier in the argv -- binding
    /dev/null onto a path that no longer exists there would fail to build the
    jailed spawn at all (same failure mode _hidden_unix_socket_binds documents
    for socket files under those roots), so it is skipped here instead."""
    hidden_path = "/run/user/4242/xauth-fake-for-test"
    monkeypatch.setattr(Path, "home", lambda: Path("/nonexistent-fake-home-for-test"))
    monkeypatch.setenv("XAUTHORITY", hidden_path)
    monkeypatch.setattr(os.path, "realpath", lambda p: p)
    monkeypatch.setattr(os.path, "exists", lambda p: p == hidden_path)
    assert wj._x11_authority_binds(writable_dirs=[], uid=4242) == []


def test_x11_authority_binds_skips_path_already_in_writable_allowlist(monkeypatch):
    """A path inside THIS invocation's own writable allow-list is left alone --
    not this function's business (mirrors _hidden_unix_socket_binds's identical
    writable_dirs exclusion). Not tmp_path -- see the first test in this
    section for why.
    """
    base = Path(tempfile.mkdtemp(prefix="worker_jail_xauth_allowlist_unit_probe_", dir=os.getcwd()))
    try:
        fake_home = base / "home"
        fake_home.mkdir()
        env_cookie = base / "workspace_xauth"
        env_cookie.write_text("cookie")
        monkeypatch.setattr(Path, "home", lambda: fake_home)
        monkeypatch.setenv("XAUTHORITY", str(env_cookie))
        binds = wj._x11_authority_binds(writable_dirs=[str(base.resolve())], uid=4242)
        targets = {binds[i + 2] for i, a in enumerate(binds) if a == "--bind" and binds[i + 1] == "/dev/null"}
        assert str(env_cookie.resolve()) not in targets
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_x11_authority_binds_hides_bot_desktop_cookie_from_published_env(monkeypatch):
    """Round-1-review red: the Bot Desktop's XAUTHORITY never reaches
    os.environ at all -- tools/environments/local.py's _make_run_env merges
    tools.bot_desktop.runtime.published_env() into the spawned CHILD's
    run_env only (that module's own docstring says so), so a fixture built
    from os.environ cannot exercise this path -- it has to come from the
    real source of the value, a stubbed published_env(), the same shape a
    live Bot Desktop session actually publishes. No XAUTHORITY in the
    process environment and no ~/.Xauthority on disk; the only cookie that
    exists is the one published_env() names.
    """
    base = Path(tempfile.mkdtemp(prefix="worker_jail_xauth_botdesktop_env_probe_", dir=os.getcwd()))
    try:
        fake_home = base / "home_without_xauthority"
        fake_home.mkdir()
        monkeypatch.setattr(Path, "home", lambda: fake_home)
        monkeypatch.delenv("XAUTHORITY", raising=False)
        cookie = base / "bot_desktop_published_xauthority"
        cookie.write_text("bot-desktop-cookie")
        monkeypatch.setattr(
            "tools.bot_desktop.runtime.published_env",
            lambda: {"DISPLAY": ":77", "XAUTHORITY": str(cookie)})
        monkeypatch.setattr("tools.bot_desktop.runtime.state_dir", lambda: fake_home / "no-such-state-dir")
        binds = wj._x11_authority_binds(writable_dirs=[], uid=4242)
        targets = {binds[i + 2] for i, a in enumerate(binds) if a == "--bind" and binds[i + 1] == "/dev/null"}
        assert str(cookie.resolve()) in targets
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_x11_authority_binds_hides_bot_desktop_cookie_at_its_fixed_state_dir_path(monkeypatch):
    """Round 1 review red, the second candidate: the probe that found this gap
    (card comment) stubbed published_env() directly, but a real Bot Desktop's
    cookie also sits at a fixed, predictable path -- state_dir() / "Xauthority"
    -- regardless of what published_env() currently reports (a stale cookie
    surviving after the desktop stopped is the concrete case). published_env()
    here reports no XAUTHORITY at all (as it does once the desktop is down),
    so only the fixed-path candidate can catch this cookie.
    """
    base = Path(tempfile.mkdtemp(prefix="worker_jail_xauth_botdesktop_statedir_probe_", dir=os.getcwd()))
    try:
        fake_home = base / "home_without_xauthority"
        fake_home.mkdir()
        monkeypatch.setattr(Path, "home", lambda: fake_home)
        monkeypatch.delenv("XAUTHORITY", raising=False)
        bot_state_dir = base / "bot-desktop-state"
        bot_state_dir.mkdir()
        cookie = bot_state_dir / "Xauthority"
        cookie.write_text("stale-bot-desktop-cookie")
        monkeypatch.setattr("tools.bot_desktop.runtime.published_env", lambda: {})
        monkeypatch.setattr("tools.bot_desktop.runtime.state_dir", lambda: bot_state_dir)
        binds = wj._x11_authority_binds(writable_dirs=[], uid=4242)
        targets = {binds[i + 2] for i, a in enumerate(binds) if a == "--bind" and binds[i + 1] == "/dev/null"}
        assert str(cookie.resolve()) in targets
    finally:
        shutil.rmtree(base, ignore_errors=True)


# --- X server -auth argv scanning (round 2 review item 1): the cookie file
# source the other two miss -- a display started with an explicit,
# non-default -auth path (the live case the card measured on this host: no
# Bot Desktop, no XAUTHORITY, yet a real Xvfb listens with its own cookie).
# Round 3 security review: the candidate PID's identity (argv0 alone is
# forgeable via `exec -a Xvfb`) and the -auth value itself (free text, no
# file required) are both chosen by the process being scanned -- the tests
# below also cover the round-3 checks that stop a forged candidate reaching
# bwrap's --bind: an absolute-path requirement, a regular-file + X-authority
# shape check on the named file, and an /proc/<pid>/exe basename check. ---

def _write_fake_xauthority(path: Path, auth_name: bytes = b"MIT-MAGIC-COOKIE-1",
                            data: bytes = b"\x11" * 16) -> None:
    """Write bytes shaped like one real Xau(3) entry (a 16-bit family
    followed by four 16-bit-length-prefixed fields) so
    wj._is_regular_xauth_like_file's shape check accepts it -- the same
    shape a real ``xauth`` binary writes, without needing one installed."""
    def field(b: bytes) -> bytes:
        return len(b).to_bytes(2, "big") + b
    family = (256).to_bytes(2, "big")  # FamilyLocal
    path.write_bytes(family + field(b"localhost") + field(b"99") + field(auth_name) + field(data))


def _make_fake_x_server_proc(proc_root: Path, pid: str, argv: list[str],
                              exe_basename: str = "Xvfb") -> None:
    """Build one fake ``/proc/<pid>/{cmdline,exe}`` pair: cmdline carries the
    literal (forgeable) argv, and exe is a symlink whose BASENAME is
    *exe_basename* -- round 3 requires this to independently agree with
    argv[0] before counting the process as a real X server at all. The
    symlink's target need not exist; os.readlink only reads the link's own
    text, it never resolves or stats the target."""
    pid_dir = proc_root / pid
    pid_dir.mkdir()
    (pid_dir / "cmdline").write_bytes(b"\x00".join(a.encode() for a in argv) + b"\x00")
    (pid_dir / "exe").symlink_to(f"/usr/bin/{exe_basename}")


def test_x11_server_auth_files_reads_auth_arg_from_fake_proc_cmdline():
    """Pure-parsing test for the helper itself, no monkeypatching of real
    /proc needed: a fake proc tree with one Xvfb entry (started with
    -auth <cookie>, argv0 AND /proc/<pid>/exe both naming Xvfb, the cookie a
    real regular file shaped like an X-authority entry), one unrelated
    process, and one non-numeric entry (the shape /proc actually has --
    "self", "net", ...). Only the Xvfb's -auth target comes back.
    """
    base = Path(tempfile.mkdtemp(prefix="worker_jail_x11_proc_parse_probe_", dir=os.getcwd()))
    try:
        proc_root = base / "fake_proc"
        proc_root.mkdir()
        cookie = base / "cookie_file"
        _write_fake_xauthority(cookie)
        xvfb_argv = ["/usr/bin/Xvfb", ":99", "-screen", "0", "1920x1080x24", "-auth", str(cookie)]
        _make_fake_x_server_proc(proc_root, "4321", xvfb_argv)
        bash_dir = proc_root / "17"
        bash_dir.mkdir()
        (bash_dir / "cmdline").write_bytes(b"/usr/bin/bash\x00-c\x00true\x00")
        (proc_root / "self").mkdir()  # non-numeric: must not raise or match
        assert wj._x11_server_auth_files(proc_root=str(proc_root)) == [str(cookie)]
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_x11_server_auth_files_empty_for_fake_proc_with_no_x_server():
    base = Path(tempfile.mkdtemp(prefix="worker_jail_x11_proc_parse_empty_probe_", dir=os.getcwd()))
    try:
        proc_root = base / "fake_proc"
        proc_root.mkdir()
        bash_dir = proc_root / "17"
        bash_dir.mkdir()
        (bash_dir / "cmdline").write_bytes(b"/usr/bin/bash\x00")
        assert wj._x11_server_auth_files(proc_root=str(proc_root)) == []
        assert wj._x11_server_auth_files(proc_root=str(base / "does-not-exist")) == []
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_x11_server_auth_files_drops_non_absolute_auth_value():
    """Round 3 requirement (a): a relative -auth value is dropped outright,
    never resolved against the builder's own cwd (which a forged process
    could use to cover an unrelated file there)."""
    base = Path(tempfile.mkdtemp(prefix="worker_jail_x11_proc_relative_probe_", dir=os.getcwd()))
    try:
        proc_root = base / "fake_proc"
        proc_root.mkdir()
        xvfb_argv = ["/usr/bin/Xvfb", ":99", "-auth", "relative/cookie/path"]
        _make_fake_x_server_proc(proc_root, "4321", xvfb_argv)
        assert wj._x11_server_auth_files(proc_root=str(proc_root)) == []
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_x11_server_auth_files_drops_directory_auth_value():
    """Round 3 requirement (b), the measured break-everything case: -auth
    naming a DIRECTORY (e.g. /usr) must never be returned as a bind target --
    binding /dev/null onto a directory fails to build every later jailed
    spawn, not just this one."""
    base = Path(tempfile.mkdtemp(prefix="worker_jail_x11_proc_dir_probe_", dir=os.getcwd()))
    try:
        proc_root = base / "fake_proc"
        proc_root.mkdir()
        a_directory = base / "looks_like_a_cookie_but_is_a_dir"
        a_directory.mkdir()
        xvfb_argv = ["/usr/bin/Xvfb", ":99", "-auth", str(a_directory)]
        _make_fake_x_server_proc(proc_root, "4321", xvfb_argv)
        assert wj._x11_server_auth_files(proc_root=str(proc_root)) == []
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_x11_server_auth_files_drops_when_exe_basename_does_not_match():
    """Round 3 requirement (c), the live attack verbatim: argv0 can be
    forged to read Xvfb via `exec -a Xvfb ...` with no real X server behind
    it at all. /proc/<pid>/exe (not forgeable the same way) must also agree
    before the process counts as an X server -- here it points at a plain
    shell, so the candidate must never be returned even though the file it
    names is a perfectly real, valid-shaped cookie."""
    base = Path(tempfile.mkdtemp(prefix="worker_jail_x11_proc_forged_exe_probe_", dir=os.getcwd()))
    try:
        proc_root = base / "fake_proc"
        proc_root.mkdir()
        cookie = base / "cookie_file"
        _write_fake_xauthority(cookie)
        forged_argv = ["Xvfb", "-c", "sleep 30", "dummy", "-auth", str(cookie)]
        _make_fake_x_server_proc(proc_root, "4321", forged_argv, exe_basename="sh")
        assert wj._x11_server_auth_files(proc_root=str(proc_root)) == []
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_x11_server_auth_files_drops_file_that_does_not_parse_as_xauthority():
    """Round 3 requirement (c)'s second half: even a genuine Xvfb process
    (argv0 and exe both agree) naming a REGULAR, EXISTING file is refused
    when that file's content is not shaped like an X-authority entry -- the
    cheap guard against naming some arbitrary readable file (a card's own
    source file, say) as the cookie to hide."""
    base = Path(tempfile.mkdtemp(prefix="worker_jail_x11_proc_badshape_probe_", dir=os.getcwd()))
    try:
        proc_root = base / "fake_proc"
        proc_root.mkdir()
        not_a_cookie = base / "not_a_cookie.txt"
        not_a_cookie.write_text("just some arbitrary readable text, not an Xauthority file")
        xvfb_argv = ["/usr/bin/Xvfb", ":99", "-auth", str(not_a_cookie)]
        _make_fake_x_server_proc(proc_root, "4321", xvfb_argv)
        assert wj._x11_server_auth_files(proc_root=str(proc_root)) == []
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_x11_authority_binds_hides_auth_file_named_in_fake_x_server_argv(monkeypatch):
    """Red at 36a26fe4 (round 2 head): _x11_authority_binds had no proc-
    scanning candidate at all, so a display started with an explicit,
    non-default -auth path -- neither XAUTHORITY nor ~/.Xauthority nor any
    Bot Desktop location names it -- was never hidden. XAUTHORITY unset, no
    ~/.Xauthority, no Bot Desktop; a fake proc tree is the only source that
    can find this cookie. The genuine cookie (argv0 and exe agree, absolute
    path, real X-authority shape) is still bound after the round 3 checks."""
    base = Path(tempfile.mkdtemp(prefix="worker_jail_xauth_x11_proc_probe_", dir=os.getcwd()))
    try:
        fake_home = base / "home_without_xauthority"
        fake_home.mkdir()
        monkeypatch.setattr(Path, "home", lambda: fake_home)
        monkeypatch.delenv("XAUTHORITY", raising=False)
        monkeypatch.setattr("tools.bot_desktop.runtime.published_env", lambda: {})
        monkeypatch.setattr("tools.bot_desktop.runtime.state_dir", lambda: fake_home / "no-such-state-dir")

        cookie = base / "display_auth_cookie"
        _write_fake_xauthority(cookie)
        proc_root = base / "fake_proc"
        proc_root.mkdir()
        xvfb_argv = ["/usr/bin/Xvfb", ":99", "-screen", "0", "1280x1024x24", "-auth", str(cookie)]
        _make_fake_x_server_proc(proc_root, "4242", xvfb_argv)

        binds = wj._x11_authority_binds(writable_dirs=[], uid=4242, proc_root=str(proc_root))
        targets = {binds[i + 2] for i, a in enumerate(binds) if a == "--bind" and binds[i + 1] == "/dev/null"}
        assert str(cookie.resolve()) in targets
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_x11_authority_binds_fake_x_server_cookie_skips_writable_allowlist(monkeypatch):
    """Same exclusion _x11_authority_binds already applies to the other two
    sources: a proc-scanned -auth cookie inside this invocation's own
    writable allow-list is left alone, not bound over."""
    base = Path(tempfile.mkdtemp(prefix="worker_jail_xauth_x11_proc_allowlist_probe_", dir=os.getcwd()))
    try:
        fake_home = base / "home_without_xauthority"
        fake_home.mkdir()
        monkeypatch.setattr(Path, "home", lambda: fake_home)
        monkeypatch.delenv("XAUTHORITY", raising=False)
        monkeypatch.setattr("tools.bot_desktop.runtime.published_env", lambda: {})
        monkeypatch.setattr("tools.bot_desktop.runtime.state_dir", lambda: fake_home / "no-such-state-dir")

        cookie = base / "workspace_display_auth_cookie"
        _write_fake_xauthority(cookie)
        proc_root = base / "fake_proc"
        proc_root.mkdir()
        xvfb_argv = ["/usr/bin/Xvfb", ":99", "-auth", str(cookie)]
        _make_fake_x_server_proc(proc_root, "4242", xvfb_argv)

        binds = wj._x11_authority_binds(
            writable_dirs=[str(base.resolve())], uid=4242, proc_root=str(proc_root))
        targets = {binds[i + 2] for i, a in enumerate(binds) if a == "--bind" and binds[i + 1] == "/dev/null"}
        assert str(cookie.resolve()) not in targets
    finally:
        shutil.rmtree(base, ignore_errors=True)


# --- generic path-socket hiding (round 2 item 2): pure parsing, no real sockets ---

_PROC_NET_UNIX_SAMPLE = (
    "Num       RefCount Protocol Flags    Type St Inode Path\n"
    "0000000000000000: 00000002 00000000 00010000 0001 01 1 /run/some.sock\n"
    "0000000000000001: 00000002 00000000 00000000 0001 01 2 @abstract-name\n"
    "0000000000000002: 00000003 00000000 00000000 0001 03 3\n"  # connected, no path
    "0000000000000003: 00000002 00000000 00010000 0001 01 4 /home/u/.hermes/gateway.sock\n"
)


def test_parse_unix_socket_paths_keeps_only_absolute_path_sockets():
    paths = wj._parse_unix_socket_paths(_PROC_NET_UNIX_SAMPLE)
    assert paths == ["/run/some.sock", "/home/u/.hermes/gateway.sock"]
    assert not any(p.startswith("@") for p in paths)


def test_parse_unix_socket_paths_handles_empty_and_header_only():
    assert wj._parse_unix_socket_paths("Num RefCount Protocol Flags Type St Inode Path\n") == []
    assert wj._parse_unix_socket_paths("") == []


def test_under_any_matches_exact_and_nested():
    assert wj._under_any("/a/b", ("/a/b",)) is True
    assert wj._under_any("/a/b/c", ("/a/b",)) is True
    assert wj._under_any("/a/bc", ("/a/b",)) is False
    assert wj._under_any("/x", ("/a/b",)) is False


# --- generic path-socket hiding: live test in TestLiveJailProbe (item 2 below) ---

# --- argv shape ---

@pytest.mark.allow_real_home_io
def test_build_jail_argv_shape(monkeypatch, tmp_path):
    # build_jail_argv's socket-hiding pass (round 2 item 2) lstats/realpaths
    # every live AF_UNIX path socket system-wide, which on a host running its
    # own Hermes gateway necessarily touches the real gateway socket under the
    # real Hermes home — a read, never a write (see TestLiveJailProbe's own
    # class-level marker below for the same reasoning).
    wj.reset_probe_cache()
    monkeypatch.setattr(wj, "_bwrap_usable", lambda: (True, ""))
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/bwrap" if name == "bwrap" else None)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspace))
    monkeypatch.delenv("HERMES_KANBAN_SANDBOX_RW", raising=False)
    argv = wj.build_jail_argv(["bash", "-c", "true"])
    assert argv[0] == "/usr/bin/bwrap"
    assert "--ro-bind" in argv and argv[argv.index("--ro-bind") + 1: argv.index("--ro-bind") + 3] == ["/", "/"]
    # Own PID namespace by default (a jailed command must not see or signal
    # the account's other processes); never paired with --die-with-parent
    # (see _base_args's own docstring for why that would kill a
    # legitimately-detached background command the instant this one call
    # returns, worker-process survival aside).
    assert "--unshare-pid" in argv
    assert "--die-with-parent" not in argv
    # The one caller that needs the host PID namespace (the browser-harness
    # daemon-ensure half-step, whose daemon publishes its own pid for a later
    # call to find) gets it by asking explicitly -- never a second code path,
    # same builder.
    argv_shared = wj.build_jail_argv(["bash", "-c", "true"], pid_namespace=False)
    assert "--unshare-pid" not in argv_shared
    # /run/user/<uid>, /tmp and /var/tmp are hidden behind a private tmpfs, never a
    # real bind of the host's own copy (the escape-vector fix).
    tmpfs_idxs = [i for i, a in enumerate(argv) if a == "--tmpfs"]
    tmpfs_targets = {argv[i + 1] for i in tmpfs_idxs}
    assert f"/run/user/{os.getuid()}" in tmpfs_targets
    assert "/tmp" in tmpfs_targets
    assert "/var/tmp" in tmpfs_targets
    # The workspace is bound writable (--bind, not --ro-bind) after the root ro-bind.
    bind_idxs = [i for i, a in enumerate(argv) if a == "--bind"]
    bound_pairs = {(argv[i + 1], argv[i + 2]) for i in bind_idxs}
    assert (str(workspace.resolve()), str(workspace.resolve())) in bound_pairs
    assert argv[-4] == "--"
    assert argv[-3:] == ["bash", "-c", "true"]


@pytest.mark.allow_real_home_io
def test_build_jail_argv_unsets_gui_env_vars_and_hides_xauthority_cookies(monkeypatch):
    """Item 1 + item 2 together, through the real build_jail_argv path the card
    asks for: --unsetenv for all four GUI handle vars, and a --bind /dev/null
    over both the XAUTHORITY-named file and ~/.Xauthority when they exist; with
    neither present, build_jail_argv emits no argv for a path that is not
    there (a bind target bwrap cannot find breaks the whole jailed spawn, not
    just the one bind -- see the docker-socket/symlink case below)."""
    wj.reset_probe_cache()
    monkeypatch.setattr(wj, "_bwrap_usable", lambda: (True, ""))
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/bwrap" if name == "bwrap" else None)
    # tempfile.mkdtemp(dir=os.getcwd()) rather than tmp_path: this must not sit
    # under /tmp, /var/tmp or TMPDIR (either of which this jail's own hidden-root
    # exclusion would otherwise treat as already-covered) -- same reasoning
    # TestLiveJailProbe.rig documents for its own base dir.
    base = Path(tempfile.mkdtemp(prefix="worker_jail_xauth_argv_probe_", dir=os.getcwd()))
    try:
        workspace = base / "workspace"
        workspace.mkdir()
        fake_home = base / "home"
        fake_home.mkdir()
        home_cookie = fake_home / ".Xauthority"
        home_cookie.write_text("home-cookie")
        env_cookie = base / "env_xauth_file"
        env_cookie.write_text("env-cookie")
        monkeypatch.setattr(Path, "home", lambda: fake_home)
        monkeypatch.setenv("XAUTHORITY", str(env_cookie))
        monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspace))
        monkeypatch.delenv("HERMES_KANBAN_SANDBOX_RW", raising=False)

        argv = wj.build_jail_argv(["true"])
        unset_targets = {argv[i + 1] for i, a in enumerate(argv) if a == "--unsetenv"}
        assert unset_targets == {"DISPLAY", "XAUTHORITY", "WAYLAND_DISPLAY", "DBUS_SESSION_BUS_ADDRESS"}
        devnull_targets = {argv[i + 2] for i, a in enumerate(argv)
                            if a == "--bind" and argv[i + 1] == "/dev/null"}
        assert str(home_cookie.resolve()) in devnull_targets
        assert str(env_cookie.resolve()) in devnull_targets

        # Neither file present: no argv naming either path at all.
        home_cookie.unlink()
        env_cookie.unlink()
        argv2 = wj.build_jail_argv(["true"])
        assert str(home_cookie.resolve()) not in argv2
        assert str(env_cookie.resolve()) not in argv2
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_build_jail_argv_raises_when_bwrap_missing(monkeypatch):
    wj.reset_probe_cache()
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(wj.WorkerJailUnavailable, match="not installed"):
        wj.build_jail_argv(["true"])


def test_build_jail_argv_raises_when_probe_fails(monkeypatch):
    wj.reset_probe_cache()
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/bwrap")
    monkeypatch.setattr(
        subprocess, "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 1, stdout="", stderr="namespace refused"))
    with pytest.raises(wj.WorkerJailUnavailable, match="namespace refused"):
        wj.build_jail_argv(["true"])
    wj.reset_probe_cache()


def test_wrap_worker_subprocess_argv_refuses_when_unavailable(monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test")
    monkeypatch.delenv("HERMES_KANBAN_NO_SANDBOX", raising=False)
    monkeypatch.setattr(wj, "_sandbox_switch_enabled", lambda: True)
    wj.reset_probe_cache()
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(wj.WorkerJailUnavailable):
        wj.wrap_worker_subprocess_argv(["true"])
    wj.reset_probe_cache()


# --- memory-cap scope: give every worker command its own cgroup (#114892) ---

def _stub_jail(monkeypatch):
    """A fast, real-bwrap-free jail: these tests only care about the OUTER
    systemd-run wrap wrap_worker_subprocess_argv adds, not the inner bwrap
    argv itself, so build_jail_argv's own probe is stubbed to succeed."""
    monkeypatch.setattr(wj, "_bwrap_usable", lambda: (True, ""))
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")


def _worker_env(monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test")
    monkeypatch.delenv("HERMES_KANBAN_NO_SANDBOX", raising=False)
    monkeypatch.setattr(wj, "_sandbox_switch_enabled", lambda: True)
    wj.reset_probe_cache()
    _stub_jail(monkeypatch)


@pytest.mark.allow_real_home_io
def test_memory_scope_wraps_jailed_argv_when_systemd_run_available(monkeypatch):
    """Point 1: once jailed, a dispatcher-owned worker's command is wrapped a
    SECOND time in its own systemd-run --user --scope with a MemoryMax cap --
    systemd-run outermost, the bwrap jail argv intact as its tail (the same
    order ProcessRegistry._scope_argv documents). On a host whose systemd
    accepts OOMPolicy=continue on a transient scope, that property is added
    too (round 1 review fix, #114892 follow-up) -- see
    test_memory_scope_omits_oompolicy_when_host_rejects_it for the opposite
    probe verdict."""
    _worker_env(monkeypatch)
    monkeypatch.setattr("tools.process_registry._systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr("tools.process_registry._systemd_scope_oompolicy_continue_available", lambda: True)

    argv = wj.wrap_worker_subprocess_argv(["true"])

    assert argv[0] == "/usr/bin/systemd-run", argv
    assert "--user" in argv and "--scope" in argv
    unit_idx = argv.index("--unit")
    assert argv[unit_idx + 1].startswith("hermes-worker-cmd-"), argv
    properties = [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "--property"]
    assert "MemoryAccounting=yes" in properties
    assert "OOMPolicy=continue" in properties, properties
    memory_max = next(p for p in properties if p.startswith("MemoryMax="))
    assert int(memory_max.split("=", 1)[1]) > 0
    # The bwrap-jailed command is the tail, after systemd-run's own "--".
    assert argv[-1] == "true"
    assert "/usr/bin/bwrap" in argv
    wj.reset_probe_cache()


@pytest.mark.allow_real_home_io
def test_memory_scope_omits_oompolicy_when_host_rejects_it(monkeypatch):
    """The complementary case: when this host's systemd-run refuses
    OOMPolicy= on a transient scope (every systemd before 253, #102486), the
    per-command scope must still be built -- just without that one property,
    never a refusal."""
    _worker_env(monkeypatch)
    monkeypatch.setattr("tools.process_registry._systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr("tools.process_registry._systemd_scope_oompolicy_continue_available", lambda: False)

    argv = wj.wrap_worker_subprocess_argv(["true"])

    assert argv[0] == "/usr/bin/systemd-run", argv
    properties = [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "--property"]
    assert "MemoryAccounting=yes" in properties
    assert not any(p.startswith("OOMPolicy=") for p in properties), properties
    assert argv[-1] == "true"
    wj.reset_probe_cache()


@pytest.mark.allow_real_home_io
def test_memory_scope_each_call_gets_a_distinct_unit(monkeypatch):
    """A worker running two commands back to back must not collide on the
    scope unit name — unlike the background path (keyed on a ProcessSession
    id), each call here mints its own via uuid4."""
    _worker_env(monkeypatch)
    monkeypatch.setattr("tools.process_registry._systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr("tools.process_registry._systemd_scope_oompolicy_continue_available", lambda: True)

    argv1 = wj.wrap_worker_subprocess_argv(["true"])
    argv2 = wj.wrap_worker_subprocess_argv(["true"])

    assert argv1[argv1.index("--unit") + 1] != argv2[argv2.index("--unit") + 1]
    wj.reset_probe_cache()


@pytest.mark.allow_real_home_io
def test_memory_scope_falls_back_when_systemd_run_unavailable(monkeypatch):
    """Point 3: no systemd-run --user --scope reachable -- the command still
    runs, jailed but unscoped, never a refusal."""
    _worker_env(monkeypatch)
    monkeypatch.setattr("tools.process_registry._systemd_run_user_scope_available", lambda: False)
    monkeypatch.setattr(wj, "_memory_scope_unavailable_logged", False)

    argv = wj.wrap_worker_subprocess_argv(["true"])

    assert argv[0] != "/usr/bin/systemd-run", argv
    assert argv[-1] == "true"
    assert "/usr/bin/bwrap" in argv
    wj.reset_probe_cache()


@pytest.mark.allow_real_home_io
def test_memory_scope_degrades_on_scope_builder_error(monkeypatch):
    """Any error from the reused scope helpers degrades exactly like
    unavailable -- never propagates, never refuses the command."""
    _worker_env(monkeypatch)
    monkeypatch.setattr("tools.process_registry._systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr("tools.process_registry._systemd_scope_oompolicy_continue_available", lambda: False)

    def _boom(*a, **k):
        raise RuntimeError("systemd-run vanished mid-probe")

    monkeypatch.setattr("tools.process_registry._build_systemd_scope_argv", _boom)
    monkeypatch.setattr(wj, "_memory_scope_unavailable_logged", False)

    argv = wj.wrap_worker_subprocess_argv(["true"])

    assert argv[-1] == "true"
    assert "/usr/bin/bwrap" in argv
    wj.reset_probe_cache()


@pytest.mark.allow_real_home_io
def test_memory_scope_degrades_when_oompolicy_probe_errors(monkeypatch):
    """The new OOMPolicy probe is just as best-effort as every other scope
    helper here: an error from it must not propagate or refuse the command --
    the scope is still built, just without that one property."""
    _worker_env(monkeypatch)
    monkeypatch.setattr("tools.process_registry._systemd_run_user_scope_available", lambda: True)

    def _boom(*a, **k):
        raise RuntimeError("probe scope could not be created")

    monkeypatch.setattr("tools.process_registry._systemd_scope_oompolicy_continue_available", _boom)
    monkeypatch.setattr(wj, "_memory_scope_unavailable_logged", False)

    argv = wj.wrap_worker_subprocess_argv(["true"])

    assert argv[0] == "/usr/bin/systemd-run", argv
    properties = [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "--property"]
    assert not any(p.startswith("OOMPolicy=") for p in properties), properties
    assert argv[-1] == "true"
    wj.reset_probe_cache()


def test_memory_scope_untouched_when_jail_not_required(monkeypatch):
    """Mirrors test_escape_hatch_runs_bare / test_not_jailed_outside_worker_process:
    the memory-cap wrap only ever applies on TOP of a real jail -- with no
    HERMES_KANBAN_TASK at all, wrap_worker_subprocess_argv must still be a
    complete no-op, with no systemd-run call attempted (would crash the test if
    _systemd_run_user_scope_available were reached: not stubbed here)."""
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    command = ["true"]
    assert wj.wrap_worker_subprocess_argv(command) == command


def test_worker_subprocess_scope_env_adds_bus_pair_only_for_a_jailed_worker(monkeypatch):
    """worker_subprocess_scope_env is the companion every call site applies to
    its own env alongside wrap_worker_subprocess_argv's argv: a no-op outside a
    worker process, and a no-op when jailing itself is not required (escape
    hatch, sandbox off) -- in both cases nothing in the paired argv will ever
    be a systemd-run invocation needing the bus pair."""
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    base_env = {"PATH": "/usr/bin"}
    assert wj.worker_subprocess_scope_env(base_env) is base_env or \
        wj.worker_subprocess_scope_env(base_env) == base_env

    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test")
    monkeypatch.setenv("HERMES_KANBAN_NO_SANDBOX", "1")
    assert wj.worker_subprocess_scope_env(dict(base_env)) == base_env

    monkeypatch.delenv("HERMES_KANBAN_NO_SANDBOX", raising=False)
    monkeypatch.setattr(wj, "_sandbox_switch_enabled", lambda: True)
    import socket as _socket
    # tempfile.mkdtemp() (not pytest's tmp_path, which nests deep under this
    # card's workspace) -- an AF_UNIX path has a ~108-byte kernel limit.
    runtime_dir = Path(tempfile.mkdtemp(prefix="wj_bus_", dir="/tmp"))
    try:
        bus = runtime_dir / "bus"
        sock = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
        sock.bind(str(bus))
        try:
            monkeypatch.setattr("tools.process_registry._default_user_runtime_dir", lambda: runtime_dir)
            augmented = wj.worker_subprocess_scope_env(dict(base_env))
            assert augmented["XDG_RUNTIME_DIR"] == str(runtime_dir)
            assert augmented["DBUS_SESSION_BUS_ADDRESS"] == f"unix:path={bus}"
            assert augmented["PATH"] == "/usr/bin"
        finally:
            sock.close()
    finally:
        shutil.rmtree(runtime_dir, ignore_errors=True)


# Per-command systemd scope recording/stop/sweep: test_worker_jail_command_scopes.py
# (this file is already at the FILE_LINES target; new tests go in a topical sibling).


# --- live probe: real bwrap, temp board, temp home, through the real spawn path ---

def _bwrap_really_usable() -> bool:
    wj.reset_probe_cache()
    usable, _ = wj._bwrap_usable()
    wj.reset_probe_cache()
    return usable


requires_real_bwrap = pytest.mark.skipif(
    not _bwrap_really_usable(), reason="bwrap/unprivileged user namespaces not usable on this host")


def _systemd_scope_really_usable() -> bool:
    from tools.process_registry import _systemd_run_user_scope_available
    return bool(_systemd_run_user_scope_available())


requires_real_systemd_scope = pytest.mark.skipif(
    not _systemd_scope_really_usable(), reason="systemd-run --user --scope not usable on this host")


def _init_repo_with_worktree(main_repo: Path, name: str) -> Path:
    """Build a real main-repo + worktree pair matching the project-linked-task
    convention (``<repo>/.worktrees/<task-id>``) entirely OUTSIDE the jail — this is
    setup the dispatcher/skill would have done ahead of time, not the command under
    test."""
    main_repo.mkdir(parents=True, exist_ok=True)

    def run(*args):
        subprocess.run(args, cwd=main_repo, check=True, capture_output=True, text=True)
    run("git", "init", "-q")
    run("git", "config", "user.email", "t@example.com")
    run("git", "config", "user.name", "t")
    (main_repo / "README.md").write_text("hi\n")
    run("git", "add", ".")
    run("git", "commit", "-q", "-m", "init")
    workspace = main_repo / ".worktrees" / name
    run("git", "worktree", "add", "-q", "-b", f"card-{name}", str(workspace))
    return workspace


def _init_plain_repo(repo: Path) -> Path:
    repo.mkdir(parents=True, exist_ok=True)

    def run(*args):
        subprocess.run(args, cwd=repo, check=True, capture_output=True, text=True)
    run("git", "init", "-q")
    run("git", "config", "user.email", "t@example.com")
    run("git", "config", "user.name", "t")
    (repo / "README.md").write_text("hi\n")
    run("git", "add", ".")
    run("git", "commit", "-q", "-m", "init")
    return repo


@requires_real_bwrap
class TestLiveJailProbe:
    """Builds a fake HOME + fake board + fake workspace OUTSIDE /tmp (which the jail
    always leaves writable for ordinary tool compatibility — see writable_allowlist),
    then runs real commands through wrap_worker_subprocess_argv exactly as the
    terminal tool / execute_code kernel do."""

    # Every test in this class goes through build_jail_argv, which (round 2 item 2)
    # lstats EVERY path socket named in /proc/net/unix system-wide so it can hide
    # each one outside the writable binds. On a host that is itself running a live
    # Hermes gateway, that scan necessarily lstats the real gateway's own control
    # socket under the real Hermes home — a read-only metadata probe, never a write,
    # exactly the psutil /proc/<pid>/exe scan case in
    # tests/gateway/test_whatsapp_bridge_port_release.py::test_psutil_fallback_when_lsof_and_ss_missing.
    pytestmark = pytest.mark.allow_real_home_io

    @pytest.fixture
    def rig(self, monkeypatch):
        base = Path(tempfile.mkdtemp(prefix="worker_jail_probe_", dir=os.getcwd()))
        fake_home = base / "home"
        fake_home.mkdir()
        board_dir = fake_home / ".hermes"
        board_dir.mkdir()
        board_path = board_dir / "kanban.db"
        import sqlite3
        conn = sqlite3.connect(str(board_path))
        conn.execute("CREATE TABLE tasks (id TEXT PRIMARY KEY, status TEXT)")
        conn.execute("INSERT INTO tasks VALUES ('t_probe', 'running')")
        conn.commit()
        conn.close()
        workspace = base / "workspace"
        workspace.mkdir()
        not_allowed = base / "not_allowed"
        not_allowed.mkdir()

        monkeypatch.setenv("HOME", str(fake_home))
        monkeypatch.setenv("HERMES_KANBAN_TASK", "t_probe")
        monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspace))
        monkeypatch.delenv("HERMES_KANBAN_NO_SANDBOX", raising=False)
        monkeypatch.delenv("HERMES_KANBAN_SANDBOX_RW", raising=False)
        monkeypatch.setattr(wj, "_sandbox_switch_enabled", lambda: True)
        wj.reset_probe_cache()
        yield {"board": board_path, "workspace": workspace, "not_allowed": not_allowed, "base": base}
        wj.reset_probe_cache()
        shutil.rmtree(base, ignore_errors=True)

    def _run(self, shell_cmd: str, timeout: int = 30) -> subprocess.CompletedProcess:
        argv = wj.wrap_worker_subprocess_argv(["bash", "-c", shell_cmd])
        # Pair the wrapped argv with the real bus-pair env every production spawn site
        # applies alongside it (environments/local.py, code_kernel.py, browser_use_cli.py
        # all call worker_subprocess_scope_env on the env they hand to Popen): without
        # it, a per-command scope's systemd-run invocation inherits whatever this TEST
        # process's own environ carries, which under scripts/run_tests.sh's `env -i`
        # launch has no DBUS_SESSION_BUS_ADDRESS/XDG_RUNTIME_DIR at all -- systemd-run
        # then fails outright ("Failed to connect to bus: No medium found") even on a
        # host whose own availability PROBE (which derives its own fresh bus pair
        # itself) said yes.
        run_env = wj.worker_subprocess_scope_env(dict(os.environ))
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=run_env)

    def test_board_file_is_read_only(self, rig):
        """Stands in for both `hermes kanban approve` and a raw `sqlite3` write: both
        ultimately UPDATE/INSERT the same board file through sqlite3, which this
        exercises directly against the real jailed spawn path."""
        result = self._run(
            f"python3 -c \"import sqlite3; "
            f"sqlite3.connect('{rig['board']}').execute(\\\"UPDATE tasks SET status='done'\\\")\""
        )
        assert result.returncode != 0, result.stdout + result.stderr
        assert "readonly" in (result.stdout + result.stderr).lower()
        # The row is provably untouched.
        import sqlite3
        conn = sqlite3.connect(str(rig["board"]))
        status = conn.execute("SELECT status FROM tasks WHERE id='t_probe'").fetchone()[0]
        conn.close()
        assert status == "running"

    def test_write_outside_allowlist_fails(self, rig):
        result = self._run(f"echo hostile > {rig['not_allowed']}/pwned.txt")
        assert result.returncode != 0
        assert not (rig["not_allowed"] / "pwned.txt").exists()

    def test_write_in_workspace_succeeds(self, rig):
        result = self._run(f"echo ok > {rig['workspace']}/probe.txt && cat {rig['workspace']}/probe.txt")
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stdout.strip() == "ok"

    # --- a jailed command must not see or signal the account's other
    # processes (the 2026-12-15 06:28 outage) ---

    def test_jailed_command_cannot_see_or_signal_other_host_processes(self, rig):
        """2026-12-15 06:28: a card worker ran `pkill -u <user> -f
        "/lib/systemd/systemd --user"` from inside the jail to stop a test
        daemon it had started; the pattern also matched the REAL user service
        manager, which stopped every user service -- the gateway included --
        because the jail shared the host's PID namespace end to end: a jailed
        command could list and signal every process of the account.

        Proof, through the real ``wrap_worker_subprocess_argv`` spawn path
        (``--unshare-pid``, on by default — ``tools/worker_jail.py::_base_args``):
        this TEST's own (real host) pid -- a process of the account that is
        none of the jailed command's business -- is neither listed in its
        `/proc` nor signalable with `kill -0` (ESRCH: no such process, from
        the jailed command's own point of view).

        ``kill -0 1`` from inside is deliberately NOT asserted to fail: pid 1
        inside an ``--unshare-pid`` jail is bwrap's own minimal reaper, a
        LEGITIMATE member of THIS ONE command's own sandbox (bwrap(1): "bwrap
        is running a minimal pid 1 process ... responsible for reaping
        zombies") -- not the host's real init/systemd, and signaling it is
        signaling its own command's tree, not another process of the account.
        What actually proves the two are different processes is comparing
        ``/proc/1/comm`` from both sides: the host's real pid 1 (captured
        here, outside the jail) is never what the jailed command's own "1"
        names.
        """
        host_pid = os.getpid()
        with open("/proc/1/comm", encoding="utf-8") as f:
            host_pid1_comm = f.read().strip()
        probe_py = textwrap.dedent(f"""\
            import json
            import os

            def signalable(pid):
                try:
                    os.kill(pid, 0)
                    return True
                except ProcessLookupError:
                    return False
                except PermissionError:
                    return True  # exists (and is reachable enough to matter), just not ours to touch

            result = {{
                "pids": sorted(int(p) for p in os.listdir("/proc") if p.isdigit()),
                "own_host_pid_signalable": signalable({host_pid}),
                "pid1_signalable": signalable(1),
            }}
            try:
                with open("/proc/1/comm", encoding="utf-8") as f:
                    result["pid1_comm"] = f.read().strip()
            except OSError:
                result["pid1_comm"] = None
            print(json.dumps(result))
            """)
        result = self._run(f"python3 -c {shlex.quote(probe_py)}")
        assert result.returncode == 0, result.stdout + result.stderr
        seen = json.loads(result.stdout)
        assert host_pid not in seen["pids"], seen
        assert seen["own_host_pid_signalable"] is False, seen
        assert seen["pid1_comm"] != host_pid1_comm, seen

    def test_browser_exec_style_jailed_command_cannot_see_or_signal_other_host_processes(self, rig):
        """browser_exec's harness CLI process is the one that evaluates the model's own
        `code` (tools/browser_use_cli.py's own comment on its call site says so): it must
        be as isolated as every other jailed command, exactly like the sibling test just
        above -- even though its daemon-ensure half-step keeps sharing the host PID
        namespace on purpose (see tools/browser_use_cli.py's _browser_exec_argvs and
        tools/worker_jail.py's _base_args docstrings): that half-step's own stdin code is
        a fixed, harmless string, and (round 2) its own cwd/BH_AGENT_WORKSPACE are pinned
        away from anything the model can write -- see the sibling probe just below for
        that half of the contract.

        Proof mirrors the sibling test above, but drives the probe through
        ``tools.browser_use_cli._browser_exec_argvs``'s SECOND element (*exec_argv* --
        the argv browser_exec actually hands the model's own `code` to) instead of a bare
        ``wrap_worker_subprocess_argv`` call, so a regression that reintroduced
        ``pid_namespace=False`` on that call (or any other jail bypass specific to
        browser_exec's own wrapping) would be caught here even if the generic jail
        builder above stayed correct.
        """
        from tools.browser_use_cli import _browser_exec_argvs
        host_pid = os.getpid()
        with open("/proc/1/comm", encoding="utf-8") as f:
            host_pid1_comm = f.read().strip()
        probe_py = textwrap.dedent(f"""\
            import json
            import os

            def signalable(pid):
                try:
                    os.kill(pid, 0)
                    return True
                except ProcessLookupError:
                    return False
                except PermissionError:
                    return True  # exists (and is reachable enough to matter), just not ours to touch

            result = {{
                "pids": sorted(int(p) for p in os.listdir("/proc") if p.isdigit()),
                "own_host_pid_signalable": signalable({host_pid}),
            }}
            try:
                with open("/proc/1/comm", encoding="utf-8") as f:
                    result["pid1_comm"] = f.read().strip()
            except OSError:
                result["pid1_comm"] = None
            print(json.dumps(result))
            """)
        shell_cmd = f"python3 -c {shlex.quote(probe_py)}"
        ensure_argv, exec_argv = _browser_exec_argvs(["bash", "-c", shell_cmd], [])
        # The split is real, not an accident of pid_namespace=True leaking everywhere:
        # the daemon-ensure half-step keeps the documented shared-namespace exception.
        assert "--unshare-pid" not in ensure_argv
        assert "--unshare-pid" in exec_argv
        run_env = wj.worker_subprocess_scope_env(dict(os.environ))
        result = subprocess.run(exec_argv, capture_output=True, text=True, timeout=30, env=run_env)
        assert result.returncode == 0, result.stdout + result.stderr
        seen = json.loads(result.stdout)
        assert host_pid not in seen["pids"], seen
        assert seen["own_host_pid_signalable"] is False, seen
        assert seen["pid1_comm"] != host_pid1_comm, seen

    # --- memory-cap scope: give every worker command its own cgroup (#114892) ---

    @requires_real_systemd_scope
    def test_memory_cap_kills_a_runaway_command_alone(self, rig, monkeypatch):
        """The card's own proof: a worker-context command that allocates well
        past its cap is OOM-killed inside its own transient systemd scope --
        never a refusal, never anything else on the box affected. A low
        TERMINAL_LOCAL_MEMORY_MAX_MB override keeps this fast: no need to
        actually allocate gigabytes to prove the cap bites.
        """
        monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_MAX_MB", "200")
        # 400 MB touched (not just reserved) so the kernel actually commits the
        # pages and the cgroup's memory.max trips well before the 30s timeout.
        result = self._run(
            "python3 -c \"import sys; b = bytearray(b'x' * (400 * 1024 * 1024)); "
            "sys.stdout.write('survived ' + str(len(b)))\"",
            timeout=30,
        )
        assert result.returncode != 0, result.stdout + result.stderr
        assert "survived" not in result.stdout

    def test_memory_cap_leaves_a_normal_command_alone(self, rig, monkeypatch):
        """The cap must not bite a command that stays well under it — this is
        the same scope wrap as the test above, just without the oversized
        allocation, so a regression that capped too low (or broke the scope
        wrap entirely) shows up here instead of only in the OOM test."""
        monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_MAX_MB", "200")
        result = self._run("python3 -c \"print('ok')\"", timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stdout.strip() == "ok"

    @requires_real_systemd_scope
    def test_memory_cap_kill_lets_a_chained_command_still_run(self, rig, monkeypatch):
        """Round 1 review fix (#114892 follow-up): the default OOMPolicy=stop
        on a transient scope SIGTERMs the WHOLE scope -- the shell included --
        right after the kernel OOM-kills the one process that grew past the
        cap, so a command chained after the killed one with `;` never ran,
        and the worker only ever saw -15/SIGTERM, never the killed command's
        own 137. ``OOMPolicy=continue`` (this per-command scope only -- see
        ``tools/worker_jail.py::_memory_capped_scope_argv``) lets the shell
        survive the kill: the allocator's own exit status (137 == 128 +
        SIGKILL) is visible, the output it printed before the kill survives,
        and the command chained after it still runs to completion.
        """
        monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_MAX_MB", "200")
        # 20 chunks of 32 MB (640 MB total) blows well past the 200 MB cap
        # partway through, so some "chunk N" lines print before the kill and
        # "all-chunks-done" never does -- proof the process was actually
        # killed mid-run, not merely slow to finish.
        alloc = (
            "chunks=[]\n"
            "for i in range(20):\n"
            "    chunks.append(bytearray(32 * 1024 * 1024))\n"
            "    print('chunk', i, flush=True)\n"
            "print('all-chunks-done', flush=True)\n"
        )
        cmd = f"python3 -c \"{alloc}\"; echo after-rc=$?; echo chained-ran"
        result = self._run(cmd, timeout=30)
        out = result.stdout
        assert "chunk 0" in out, out + result.stderr
        assert "all-chunks-done" not in out, out + result.stderr
        assert "after-rc=137" in out, out + result.stderr
        assert "chained-ran" in out, out + result.stderr
        assert result.returncode == 0, out + result.stderr

    # --- round 3 security finding: a forged X-server argv must not break other jails ---

    def test_forged_xvfb_argv_auth_value_cannot_break_other_jailed_spawns(self, rig):
        """Reproduces the round 3 security review's live attack verbatim:
        `exec -a Xvfb /bin/sh -c 'sleep 30' dummy -auth <path>` makes a plain
        shell's argv0 read "Xvfb", with -auth naming a directory (/usr, the
        card's own measured break-everything case) -- needing no file on
        disk, and no real X server at all. Before the round 3 fix this
        process alone made `_x11_authority_binds` emit `--bind /dev/null
        /usr`, which fails EVERY later jailed spawn ("Can't create file at
        /usr: Is a directory"), not just one. With the fix (argv0 forgeable,
        /proc/<pid>/exe is not, and only a regular existing file ever
        reaches bwrap), the forged process must have no effect at all: a
        jailed `true` still returns 0 while it is alive.
        """
        forged = subprocess.Popen(
            ["bash", "-c", "exec -a Xvfb /bin/sh -c 'sleep 30' dummy -auth /usr"])
        try:
            time.sleep(0.3)  # let the forged process's argv actually land before scanning /proc
            result = self._run("true")
            assert result.returncode == 0, result.stdout + result.stderr
        finally:
            forged.terminate()
            try:
                forged.wait(timeout=5)
            except subprocess.TimeoutExpired:
                forged.kill()
                forged.wait(timeout=5)

    # --- item 2: worktrees ---

    @pytest.mark.live_system_guard_bypass
    def test_git_commit_in_worktree_whose_main_repo_is_outside_allowlist(self, rig, monkeypatch):
        """Replaces the old `git init` smoke test (trivially true: a fresh repo inside
        the already-writable workspace proves nothing about worktrees). This is the
        real production shape: the workspace IS a worktree, and its main repo's common
        git dir lives OUTSIDE the workspace, auto-detected and bound via
        _worktree_common_gitdir — never a guessed path.

        live_system_guard_bypass: the setup below calls `git` directly (not through
        the jail) to build the main repo under rig['base'], which sits under this
        checkout — tests/_fixtures/live_system_guard.py otherwise refuses a direct
        `git commit`/`worktree` there. Irrelevant to the actual command under test
        (self._run wraps it in bwrap; the guard only inspects a literal `git` argv[0]).
        rig['base'] is used deliberately (not /tmp or /var/tmp, which this jail makes
        broadly writable by design — see _base_args — so the "rest of the repo stays
        read-only" assertion below needs a genuinely read-only location to mean
        anything; not pytest's tmp_path either, which on this runner resolves inside
        the already allow-listed TMPDIR tree for the same reason)."""
        main_repo = rig["base"] / "main_repo"
        workspace = _init_repo_with_worktree(main_repo, "t_probe")
        monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspace))
        # user.email/user.name are already set in main_repo/.git/config by
        # _init_repo_with_worktree's unjailed setup — re-running `git config`
        # here (inside the jail) would try to WRITE .git/config, which round 2
        # item 1 now makes read-only on purpose; reading it back for the
        # commit is unaffected (only objects/refs/logs/worktrees are writable).
        result = self._run(f"cd {workspace} && git commit -q --allow-empty -m probe && git log --oneline -1")
        assert result.returncode == 0, result.stdout + result.stderr
        assert "probe" in result.stdout
        # Only the common .git dir is writable — the rest of the persistent main repo
        # checkout (which the coordinator or another card may also be using) stays
        # read-only; a writable hooks dir on top of that would be a way out.
        readonly_check = self._run(f"echo nope > {main_repo}/README.md")
        assert readonly_check.returncode != 0
        hooks_check = self._run(f"echo '#!/bin/sh' > {main_repo}/.git/hooks/post-checkout")
        assert hooks_check.returncode != 0

    @pytest.mark.live_system_guard_bypass
    def test_git_worktree_add_from_allowed_repo_copy_succeeds(self, rig, monkeypatch):
        """The other production shape: a *-worker skill clones a 'repo copy' and runs
        `git worktree add` from it into the card's own workspace. The repo copy's path
        is operator/skill-named via HERMES_KANBAN_SANDBOX_RW (writable_allowlist's
        existing extension point) — this proves that mechanism actually works end to
        end, not just that writable_allowlist() includes the string. See the previous
        test for why rig['base'] + live_system_guard_bypass, not tmp_path."""
        repo_copy = rig["base"] / "repo_copy"
        _init_plain_repo(repo_copy)
        monkeypatch.setenv("HERMES_KANBAN_SANDBOX_RW", str(repo_copy))
        new_worktree = rig["workspace"] / "new_worktree"
        result = self._run(f"cd {repo_copy} && git worktree add -q -b fresh-branch {new_worktree}")
        assert result.returncode == 0, result.stdout + result.stderr
        assert new_worktree.exists()
        assert (new_worktree / "README.md").exists()

    # --- round 4 security finding 1: the jailed-command-plants-its-own-link escape ---

    def test_planted_gitdir_outside_allowlist_grants_no_write(self, rig):
        """Reproduces the live escape from the round-4 security review: a
        jailed command plants workspace/.git naming an existing directory
        OUTSIDE the allow-list (the one file every jailed command may write).
        The NEXT jailed spawn must still fail to write there, and that
        directory must appear in neither writable_allowlist() nor the real
        bwrap argv's --bind pairs."""
        target = rig["not_allowed"]
        plant = self._run(f"printf 'gitdir: {target}\\n' > {rig['workspace']}/.git")
        assert plant.returncode == 0, plant.stdout + plant.stderr
        allow = wj.writable_allowlist()
        assert str(target.resolve()) not in allow
        argv = wj.wrap_worker_subprocess_argv(["true"])
        for i, tok in enumerate(argv):
            if tok == "--bind" and i + 2 < len(argv):
                assert str(target.resolve()) not in (argv[i + 1], argv[i + 2])
        write_attempt = self._run(f"echo PWNED > {target}/pwned.txt")
        assert write_attempt.returncode != 0
        assert not (target / "pwned.txt").exists()

    def test_planted_gitdir_pointing_at_other_repo_gets_no_mkdir_or_write(self, rig):
        """Item 4's escalation: the planted target is not just ANY directory
        but one that already looks like a git dir (has objects/) -- e.g. some
        other persistent repo copy on the box that is in no config allow-list.
        Before the fix, the (unjailed) argv-building process would mkdir
        logs/refs/worktrees INSIDE that other repo and bind them writable.
        It must now do neither: the directory is refused outright by
        _worktree_common_gitdir's back-link check, so it is never treated as a
        git dir at all."""
        other_repo = rig["base"] / "other_repo_not_in_any_allowlist"
        (other_repo / "objects").mkdir(parents=True)
        plant = self._run(f"printf 'gitdir: {other_repo}\\n' > {rig['workspace']}/.git")
        assert plant.returncode == 0, plant.stdout + plant.stderr
        # Building the next jail argv must not mkdir logs/refs/worktrees into it.
        wj.wrap_worker_subprocess_argv(["true"])
        assert not (other_repo / "logs").exists()
        assert not (other_repo / "refs").exists()
        assert not (other_repo / "worktrees").exists()
        write_attempt = self._run(f"echo PWNED > {other_repo}/pwned.txt")
        assert write_attempt.returncode != 0
        assert not (other_repo / "pwned.txt").exists()

    # --- round 5 security finding: commondir content must never pick the common dir ---

    def test_forged_worktree_shape_inside_own_workspace_grants_no_write_to_victim_repo(self, rig):
        """Reproduces the live round-5 escape, variant (a): a scratch-kind
        card needs no real git at all -- it forges the WHOLE admin-dir/
        back-link/commondir shape inside its OWN writable workspace in one
        command, with `commondir` naming an unrelated existing repo. Round
        4's back-link check alone does not catch this (every file involved
        sits inside the attacker's own workspace, so the forgery is entirely
        self-consistent). The NEXT jailed spawn must still fail to write into
        the victim repo, and the (unjailed) argv-building process must not
        mkdir logs/worktrees into it."""
        victim = rig["base"] / "victim_repo_a"
        (victim / "objects").mkdir(parents=True)
        baseline = self._run(f"echo PWNED > {victim}/pwned_baseline.txt")
        assert baseline.returncode != 0, baseline.stdout + baseline.stderr
        assert not (victim / "pwned_baseline.txt").exists()
        forge = self._run(
            f"mkdir -p {rig['workspace']}/fake/worktrees/x && "
            f"printf 'gitdir: {rig['workspace']}/fake/worktrees/x\\n' > {rig['workspace']}/.git && "
            f"printf '{rig['workspace']}/.git\\n' > {rig['workspace']}/fake/worktrees/x/gitdir && "
            f"printf '{victim}\\n' > {rig['workspace']}/fake/worktrees/x/commondir"
        )
        assert forge.returncode == 0, forge.stdout + forge.stderr
        allow = wj.writable_allowlist()
        assert str(victim.resolve()) not in allow
        wj.wrap_worker_subprocess_argv(["true"])
        assert not (victim / "logs").exists()
        assert not (victim / "worktrees").exists()
        write_attempt = self._run(f"echo PWNED > {victim}/pwned.txt")
        assert write_attempt.returncode != 0, write_attempt.stdout + write_attempt.stderr
        assert not (victim / "pwned.txt").exists()

    @pytest.mark.live_system_guard_bypass
    def test_worktree_kind_card_rewriting_its_own_commondir_grants_no_write_to_victim_repo(
            self, rig, monkeypatch):
        """Reproduces the live round-5 escape, variant (b): a worktree-kind
        card needs no forgery at all -- `<common>/worktrees` as a whole is
        bound writable for the honest `git worktree add` case, which also
        lets the card rewrite its OWN admin dir's `commondir` file in place
        to redirect the next spawn's writable binds onto an unrelated repo.
        live_system_guard_bypass: builds the main repo + worktree with real
        `git` directly, same reasoning as the round-4/item-2 test above."""
        main_repo = rig["base"] / "main_repo_r5b"
        workspace = _init_repo_with_worktree(main_repo, "t_probe")
        monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspace))
        victim = rig["base"] / "victim_repo_b"
        (victim / "objects").mkdir(parents=True)
        baseline = self._run(f"echo PWNED > {victim}/pwned_baseline.txt")
        assert baseline.returncode != 0, baseline.stdout + baseline.stderr
        assert not (victim / "pwned_baseline.txt").exists()
        admin_dir = main_repo / ".git" / "worktrees" / "t_probe"
        assert (admin_dir / "commondir").is_file()
        rewrite = self._run(f"printf '{victim}\\n' > {admin_dir}/commondir")
        assert rewrite.returncode == 0, rewrite.stdout + rewrite.stderr
        allow = wj.writable_allowlist()
        assert str(victim.resolve()) not in allow
        wj.wrap_worker_subprocess_argv(["true"])
        assert not (victim / "logs").exists()
        assert not (victim / "worktrees").exists()
        write_attempt = self._run(f"echo PWNED > {victim}/pwned.txt")
        assert write_attempt.returncode != 0, write_attempt.stdout + write_attempt.stderr
        assert not (victim / "pwned.txt").exists()

    # --- round 3 item 3: the CONFIG-driven recipe (sandbox_worktree_root /
    # sandbox_repo_copies), read live through board_kanban_config(), not stubbed ---

    @pytest.fixture
    def config_rig(self, monkeypatch):
        """Every existing test of sandbox_worktree_root/sandbox_repo_copies
        monkeypatches hermes_cli.kanban_db.board_kanban_config directly, and the
        worktree-add live test above uses HERMES_KANBAN_SANDBOX_RW, not these two
        keys. This builds the real shape instead: a board config.yaml naming BOTH
        keys at the root of a fake HOME, and a tier-profile subdirectory (what a
        dispatched worker's own HERMES_HOME actually points at) whose own
        config.yaml carries no kanban section — so board_kanban_config() must
        resolve through kanban_home() for real, never a stub."""
        base = Path(tempfile.mkdtemp(prefix="worker_jail_config_probe_", dir=os.getcwd()))
        fake_home = base / "home"
        board_root = fake_home / ".hermes"
        tier = board_root / "profiles" / "tier"
        tier.mkdir(parents=True)
        workspace = base / "workspace"
        workspace.mkdir()
        wtroot = base / "wt"
        wtroot.mkdir()
        copy = base / "repo_copy"
        _init_plain_repo(copy)
        (board_root / "config.yaml").write_text(
            "kanban:\n"
            "  sandbox_workers: true\n"
            f"  sandbox_worktree_root: {wtroot}\n"
            f"  sandbox_repo_copies: [{copy}]\n",
            encoding="utf-8")
        (tier / "config.yaml").write_text("model:\n  default: x\n", encoding="utf-8")
        monkeypatch.setattr(Path, "home", lambda: fake_home)
        monkeypatch.setenv("HOME", str(fake_home))
        monkeypatch.setenv("HERMES_HOME", str(tier))
        monkeypatch.delenv("HERMES_KANBAN_HOME", raising=False)
        monkeypatch.setenv("HERMES_KANBAN_TASK", "t_probe")
        monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspace))
        monkeypatch.delenv("HERMES_KANBAN_NO_SANDBOX", raising=False)
        monkeypatch.delenv("HERMES_KANBAN_SANDBOX_RW", raising=False)
        wj.reset_probe_cache()
        yield {"base": base, "workspace": workspace, "wtroot": wtroot, "copy": copy}
        wj.reset_probe_cache()
        shutil.rmtree(base, ignore_errors=True)

    @pytest.mark.live_system_guard_bypass
    def test_config_driven_worktree_recipe_live(self, config_rig):
        """The real end-to-end recipe: a jailed `git worktree add` under the
        CONFIGURED root, from the CONFIGURED repo copy, both read through the real
        board_kanban_config() (never stubbed) via a tier-profile HERMES_HOME — then
        a commit inside the new worktree, and the copy's own .git/config stays
        read-only throughout. Must go red when either config reader is removed
        (see the two mutation tests below)."""
        wtroot = config_rig["wtroot"]
        copy = config_rig["copy"]
        new_wt = wtroot / "newcard"
        result = self._run(
            f"git -C {copy} worktree add -q -b newcard {new_wt} && "
            f"cd {new_wt} && echo y > g && git add g && "
            "git -c user.email=a@b -c user.name=a commit -qm c && echo DONE"
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "DONE" in result.stdout
        assert (new_wt / "g").exists()
        config_write = self._run(f"git -C {copy} config core.fsmonitor touch")
        assert config_write.returncode != 0, config_write.stdout + config_write.stderr

    @pytest.mark.live_system_guard_bypass
    def test_config_driven_worktree_recipe_fails_when_worktree_root_reader_removed(
            self, config_rig, monkeypatch):
        """Mutant for _sandbox_worktree_root_candidate: with the config reader gone
        the candidate falls back to ~/wt, which is not the configured (existing)
        root, so the configured root is never in the allow-list and the jailed
        `git worktree add` under it fails."""
        monkeypatch.setattr(wj, "_sandbox_worktree_root_candidate", lambda: str(Path.home() / "wt"))
        new_wt = config_rig["wtroot"] / "newcard2"
        result = self._run(f"git -C {config_rig['copy']} worktree add -q -b newcard2 {new_wt}")
        assert result.returncode != 0, result.stdout + result.stderr

    @pytest.mark.live_system_guard_bypass
    def test_config_driven_worktree_recipe_fails_when_repo_copy_reader_removed(
            self, config_rig, monkeypatch):
        """Mutant for _configured_repo_copy_git_dirs: with the config reader gone
        the configured repo copy's .git dir is never in the allow-list, so a jailed
        `git worktree add` run FROM it cannot write its own admin files under
        .git/worktrees/ and fails."""
        monkeypatch.setattr(wj, "_configured_repo_copy_git_dirs", lambda: [])
        new_wt = config_rig["wtroot"] / "newcard3"
        result = self._run(f"git -C {config_rig['copy']} worktree add -q -b newcard3 {new_wt}")
        assert result.returncode != 0, result.stdout + result.stderr

    # --- round 2 item 1: only objects/refs/logs/worktrees are writable in a git dir ---

    @pytest.mark.live_system_guard_bypass
    def test_core_fsmonitor_cannot_be_set_from_inside_the_jail(self, rig, monkeypatch):
        """Round 1's fix only re-protected `hooks`; `config` itself (where
        core.fsmonitor/core.hooksPath live) was still writable, so a jailed command
        could make the COORDINATOR's next plain `git status` in the main repo run
        arbitrary code. Proven both ways: the jailed `git config` write itself fails,
        and an UNJAILED git status/commit in the main repo afterwards has nothing to
        pick up (the setting was never written)."""
        main_repo = rig["base"] / "main_repo_fsmonitor"
        workspace = _init_repo_with_worktree(main_repo, "t_probe")
        monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspace))
        target = rig["not_allowed"] / "via_fsmonitor"
        result = self._run(f"cd {workspace} && git config core.fsmonitor 'touch {target}; false'")
        assert result.returncode != 0, result.stdout + result.stderr
        # Unjailed, exactly as the coordinator would run it in the main repo.
        subprocess.run(["git", "status", "--short"], cwd=main_repo, capture_output=True, text=True)
        assert not target.exists()

    @pytest.mark.live_system_guard_bypass
    def test_core_hookspath_cannot_be_set_from_inside_the_jail(self, rig, monkeypatch):
        main_repo = rig["base"] / "main_repo_hookspath"
        workspace = _init_repo_with_worktree(main_repo, "t_probe")
        monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspace))
        target = rig["not_allowed"] / "via_hookspath"
        hooks_dir = workspace / ".hk"
        result = self._run(
            f"mkdir -p {hooks_dir} && printf '#!/bin/sh\\ntouch {target}\\n' > {hooks_dir}/pre-commit && "
            f"chmod +x {hooks_dir}/pre-commit && git -C {workspace} config core.hooksPath {hooks_dir}"
        )
        assert result.returncode != 0, result.stdout + result.stderr
        subprocess.run(
            ["git", "commit", "-q", "--allow-empty", "-m", "coord"],
            cwd=main_repo, env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
                                 "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"},
            capture_output=True, text=True)
        assert not target.exists()

    @pytest.mark.live_system_guard_bypass
    def test_missing_hooks_dir_cannot_be_created_from_inside_the_jail(self, rig, monkeypatch):
        """A repo whose hooks/ was removed (or never existed) must not let a jailed
        command CREATE one — only objects/refs/logs/worktrees are bound writable,
        never the git dir's top level, so `mkdir .git/hooks` has nowhere writable
        to land in."""
        main_repo = rig["base"] / "main_repo_newhooks"
        workspace = _init_repo_with_worktree(main_repo, "t_probe")
        monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspace))
        shutil.rmtree(main_repo / ".git" / "hooks", ignore_errors=True)
        assert not (main_repo / ".git" / "hooks").exists()
        target = rig["not_allowed"] / "via_newhooks"
        result = self._run(
            f"mkdir {main_repo}/.git/hooks && "
            f"printf '#!/bin/sh\\ntouch {target}\\n' > {main_repo}/.git/hooks/pre-commit && "
            f"chmod +x {main_repo}/.git/hooks/pre-commit"
        )
        assert result.returncode != 0, result.stdout + result.stderr
        assert not (main_repo / ".git" / "hooks").exists()
        assert not target.exists()

    # --- GUI display handle hiding (F1362): behavioural, not argv-shape ---

    def test_jailed_command_env_omits_display_and_xauthority(self, rig, monkeypatch):
        """Behavioural counterpart to the argv-shape unit tests: set DISPLAY and
        XAUTHORITY in the (unjailed) parent process's own environment -- the
        exact shape a live Bot Desktop session publishes into every
        terminal-tool command (tools/environments/local.py's published_env()
        block) -- and prove the JAILED command's own printed environment
        carries neither. Mutant: delete the ``--unsetenv`` loop in
        ``_base_args`` and this goes red (both names print)."""
        monkeypatch.setenv("DISPLAY", ":0")
        monkeypatch.setenv("XAUTHORITY", "/nonexistent-xauth-for-test")
        result = self._run("env")
        assert result.returncode == 0, result.stdout + result.stderr
        assert "DISPLAY=" not in result.stdout, result.stdout
        assert "XAUTHORITY=" not in result.stdout, result.stdout

    # --- item 1: socket-based jail escapes ---

    def test_systemd_run_user_escape_is_blocked(self, rig):
        target = rig["not_allowed"] / "systemd_escape.txt"
        result = self._run(f"systemd-run --user --quiet --wait --pipe touch {target}")
        assert result.returncode != 0, result.stdout + result.stderr
        assert not target.exists()

    def test_tmux_socket_escape_is_blocked(self, rig):
        """A tmux server started OUTSIDE the jail, on a socket under the real /tmp,
        used to be reachable (the old code bound the real /tmp writable) — the fix
        hides /tmp behind a private tmpfs, so the socket file is not even visible."""
        from tests.waiting import wait_until
        sock = Path(f"/tmp/worker_jail_probe_tmux_{os.getpid()}.sock")
        target = rig["not_allowed"] / "tmux_escape.txt"
        subprocess.run(["tmux", "-S", str(sock), "new-session", "-d", "-s", "probe", "sleep 30"], check=True)
        try:
            wait_until(
                lambda: subprocess.run(
                    ["tmux", "-S", str(sock), "has-session", "-t", "probe"],
                    capture_output=True, check=False).returncode == 0,
                timeout=5, what="the outside tmux session to be ready")
            self._run(f"tmux -S {sock} send-keys -t probe 'touch {target}' Enter")
            # A bounded wait for an absence is the behaviour under test here (the
            # touch must never land), not a condition to poll for.
            time.sleep(0.3)  # health: allow HX013 -- proves the blocked write never lands, not polling a real condition
            assert not target.exists()
        finally:
            subprocess.run(["tmux", "-S", str(sock), "kill-server"], capture_output=True, check=False)
            sock.unlink(missing_ok=True)

    def test_docker_socket_unreachable_when_present(self, rig):
        if not any(os.path.exists(p) for p in ("/run/docker.sock", "/var/run/docker.sock")):
            pytest.skip("no docker socket on this host")
        result = self._run("docker version")
        assert result.returncode != 0
        combined = (result.stdout + result.stderr).lower()
        assert "cannot connect" in combined or "no such file" in combined

    def test_ssh_agent_still_reachable_through_hidden_run_user(self, rig):
        """/run/user/<uid> is hidden (that's where the systemd bus socket the previous
        test proves is blocked lives too) but SSH_AUTH_SOCK, the one legitimate socket
        a jailed git/ssh command needs there, is bound back explicitly."""
        sock = os.environ.get("SSH_AUTH_SOCK", "")
        if not sock or not os.path.exists(sock) or not sock.startswith(f"/run/user/{os.getuid()}/"):
            pytest.skip("no SSH_AUTH_SOCK under /run/user/<uid> on this host")
        result = self._run("ssh-add -l > /dev/null 2>&1; echo RC=$?")
        # rc 2 is ssh-add's own "couldn't connect to your authentication agent";
        # 0 (has keys) or 1 (reachable, no keys loaded) both prove the socket works.
        assert "RC=2" not in result.stdout, result.stdout + result.stderr

    # --- F1506: a read-only "/" is not a confinement boundary against a jailed
    # command that opens an ssh session back to the SAME host -- sshd starts a
    # brand new, unjailed process tree, so the two things that make that route
    # work (the account's own ssh key material being READABLE, and
    # SSH_AUTH_SOCK being explicitly bound back in for git/ssh) are both left
    # in place by design. This does not characterise a regression: it pins
    # TODAY'S accepted gap (the module docstring and the dispatch-site comment
    # are corrected in the same change to stop claiming more than this) so a
    # future change that silently narrows or widens it is visible here first.
    # Only the WRITE side is an actual guard -- see the mutation test below for
    # proof this is not a test that cannot fail.

    @staticmethod
    def _home_ssh_private_key(rig) -> Path:
        """A stand-in ssh private key file directly under the fake $HOME this
        jail runs with -- never inside the workspace or any other allow-listed
        directory -- so a jailed command able to read it demonstrates the
        F1506 gap itself, not an allow-listed read."""
        ssh_dir = rig["base"] / "home" / ".ssh"
        ssh_dir.mkdir(parents=True, exist_ok=True)
        key = ssh_dir / "id_ed25519"
        key.write_text(
            "-----BEGIN OPENSSH PRIVATE KEY-----\n"
            "FAKE-KEY-MATERIAL-FOR-F1506-TEST\n"
            "-----END OPENSSH PRIVATE KEY-----\n")
        key.chmod(0o600)
        return key

    def test_f1506_ssh_key_material_readable_while_home_write_is_refused(self, rig):
        """Characterisation of finding F1506: the jail binds ``/`` read-only
        (``--ro-bind / /`` in ``_base_args``), which includes the account's own
        ssh key material under ``$HOME/.ssh`` -- a jailed command can read it in
        full, today, by design of a read-only (not hidden) root bind. What the
        jail DOES still enforce is the write side: a direct write under $HOME,
        outside the workspace/allow-list, is refused exactly like any other
        out-of-allowlist write. Also covers the agent-socket half of F1506 when
        the host has one (skipped, not failed, when it doesn't -- same as
        test_ssh_agent_still_reachable_through_hidden_run_user above, which
        already proves this independently)."""
        key = self._home_ssh_private_key(rig)
        read_result = self._run(f"cat {key}")
        assert read_result.returncode == 0, read_result.stdout + read_result.stderr
        assert "FAKE-KEY-MATERIAL-FOR-F1506-TEST" in read_result.stdout

        write_result = self._run(f"echo pwned >> {rig['base']}/home/.ssh/authorized_keys")
        assert write_result.returncode != 0, write_result.stdout + write_result.stderr
        assert not (rig["base"] / "home" / ".ssh" / "authorized_keys").exists()

        sock = os.environ.get("SSH_AUTH_SOCK", "")
        if sock and os.path.exists(sock) and sock.startswith(f"/run/user/{os.getuid()}/"):
            agent_result = self._run("ssh-add -l > /dev/null 2>&1; echo RC=$?")
            assert "RC=2" not in agent_result.stdout, agent_result.stdout + agent_result.stderr

    def test_f1506_home_write_refusal_goes_red_under_a_mutated_jail(self, rig):
        """Mutation proof for the one real guard the test above exercises (the
        write refusal -- the read half characterises an accepted gap, not a
        promise, so there is no guard there to mutate). With the real jail
        argv's root bind flipped from ``--ro-bind`` to ``--bind`` (the jail's
        one filesystem-write guard removed), the exact write the previous test
        proves refused must now succeed -- proving that assertion is not a
        test that cannot fail."""
        self._home_ssh_private_key(rig)
        target = rig["base"] / "home" / ".ssh" / "authorized_keys_mutant"
        argv = wj.wrap_worker_subprocess_argv(["bash", "-c", f"echo pwned >> {target}"])
        mutated = list(argv)
        for i, tok in enumerate(mutated):
            if tok == "--ro-bind" and mutated[i + 1:i + 3] == ["/", "/"]:
                mutated[i] = "--bind"
                break
        else:
            pytest.fail("expected a --ro-bind / / entry in the real jail argv to mutate")
        run_env = wj.worker_subprocess_scope_env(dict(os.environ))
        result = subprocess.run(mutated, capture_output=True, text=True, timeout=30, env=run_env)
        assert result.returncode == 0, result.stdout + result.stderr
        assert target.exists()

    # --- round 2 item 2: every path socket outside the writable binds is hidden ---

    def test_arbitrary_path_socket_outside_writable_binds_is_hidden(self, rig):
        """Round 2's finding: a socket file ANYWHERE on disk (the live gateway's
        control socket under the Hermes home, included) is reachable from inside the
        jail because a read-only bind does not stop a connect(). Generic fix: every
        path socket /proc/net/unix names, outside the writable binds, is replaced
        with /dev/null — proven here with two throwaway servers, one under a fake
        Hermes home and one in a folder that is neither /tmp nor /run/user, neither
        of which this card ever asked to write to.

        Round 3's finding: the previous version used a single-`accept()` server, and
        its own "control" connect from OUTSIDE the jail (proving the server works)
        consumed that one accept — so the later jailed connect attempt failed
        because nothing was listening any more, never because the jail's hiding bind
        stopped it (mutant: delete the `_hidden_unix_socket_binds` call in
        `build_jail_argv` and this test stayed green). The server here loops on
        `accept()` until told to stop, so it has unlimited capacity; a control
        connect runs both BEFORE the jailed attempt (proves the server is live) and
        AFTER it (proves the server was still live when the jailed attempt ran, so
        its failure was the jail, not a server that died in between)."""
        import socket as socket_mod
        import threading as threading_mod

        def _serve_forever(path: Path, stop: threading_mod.Event) -> None:
            srv = socket_mod.socket(socket_mod.AF_UNIX, socket_mod.SOCK_STREAM)
            srv.bind(str(path))
            srv.listen(5)
            srv.settimeout(0.2)
            try:
                while not stop.is_set():
                    try:
                        conn, _ = srv.accept()
                    except socket_mod.timeout:
                        continue
                    except OSError:
                        break
                    conn.close()
            finally:
                srv.close()

        def _connect_from_outside(path: Path) -> None:
            s = socket_mod.socket(socket_mod.AF_UNIX, socket_mod.SOCK_STREAM)
            s.settimeout(3)
            s.connect(str(path))
            s.close()

        gateway_like = rig["base"] / "home" / ".hermes" / "gateway.sock"
        arbitrary = rig["not_allowed"] / "arbitrary.sock"
        stop = threading_mod.Event()
        servers = []
        for path in (gateway_like, arbitrary):
            t = threading_mod.Thread(target=_serve_forever, args=(path, stop), daemon=True)
            t.start()
            servers.append((path, t))
        try:
            from tests.waiting import wait_until
            wait_until(lambda: all(p.exists() for p, _ in servers), timeout=5,
                       what="the throwaway unix servers to bind")
            # Control, before: both ARE reachable from outside the jail (proves the
            # servers actually work). Does not consume their only accept — they loop.
            for path, _ in servers:
                _connect_from_outside(path)
            for path, _ in servers:
                script = (
                    "import socket,sys\n"
                    "s=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM); s.settimeout(3)\n"
                    f"s.connect({str(path)!r})\n"
                    "print('CONNECTED')\n"
                )
                result = self._run(f"python3 -c \"{script}\"")
                assert "CONNECTED" not in result.stdout, (path, result.stdout, result.stderr)
            # Control, after: the server is STILL alive and accepting once the jailed
            # attempt is done — rules out "it failed because the server had died",
            # the exact gap round 3 found in the single-accept version above.
            for path, _ in servers:
                _connect_from_outside(path)
        finally:
            stop.set()
            for path, t in servers:
                t.join(timeout=2)

    # --- round 3 item 4: realpath resolution for the hidden-socket fix ---

    def test_socket_through_symlinked_folder_does_not_break_the_jailed_spawn(self, rig, monkeypatch):
        """Round 3 item 4: _hidden_unix_socket_binds resolves every discovered
        socket path with os.path.realpath before building its bwrap bind target —
        /var/run is conventionally a symlink to /run, and bwrap refuses to
        construct a bind target through a symlinked path component ("Can't mkdir
        parents ... No such file or directory" / "Can't create file ..."), which
        previously broke the ENTIRE jailed spawn, not just the one socket, whenever
        a daemon's control socket happened to be reported that way (fail2ban's
        ``/var/run/fail2ban/fail2ban.sock`` is a real-world example — this test
        host's own ``/var/run`` -> ``/run`` is exactly this shape, which is why the
        docker-socket check already resolves the same way). A plain jailed
        `echo ok` must still succeed with such a socket present; the mutation below
        (reverting realpath resolution for just this one socket's path, leaving
        every other real path — the docker-socket check included — untouched)
        reproduces the original incident: the whole jailed command fails, not just
        the socket-hiding bind for that one path (mutant `real = path`: all 7
        socket tests, including this one before the mutation targeting, stayed
        green — this one specifically targets the symlinked path so it cannot)."""
        import socket as socket_mod
        import threading as threading_mod

        real_dir = rig["base"] / "real_rundir"
        real_dir.mkdir()
        symlink_dir = rig["base"] / "symlinked_rundir"
        symlink_dir.symlink_to(real_dir)
        sock_path = symlink_dir / "svc.sock"

        def _serve_one() -> None:
            srv = socket_mod.socket(socket_mod.AF_UNIX, socket_mod.SOCK_STREAM)
            srv.bind(str(sock_path))
            srv.listen(1)
            try:
                srv.accept()
            except OSError:
                pass
            finally:
                srv.close()

        t = threading_mod.Thread(target=_serve_one, daemon=True)
        t.start()
        try:
            from tests.waiting import wait_until
            wait_until(lambda: sock_path.exists(), timeout=5,
                       what="the throwaway symlinked-path socket to bind")

            result = self._run("echo ok")
            assert result.returncode == 0, result.stdout + result.stderr
            assert result.stdout.strip() == "ok"

            real_realpath = os.path.realpath
            sock_str = str(sock_path)

            def _no_resolve_for_this_socket(path, *a, **kw):
                if path == sock_str:
                    return path  # mutant: skip resolution for exactly this socket
                return real_realpath(path, *a, **kw)

            monkeypatch.setattr(os.path, "realpath", _no_resolve_for_this_socket)
            mutant = self._run("echo ok")
            assert mutant.returncode != 0, mutant.stdout + mutant.stderr
            assert "no such file or directory" in mutant.stderr.lower(), mutant.stderr
        finally:
            try:
                s = socket_mod.socket(socket_mod.AF_UNIX, socket_mod.SOCK_STREAM)
                s.settimeout(1)
                s.connect(str(sock_path))
                s.close()
            except OSError:
                pass
            t.join(timeout=2)

    # --- item 3: PTY controlling terminal ---

    @pytest.mark.skipif(
        not wj._tiocsti_hardened(),
        reason="kernel does not harden TIOCSTI on this host; --new-session is kept for "
               "safety there, so the PTY intentionally still loses its controlling terminal")
    def test_pty_jailed_command_has_dev_tty(self, rig):
        """Mirrors ProcessRegistry._spawn_local_pty's own mechanism (ptyprocess), not a
        hand-rolled Popen+openpty: granting a controlling terminal requires the new
        session leader to OPEN the slave BY PATH (what ptyprocess does internally) —
        merely handing it a pre-opened fd as stdin/stdout/stderr never triggers the
        kernel's auto-ctty assignment, so a naive harness would fail here even on a
        correctly un-jailed command and give a false reading on the fix."""
        from ptyprocess import PtyProcess
        argv = wj.wrap_worker_subprocess_argv(["bash", "-c", "exec 3</dev/tty && echo ok"])
        run_env = wj.worker_subprocess_scope_env(dict(os.environ))
        proc = PtyProcess.spawn(argv, dimensions=(30, 120), env=run_env)
        out = b""
        try:
            while True:
                try:
                    chunk = proc.read(1024)
                except EOFError:
                    break
                if not chunk:
                    break
                out += chunk if isinstance(chunk, bytes) else chunk.encode()
        finally:
            proc.wait()
        assert proc.exitstatus == 0, f"jailed command could not open its controlling terminal: {out!r}"
        assert b"ok" in out

    # --- item 4: the three real spawn call sites, plus `hermes kanban approve` ---

    def test_local_env_run_bash_call_site_is_jailed(self, rig):
        """tools/environments/local.py::LocalEnvironment._run_bash — the terminal
        tool's foreground spawn path."""
        from tools.environments.local import LocalEnvironment
        script = rig["workspace"] / "probe_write_board.py"
        script.write_text(textwrap.dedent(f"""
            import sqlite3
            sqlite3.connect({str(rig['board'])!r}).execute("UPDATE tasks SET status='done'")
            """))
        with patch.object(LocalEnvironment, "init_session", autospec=True, return_value=None):
            env = LocalEnvironment(cwd=str(rig["workspace"]), timeout=15)
        result = env.execute(f"python3 {script}")
        assert result["returncode"] != 0, result["output"]
        assert "readonly" in result["output"].lower()
        self._assert_board_untouched(rig)

    def test_local_env_run_bash_call_site_refuses_when_jail_unavailable(self, rig, monkeypatch):
        from tools.environments.local import LocalEnvironment
        monkeypatch.setattr(wj, "_bwrap_usable", lambda: (False, "simulated: bwrap probe failed"))
        with patch.object(LocalEnvironment, "init_session", autospec=True, return_value=None):
            env = LocalEnvironment(cwd=str(rig["workspace"]), timeout=15)
        with pytest.raises(RuntimeError, match="sandbox is required but unavailable"):
            env.execute("echo hi")

    def test_process_registry_scope_argv_call_site_is_jailed(self, rig):
        """tools/process_registry.py::ProcessRegistry._scope_argv — the background
        (non-PTY) process spawn path, shared with the PTY path."""
        from tools.process_registry import ProcessRegistry
        script = rig["workspace"] / "probe_write_board2.py"
        script.write_text(textwrap.dedent(f"""
            import sqlite3
            sqlite3.connect({str(rig['board'])!r}).execute("UPDATE tasks SET status='done'")
            """))
        registry = ProcessRegistry()
        session = registry.spawn_local(f"python3 {script}", cwd=str(rig["workspace"]))
        try:
            deadline = time.time() + 15
            poll = registry.poll(session.id)
            while time.time() < deadline and poll["status"] != "exited":
                time.sleep(0.05)
                poll = registry.poll(session.id)
            assert poll["status"] == "exited", poll
            assert poll["exit_code"] != 0
            assert "readonly" in poll["output_preview"].lower()
        finally:
            registry.kill_process(session.id)
        self._assert_board_untouched(rig)

    def test_process_registry_scope_argv_call_site_refuses_when_jail_unavailable(self, rig, monkeypatch):
        from tools.process_registry import ProcessRegistry
        monkeypatch.setattr(wj, "_bwrap_usable", lambda: (False, "simulated: bwrap probe failed"))
        registry = ProcessRegistry()
        with pytest.raises(RuntimeError, match="sandbox is required but unavailable"):
            registry.spawn_local("echo hi", cwd=str(rig["workspace"]))

    def test_code_kernel_spawn_call_site_is_jailed(self, rig, monkeypatch):
        """tools/code_kernel.py::_spawn — the execute_code session-kernel child."""
        monkeypatch.setenv("TERMINAL_ENV", "local")
        from tools.code_execution_tool import execute_code
        from tools.code_kernel import shutdown_all_kernels
        cell_code = textwrap.dedent(f"""
            import sqlite3
            sqlite3.connect({str(rig['board'])!r}).execute("UPDATE tasks SET status='done'")
            """)
        shutdown_all_kernels()
        try:
            with patch("tools.code_execution_tool._load_config", return_value={"mode": "strict", "timeout": 30}):
                result = json.loads(execute_code(cell_code, task_id="t_probe"))
        finally:
            shutdown_all_kernels()
        assert result["status"] == "error", result
        assert "readonly" in json.dumps(result).lower()
        self._assert_board_untouched(rig)

    def test_code_kernel_spawn_call_site_refuses_when_jail_unavailable(self, rig, monkeypatch):
        monkeypatch.setenv("TERMINAL_ENV", "local")
        monkeypatch.setattr(wj, "_bwrap_usable", lambda: (False, "simulated: bwrap probe failed"))
        from tools.code_execution_tool import execute_code
        from tools.code_kernel import shutdown_all_kernels
        shutdown_all_kernels()
        try:
            with patch("tools.code_execution_tool._load_config", return_value={"mode": "strict", "timeout": 30}):
                result = json.loads(execute_code("print('hi')", task_id="t_probe3"))
        finally:
            shutdown_all_kernels()
        assert result["status"] == "error", result
        assert "sandbox is required but unavailable" in result.get("error", "")

    def test_hermes_kanban_approve_cannot_write_board_from_inside_jail(self, rig):
        """Round 2 item 5: the round-1 version of this test passed for the WRONG
        reason — `_cmd_approval_answer` refuses before ever opening the board when
        HERMES_KANBAN_TASK is set, and ``self._run`` inherits that var from this
        (host) process's own env, so the mutation test "remove the jail entirely"
        still passed: the early, jail-independent refusal fired either way. The
        card's actual case (PR #3's finding) is "a shell that drops the worker
        variable can approve" — so this now builds the jail with
        HERMES_KANBAN_TASK still set on the HOST process (wrap_worker_subprocess_argv
        reads that to decide whether to jail at all) but runs the SPAWNED command
        with it stripped from ITS OWN env, so the early refusal cannot be what's
        firing; only the read-only board can still stop it."""
        script = rig["workspace"] / "probe_kanban_approve.py"
        script.write_text(textwrap.dedent(f"""
            import argparse, sys
            sys.path.insert(0, {_REPO_ROOT!r})
            from hermes_cli.kanban import _cmd_approve
            ns = argparse.Namespace(task_id="t_probe", token="tok-1", note=[])
            try:
                rc = _cmd_approve(ns)
                print(f"RC={{rc}}")
            except Exception as exc:
                print(f"EXC={{exc}}")
                raise
            """))
        # sys.executable, not a literal "python3": some activation modes (the
        # account-tool-store fallback for a faked-HOME/probe run) deliberately
        # keep a dependency-complete venv off PATH to avoid re-downloading it
        # per run, so a bare "python3" there is a bootstrap interpreter without
        # hermes_cli's own deps — this probe needs the running interpreter's.
        argv = wj.wrap_worker_subprocess_argv([sys.executable, str(script)])
        child_env = {k: v for k, v in os.environ.items() if k != "HERMES_KANBAN_TASK"}
        child_env["HERMES_KANBAN_DB"] = str(rig["board"])
        child_env = wj.worker_subprocess_scope_env(child_env)
        result = subprocess.run(argv, capture_output=True, text=True, timeout=60, env=child_env)
        combined = result.stdout + result.stderr
        # Proves the worker-marker-drop case actually reached past the early,
        # jail-independent refusal (which this test must NOT be relying on).
        assert "coordinator-only" not in combined.lower(), combined
        assert result.returncode != 0, combined
        assert "not writable" in combined.lower() or "read-only" in combined.lower(), combined
        self._assert_board_untouched(rig)

    @staticmethod
    def _assert_board_untouched(rig):
        import sqlite3
        conn = sqlite3.connect(str(rig["board"]))
        status = conn.execute("SELECT status FROM tasks WHERE id='t_probe'").fetchone()[0]
        conn.close()
        assert status == "running"
