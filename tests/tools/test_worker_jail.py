"""Tests for the dispatcher-owned worker subprocess jail (tools/worker_jail.py).

Two layers:
  - argv-construction unit tests: no real bwrap needed, run everywhere.
  - a live probe through the real spawn path (build_jail_argv / wrap_worker_subprocess_argv),
    skipped when bwrap or unprivileged user namespaces are not usable on this host.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from tools import worker_jail as wj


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
        "hermes_cli.config_effective.load_user_config_effective",
        lambda: {"kanban": {"sandbox_workers": False}})
    assert wj.jail_required() is False


def test_config_switch_on_by_default(monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test")
    monkeypatch.delenv("HERMES_KANBAN_NO_SANDBOX", raising=False)
    monkeypatch.setattr(
        "hermes_cli.config_effective.load_user_config_effective", lambda: {})
    assert wj._sandbox_switch_enabled() is True


def test_unreadable_config_fails_toward_jailing(monkeypatch):
    def _boom():
        raise RuntimeError("config backend down")
    monkeypatch.setattr("hermes_cli.config_effective.load_user_config_effective", _boom)
    assert wj._sandbox_switch_enabled() is True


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


# --- argv shape ---

def test_build_jail_argv_shape(monkeypatch, tmp_path):
    wj.reset_probe_cache()
    monkeypatch.setattr(wj, "_bwrap_usable", lambda: (True, ""))
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/bwrap" if name == "bwrap" else None)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspace))
    argv = wj.build_jail_argv(["bash", "-c", "true"])
    assert argv[0] == "/usr/bin/bwrap"
    assert "--ro-bind" in argv and argv[argv.index("--ro-bind") + 1: argv.index("--ro-bind") + 3] == ["/", "/"]
    assert "--die-with-parent" not in argv
    # The workspace is bound writable (--bind, not --ro-bind) after the root ro-bind.
    bind_idxs = [i for i, a in enumerate(argv) if a == "--bind"]
    bound_pairs = {(argv[i + 1], argv[i + 2]) for i in bind_idxs}
    assert (str(workspace.resolve()), str(workspace.resolve())) in bound_pairs
    assert argv[-4] == "--"
    assert argv[-3:] == ["bash", "-c", "true"]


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


# --- live probe: real bwrap, temp board, temp home, through the real spawn path ---

def _bwrap_really_usable() -> bool:
    wj.reset_probe_cache()
    usable, _ = wj._bwrap_usable()
    wj.reset_probe_cache()
    return usable


requires_real_bwrap = pytest.mark.skipif(
    not _bwrap_really_usable(), reason="bwrap/unprivileged user namespaces not usable on this host")


@requires_real_bwrap
class TestLiveJailProbe:
    """Builds a fake HOME + fake board + fake workspace OUTSIDE /tmp (which the jail
    always leaves writable for ordinary tool compatibility — see writable_allowlist),
    then runs real commands through wrap_worker_subprocess_argv exactly as the
    terminal tool / execute_code kernel do."""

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

    def _run(self, shell_cmd: str) -> subprocess.CompletedProcess:
        argv = wj.wrap_worker_subprocess_argv(["bash", "-c", shell_cmd])
        return subprocess.run(argv, capture_output=True, text=True, timeout=30)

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

    def test_git_commit_in_workspace_worktree_succeeds(self, rig):
        cmd = (
            f"cd {rig['workspace']} && git init -q && "
            f"git config user.email t@example.com && git config user.name t && "
            f"git commit -q --allow-empty -m probe && git log --oneline -1"
        )
        result = self._run(cmd)
        assert result.returncode == 0, result.stdout + result.stderr
        assert "probe" in result.stdout
