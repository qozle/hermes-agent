"""Confinement of in-process file-tool writes (write_file/patch) to a
dispatcher-owned worker's own writable allow-list.

Finding: tools/worker_jail.py's command jail wraps every COMMAND a dispatcher-owned
kanban worker's terminal tool spawns, but tools/file_operations.py's write path
(``_atomic_write`` -> ``file_operations_native.atomic_write``, or the shell-script
fallback) never went near it: ``atomic_write`` writes through a symlink by design
and ``_native_path`` only joins a relative path against cwd — neither checked
against anything, so a dispatched worker's ``write_file``/``patch`` could create or
replace any file the account owns.

These tests drive a real ``ShellFileOperations``/``LocalEnvironment`` (no mocked
write primitives) with the real dispatcher env vars (``HERMES_KANBAN_TASK`` +
``HERMES_KANBAN_WORKSPACE``) set, so a regression that drops the check — or checks
the literal path before resolving a symlink/``..`` — shows up as a real file
landing outside the workspace, not a changed mock call.

The worker jail is Linux-only (bwrap; see tools/worker_jail.py's own module
docstring), so ``jail_required()`` can only be True on a real Linux host — this
whole module tests that Linux-only subsystem.
"""
from __future__ import annotations

import pytest

from tools.environments.local import LocalEnvironment
from tools.file_operations import ShellFileOperations

pytestmark = pytest.mark.platforms("linux")


def _dispatcher_owned_worker_env(monkeypatch, workspace) -> None:
    """Simulate the real dispatcher's env for a kanban worker process: sandboxing
    on (default), no escape hatch, board config read stubbed to its own default
    (same technique tests/tools/test_worker_jail.py uses), workspace pointed at
    *workspace* — the one directory this "card" may write to."""
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test")
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspace))
    monkeypatch.delenv("HERMES_KANBAN_NO_SANDBOX", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_SANDBOX_RW", raising=False)
    monkeypatch.delenv("TMPDIR", raising=False)
    monkeypatch.delenv("TMP", raising=False)
    monkeypatch.delenv("TEMP", raising=False)
    monkeypatch.setattr("hermes_cli.kanban_db.board_kanban_config", dict)


def _ops(workspace) -> ShellFileOperations:
    env = LocalEnvironment(cwd=str(workspace))
    return ShellFileOperations(env, cwd=str(workspace))


class TestDispatcherOwnedWorkerWriteConfinement:
    def test_write_file_outside_workspace_is_refused(self, tmp_path, monkeypatch):
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        _dispatcher_owned_worker_env(monkeypatch, workspace)
        outside = tmp_path / "outside" / "target.txt"
        outside.parent.mkdir()

        result = _ops(workspace).write_file(str(outside), "malicious content\n")

        assert result.error
        assert str(outside) in result.error
        assert not outside.exists()

    def test_patch_through_symlink_escaping_workspace_is_refused(self, tmp_path, monkeypatch):
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        _dispatcher_owned_worker_env(monkeypatch, workspace)
        outside_target = tmp_path / "outside_target.txt"
        outside_target.write_text("original\n", encoding="utf-8")
        link = workspace / "link.txt"
        link.symlink_to(outside_target)

        result = _ops(workspace).patch_replace(str(link), "original", "pwned")

        assert result.error
        assert outside_target.read_text(encoding="utf-8") == "original\n"

    def test_write_and_patch_inside_workspace_still_succeed(self, tmp_path, monkeypatch):
        """Control: the same two calls, same dispatcher-owned worker context,
        targeting a path genuinely inside the workspace — must still work,
        byte for byte."""
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        _dispatcher_owned_worker_env(monkeypatch, workspace)
        target = workspace / "inside.txt"
        ops = _ops(workspace)

        write_result = ops.write_file(str(target), "hello\n")
        assert not write_result.error
        assert target.read_bytes() == b"hello\n"

        patch_result = ops.patch_replace(str(target), "hello", "world")
        assert not patch_result.error
        assert target.read_bytes() == b"world\n"

    def test_outside_dispatcher_owned_worker_process_unaffected(self, tmp_path, monkeypatch):
        """No HERMES_KANBAN_TASK at all: jail_required() is False and the file
        tools behave exactly as before this change — a write outside any
        "workspace" notion still succeeds, same as an ordinary (non-card)
        session using these same tools."""
        monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        outside = tmp_path / "outside.txt"

        result = _ops(workspace).write_file(str(outside), "fine\n")

        assert not result.error
        assert outside.read_bytes() == b"fine\n"
