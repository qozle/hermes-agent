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

import os
from pathlib import Path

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


def _make_fake_worktree(main_repo: Path, name: str) -> tuple[Path, Path]:
    """Build a synthetic (non-real-git) worktree + main-repo pair matching the
    exact shape a real ``git worktree add`` creates (back-link, commondir, the
    common dir's ``objects/`` marker) — the identical helper
    tests/tools/test_worker_jail.py uses to exercise
    ``_worktree_common_gitdir`` without shelling out to git. Returns
    (workspace, common) — the project-linked task's own worktree checkout and
    the main repo's real ``.git``."""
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
    return workspace, common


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


class TestWorktreeGitFolderWriteConfinement:
    """Round 1 review finding: the writable allow-list includes a worktree
    card's main-repo ``.git`` (its own worktree common dir — see
    ``writable_allowlist_pairs``) as an IN-SCOPE directory, but the command
    jail (``build_jail_argv``) only ever binds that git folder's
    ``objects``/``refs``/``logs``/``worktrees`` subdirs writable — never its
    ``hooks``/``config`` (a writable hooks folder runs code on the
    coordinator's next unjailed git command in the same repo). Before this
    fix, ``confined_write_refusal`` checked only "is this real path under some
    in-scope directory" and so allowed a write anywhere inside that whole git
    folder, hooks and config included — wider than what a jailed subprocess
    spawn could ever touch in the same repo.
    """

    def test_write_into_main_repo_git_hooks_from_worktree_workspace_is_refused(self, tmp_path, monkeypatch):
        main_repo = tmp_path / "repo"
        workspace, common = _make_fake_worktree(main_repo, "t_test")
        _dispatcher_owned_worker_env(monkeypatch, workspace)
        hooks_target = common / "hooks" / "post-checkout"

        result = _ops(workspace).write_file(str(hooks_target), "#!/bin/sh\necho pwned\n")

        assert result.error
        assert not hooks_target.exists()

    def test_write_under_main_repo_git_refs_from_worktree_workspace_still_succeeds(self, tmp_path, monkeypatch):
        """Control: refs IS one of the subdirs a real commit writes, so it must
        stay allowed — the fix narrows the in-scope git folder down to exactly
        what the jail itself binds, it does not remove the folder from scope."""
        main_repo = tmp_path / "repo"
        workspace, common = _make_fake_worktree(main_repo, "t_test")
        _dispatcher_owned_worker_env(monkeypatch, workspace)
        refs_target = common / "refs" / "heads" / "some-branch"

        result = _ops(workspace).write_file(str(refs_target), "deadbeef\n")

        assert not result.error
        assert refs_target.read_text(encoding="utf-8") == "deadbeef\n"


class TestWriteConfinementAgainstPostCheckSwap:
    """Round 2 security review finding: ``confined_write_refusal`` resolved the
    target once and ``file_operations_native.atomic_write`` re-resolved it again
    independently, so a jailed BACKGROUND command (itself confined to the
    workspace, so it needs no privilege the jail withholds) that swaps a
    directory component for a symlink between the two steps sent the write
    outside the allow-list. The fix pins the approved directory with an open
    descriptor before the SECOND (authoritative) confinement call ever runs, and
    performs the actual write through that descriptor by basename only — so a
    swap performed the instant after that call approves can no longer redirect
    anything: the write still lands on the inode the check judged, or fails
    outright once that inode has been unlinked, but it can never land outside.

    The test below monkeypatches ``confined_write_refusal`` at the module
    level, so the swap happens on the FIRST call it sees — the cheap EARLY
    gate in ``ShellFileOperations._atomic_write``, which runs before
    ``file_operations_native.atomic_write`` ever opens a descriptor. By the
    time the authoritative (descriptor-pinned) call happens, the directory has
    already been replaced by a symlink, so ``os.open(parent, O_DIRECTORY)``
    itself resolves through it and pins the OUTSIDE directory; the
    authoritative check then judges a path that already reads "outside" and
    refuses for that reason alone. That proves "a second check exists, and a
    swap landing before it is still caught" — not the stronger claim the
    descriptor pinning exists for: that a swap landing AFTER the authoritative
    check has already approved the pinned path cannot redirect the write.
    ``test_write_does_not_escape_when_swap_lands_after_authoritative_check_approves``
    below drives the primitive directly, with exactly one ``confine`` call, to
    exercise that case on its own: a mutant that reverts only the dir_fd
    mechanism (keeps the ``confine(...)`` call itself, puts the
    stat/open/replace/unlink calls back to plain path form) still passes the
    test here unchanged, but fails that one.
    """

    def test_write_does_not_escape_when_swap_lands_between_approval_and_write(self, tmp_path, monkeypatch):
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        _dispatcher_owned_worker_env(monkeypatch, workspace)
        target_dir = workspace / "d"
        target_dir.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()

        from tools import worker_jail
        real_confined_write_refusal = worker_jail.confined_write_refusal
        calls = {"n": 0}

        def _stub(path):
            calls["n"] += 1
            refusal = real_confined_write_refusal(path)
            # Swap right after the REAL check computed its answer (matching the
            # review's own deterministic repro: check, then swap, then write),
            # guarded so a second invocation on an already-swapped target does
            # not raise (``d`` is a symlink by then, not a plain directory).
            if target_dir.is_dir() and not target_dir.is_symlink():
                target_dir.rmdir()
                target_dir.symlink_to(outside)
            return refusal

        monkeypatch.setattr(worker_jail, "confined_write_refusal", _stub)

        result = _ops(workspace).write_file(str(target_dir / "pwned.txt"), "ESCAPED\n")

        assert result.error
        assert not (outside / "pwned.txt").exists()
        assert not list(outside.iterdir())
        assert calls["n"] >= 1

    def test_write_does_not_escape_when_swap_lands_after_authoritative_check_approves(self, tmp_path, monkeypatch):
        """The case the test above does not reach: the swap happens strictly
        AFTER the authoritative (descriptor-pinned) confinement call has
        already approved, proven by driving ``file_operations_native.atomic_write``
        directly with a single ``confine`` stub (no early gate in the way, so
        there is only one confinement call to swap around). The stub calls
        the REAL ``confined_write_refusal`` first — while the target directory
        is still real and resolves inside the workspace, so it approves —
        only THEN performs the swap, and returns that already-computed (now
        stale) approval: exactly the window the descriptor pinning in
        ``_confined_atomic_write`` exists to close.

        Red on a mutant that reverts only the dir_fd mechanism (keeps the
        ``confine(...)`` call on its own line, puts the
        stat/open/replace/unlink calls back to plain path form): with that
        mutant the write below addresses ``parent`` as a path string, which
        the swap has by then turned into a symlink pointing at ``outside`` —
        landing the bytes there.
        """
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        _dispatcher_owned_worker_env(monkeypatch, workspace)
        target_dir = workspace / "d2"
        target_dir.mkdir()
        outside = tmp_path / "outside2"
        outside.mkdir()
        target = target_dir / "pwned.txt"

        from tools import file_operations_native, worker_jail

        def _stub(path):
            refusal = worker_jail.confined_write_refusal(path)
            if target_dir.is_dir() and not target_dir.is_symlink():
                target_dir.rmdir()
                target_dir.symlink_to(outside)
            return refusal

        result = file_operations_native.atomic_write(str(target), b"ESCAPED\n", confine=_stub)

        assert not (outside / "pwned.txt").exists()
        assert not list(outside.iterdir())
        # The authoritative check approved the descriptor it actually pinned
        # (the real directory, before the swap); the write may land there —
        # now unreachable by any path, since that name has been replaced by
        # the symlink — or fail outright, but it must never reach `target`,
        # which (after the swap) names the symlink's OUTSIDE destination.
        assert not target.exists()
        assert result is None or isinstance(result, str)


class TestConfinedWriteReadbackFailureFailsClosed:
    """Round 2 security review item 2: ``_confined_atomic_write`` reads the
    pinned directory's own canonical path back from ``/proc/self/fd`` so the
    authoritative ``confine`` call judges the descriptor's real target, never
    the literal (possibly stale) *path* argument. Before this fix, a failed
    read-back fell back to judging that stale string instead — reachability is
    nil on this deployment (``/proc`` is mounted for the worker process, and
    ``jail_required()`` is Linux-only), but it is the one line the whole
    mechanism rests on, so a hypothetical failure there must refuse the write,
    not silently trust the value the pinning exists to not trust.
    """

    def test_readback_failure_is_refused_not_silently_trusted(self, tmp_path, monkeypatch):
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        _dispatcher_owned_worker_env(monkeypatch, workspace)
        target = workspace / "x.txt"

        from tools import file_operations_native

        real_readlink = os.readlink

        def _raising_readlink(path, *a, **kw):
            if isinstance(path, str) and path.startswith("/proc/self/fd/"):
                raise OSError("stubbed /proc/self/fd read-back failure")
            return real_readlink(path, *a, **kw)

        monkeypatch.setattr(os, "readlink", _raising_readlink)

        # confine=lambda p: None always approves -- proving the refusal below
        # comes from the fail-closed read-back branch itself, not from the
        # confinement decision.
        result = file_operations_native.atomic_write(str(target), b"data\n", confine=lambda p: None)

        assert result
        assert not target.exists()
