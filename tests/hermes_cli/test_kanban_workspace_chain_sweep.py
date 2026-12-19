"""Deferred workspace cleanup across completion chains longer than one hop.

Regression for the gap where ``_cleanup_workspace``'s active-children defer
branch returned without running the parent sweep: in a chain A -> B -> C, B
completing while C is still open must still free A once A's only child (B)
is terminal. The branch is shared by every removable workspace kind, so both
``scratch`` and ``worktree`` chains are covered here (#33774).
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_workspace as kbw


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _git(*args: str, cwd: str | None = None) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, f"git {' '.join(args)} failed: {result.stderr}"
    return result.stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A project repo with a remote whose history is fully pushed."""
    origin = tmp_path / "origin.git"
    _git("init", "--bare", str(origin))
    project = tmp_path / "project"
    _git("clone", str(origin), str(project))
    _git("-C", str(project), "config", "user.email", "t@example.com")
    _git("-C", str(project), "config", "user.name", "t")
    (project / "README.md").write_text("hello\n", encoding="utf-8")
    _git("-C", str(project), "add", "README.md")
    _git("-C", str(project), "commit", "-m", "init")
    _git("-C", str(project), "push", "origin", "HEAD")
    return project


def _make_worktree(repo: Path, task_id: str, branch: str | None = None) -> Path:
    target = repo / ".worktrees" / task_id
    kbw._ensure_git_worktree(repo, target, branch or f"wt/{task_id}")
    return target


def _worktree_task(conn, repo: Path, title: str = "wt-task") -> tuple[str, Path]:
    tid = kb.create_task(conn, title=title, assignee="worker")
    wt = _make_worktree(repo, tid)
    with kb.write_txn(conn):
        conn.execute(
            "UPDATE tasks SET workspace_kind='worktree', workspace_path=?, "
            "branch_name=? WHERE id=?",
            (str(wt), f"wt/{tid}", tid),
        )
    return tid, wt


def _run_to_done(conn, tid):
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status='ready' WHERE id=?", (tid,))
    assert kb.claim_task(conn, tid, claimer="worker") is not None
    assert kb.complete_task(conn, tid, summary="done")


def _scratch_ws(conn, task_id):
    ws = kbw.resolve_workspace(kb.get_task(conn, task_id))
    kbw.set_workspace_path(conn, task_id, ws)
    return ws


def test_chain_middle_completion_with_open_child_sweeps_grandparent(kanban_home):
    """A -> B -> C: B completes while C is still open. B's own dir must wait for
    C, but A (done, only child B now terminal) must be removed. Before the fix
    the defer branch returned without the parent sweep and A leaked forever."""
    with kbc.connect() as conn:
        a = kb.create_task(conn, title="build")
        b = kb.create_task(conn, title="review")
        c = kb.create_task(conn, title="round 1 fixes")
        kb.link_tasks(conn, a, b)
        kb.link_tasks(conn, b, c)
        a_ws, b_ws = _scratch_ws(conn, a), _scratch_ws(conn, b)

        kb.complete_task(conn, a, result="handoff")
        assert a_ws.exists(), "A deferred while B is open"

        kb.complete_task(conn, b, result="changes requested")
        assert b_ws.exists(), "B deferred while C is open"
        assert not a_ws.exists(), "A must be swept once its only child B is done"


def test_parent_sweep_failure_is_logged_not_silent(kanban_home, monkeypatch, caplog):
    """An error inside the deferred parent sweep never blocks completion, and
    it leaves a warning instead of vanishing."""
    def boom(*_a, **_k):
        raise RuntimeError("sweep exploded")

    monkeypatch.setattr(kbw, "_is_terminal_task", boom)
    with kbc.connect() as conn:
        a = kb.create_task(conn, title="build")
        b = kb.create_task(conn, title="fix")
        kb.link_tasks(conn, a, b)
        _scratch_ws(conn, a)
        _scratch_ws(conn, b)
        kb.complete_task(conn, a, result="x")
        with caplog.at_level("WARNING"):
            assert kb.complete_task(conn, b, result="y")
    assert "Deferred parent workspace cleanup failed" in caplog.text
    assert "sweep exploded" in caplog.text


def test_worktree_chain_middle_completion_sweeps_grandparent(
    kanban_home: Path, repo: Path
) -> None:
    """Same chain gap, worktree kind: a mutant that adds the sweep call only
    for non-worktree kinds (the defer branch is shared by every removable
    kind) fails this test even though every other worktree test stays green."""
    with kbc.connect_closing() as conn:
        a, a_wt = _worktree_task(conn, repo, title="build")
        b, b_wt = _worktree_task(conn, repo, title="review")
        c = kb.create_task(conn, title="round 1 fixes", assignee="worker")
        kb.link_tasks(conn, a, b)
        kb.link_tasks(conn, b, c)

        _run_to_done(conn, a)
        assert a_wt.is_dir()

        _run_to_done(conn, b)
        assert b_wt.is_dir(), "B deferred while C open"
        assert not a_wt.exists(), "A swept once B is done"

        _run_to_done(conn, c)
        assert not b_wt.exists(), "B swept once C is done"
