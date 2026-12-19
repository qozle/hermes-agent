"""reassign_task(..., reclaim_first=True) must validate the profile name BEFORE doing
anything destructive (#F2197). Before the fix it called reclaim_task first — which signals
the running worker and commits the claim release — and only then let assign_task's
_canonical_assignee reject the name; the raise was a bare ValueError that reassign_task's
own ``except RuntimeError`` never caught, so it propagated to the caller with the live
worker already killed and its claim already released.

Proven red against dev 9c11ff76 (today it reclaims before refusing) and green after
(validation runs first; a refused name never reaches reclaim_task at all).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd

# Same shape of refusal the dashboard-route finding (#F1968) used: validate_profile_name
# (via normalize_profile_name) rejects an embedded newline.
BAD_PROFILE_NAME = "a\nb"
GOOD_PROFILE_NAME = "other-worker"


@pytest.fixture
def conn(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    with kbc.connect() as c:
        yield c


def _claimed_running_task(conn) -> str:
    """A real running+claimed task row with a worker_pid the test owns."""
    tid = kb.create_task(conn, title="live", assignee="worker")
    assert kb.claim_task(conn, tid, claimer=kb._claimer_id()) is not None
    kbd._set_worker_pid(conn, tid, 999999)  # a pid this test owns, not a real process
    return tid


def _row(conn, tid):
    return conn.execute(
        "SELECT status, claim_lock, worker_pid, assignee FROM tasks WHERE id = ?", (tid,),
    ).fetchone()


def test_refused_profile_leaves_task_running_and_claimed_and_signals_nothing(conn, monkeypatch):
    """Acceptance #1: a reassign with a refused name must not reclaim first."""
    terminate_calls: list[tuple] = []
    # Stand-in for "signal_fn": if reclaim_task ever ran, it reaches this exact name
    # (kanban_db.py imports it as a module global and calls it unqualified), so a real
    # os.kill never fires here even on the pre-fix (red) path where reclaim_task does run.
    monkeypatch.setattr(
        kb, "_terminate_reclaimed_worker",
        lambda *a, **k: terminate_calls.append((a, k)) or {"terminated": False, "termination_attempted": False},
    )

    tid = _claimed_running_task(conn)
    before = _row(conn, tid)
    assert before["status"] == "running"
    assert before["claim_lock"] is not None
    assert before["worker_pid"] == 999999

    with pytest.raises(ValueError):
        kb.reassign_task(conn, tid, BAD_PROFILE_NAME, reclaim_first=True)

    after = _row(conn, tid)
    assert after["status"] == "running"
    assert after["claim_lock"] == before["claim_lock"]
    assert after["worker_pid"] == before["worker_pid"]
    assert after["assignee"] == before["assignee"]
    assert terminate_calls == [], "a refused profile name must never reach the reclaim/signal path"


def test_valid_profile_with_reclaim_first_still_reclaims_and_reassigns(conn, monkeypatch):
    """Mirror of the above: the happy path is unaffected by validating first."""
    terminate_calls: list[tuple] = []
    monkeypatch.setattr(
        kb, "_terminate_reclaimed_worker",
        lambda *a, **k: terminate_calls.append((a, k)) or {"terminated": True, "termination_attempted": True},
    )

    tid = _claimed_running_task(conn)
    assert kb.reassign_task(conn, tid, GOOD_PROFILE_NAME, reclaim_first=True) is True

    after = _row(conn, tid)
    assert after["status"] != "running"
    assert after["claim_lock"] is None
    assert after["worker_pid"] is None
    assert after["assignee"] == GOOD_PROFILE_NAME
    assert len(terminate_calls) == 1, "reclaim_first must still reclaim (and signal) for a valid name"
