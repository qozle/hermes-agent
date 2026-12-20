"""``reassign_task(..., reclaim_first=True)`` must not report a post-reclaim race as
"unknown id, or still running" (t_3e216b70, finding 2).

Before the fix, when ``reclaim_task`` had already committed (releasing the previous
worker's claim and signalling it) and a NEW dispatcher claim landed before this
function's own ``assign_task`` write, ``assign_task`` raised ``RuntimeError`` and the
bare ``except RuntimeError: return False`` swallowed it — identical to the case where
``reclaim_first`` was never used and nothing happened at all. A caller (the CLI, the
dashboard's ``/reassign`` route) rendering that ``False`` as "unknown id, or still
running" tells a human nothing happened while a worker has already been killed. The
comment beside the old ``return False`` ("still running, reclaim_first False") also
named the wrong condition, since this path is reached with ``reclaim_first=True``.

Proven red against dev (the race is swallowed as bare ``False``, indistinguishable
from "still running, no reclaim attempted") and green after (a race following a
committed reclaim re-raises with a message naming what happened; the genuine
no-reclaim-attempted case still returns bare ``False``).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd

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


def test_race_after_committed_reclaim_raises_instead_of_bare_false(conn, monkeypatch):
    """Acceptance #2: force assign_task to raise RuntimeError AFTER reclaim_task has
    really committed (a new claim landed in between) — the caller must get a message
    distinguishing it from "unknown id, or still running", never a bare False."""
    terminate_calls: list[tuple] = []
    monkeypatch.setattr(
        kb, "_terminate_reclaimed_worker",
        lambda *a, **k: terminate_calls.append((a, k)) or {"terminated": True, "termination_attempted": True},
    )

    tid = _claimed_running_task(conn)

    real_reclaim_task = kb.reclaim_task
    reclaim_results: list[bool] = []

    def spy_reclaim_task(*a, **k):
        result = real_reclaim_task(*a, **k)
        reclaim_results.append(result)
        return result

    monkeypatch.setattr(kb, "reclaim_task", spy_reclaim_task)

    def fake_assign_task(*a, **k):
        # Simulate the race: a fresh dispatcher claim landed between reclaim_task's
        # commit and this call, so assign_task finds the row running again.
        raise RuntimeError(f"cannot reassign {tid}: currently running (claimed).")

    monkeypatch.setattr(kb, "assign_task", fake_assign_task)

    with pytest.raises(RuntimeError) as exc_info:
        kb.reassign_task(conn, tid, GOOD_PROFILE_NAME, reclaim_first=True)

    assert reclaim_results == [True], "reclaim_task must have actually committed before the race"
    msg = str(exc_info.value)
    assert "unknown id" not in msg, msg
    assert "still running" not in msg.lower() or "terminated" in msg.lower(), msg
    assert tid in msg
    assert "terminated" in msg.lower() or "already" in msg.lower()

    # reclaim_task's own commit (claim released) is real and must not be undone by
    # the exception — only assign_task's write failed.
    after = _row(conn, tid)
    assert after["claim_lock"] is None
    assert after["status"] != "running"


def test_still_running_no_reclaim_attempted_stays_bare_false(conn):
    """Mirror: the genuine "nothing was touched" case (reclaim_first=False, task
    really is running+claimed) must keep returning bare False, not raise.

    GATE: no-fail-at-base — this path (reclaim_first=False) is untouched by the
    fix, which only changes what happens when assign_task raises AFTER
    reclaim_task has committed. This test guards against a future regression
    that makes the untouched case raise too; it is expected to pass identically
    at base and head.
    """
    tid = _claimed_running_task(conn)
    before = _row(conn, tid)
    assert before["status"] == "running"

    assert kb.reassign_task(conn, tid, GOOD_PROFILE_NAME, reclaim_first=False) is False

    after = _row(conn, tid)
    assert after["status"] == "running"
    assert after["claim_lock"] == before["claim_lock"]
    assert after["assignee"] == before["assignee"]


def test_valid_reclaim_first_happy_path_still_reassigns(conn, monkeypatch):
    """No regression: the ordinary reclaim_first=True success path (no race) still
    reclaims and reassigns, returning True.

    GATE: no-fail-at-base — this is the non-race happy path, unaffected by the
    fix (the fix only changes behaviour when assign_task raises a RuntimeError
    after a committed reclaim). It guards against a future regression breaking
    the ordinary success path and is expected to pass identically at base and
    head.
    """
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
    assert after["assignee"] == GOOD_PROFILE_NAME
    assert len(terminate_calls) == 1
