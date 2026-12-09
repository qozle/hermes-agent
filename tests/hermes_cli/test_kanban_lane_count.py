"""Generic lanes: ``kanban.lane_count`` lanes that take any repo's card.

The owner, 2026-12-08: every lane holds every repo; each lane still holds 1 Opus or 2 Sonnet
workers, and cards of one repo still wait on each other through their links.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from typing import Any

import pytest

COST = {"sonnet-*": 1}
A, B, C = ["a-worker"], ["b-worker"], ["c-worker"]


@pytest.fixture()
def kb(monkeypatch):
    test_home = tempfile.mkdtemp(prefix="kanban_lane_count_test_")
    for prof in ("sonnet-a", "sonnet-b", "opus-a", "rev", "default"):
        os.makedirs(os.path.join(test_home, "profiles", prof), exist_ok=True)
        with open(os.path.join(test_home, "profiles", prof, "config.yaml"), "w") as fh:
            fh.write("{}\n")
    monkeypatch.setenv("HERMES_HOME", test_home)
    for mod in list(sys.modules.keys()):
        if mod.startswith("hermes_cli") or mod.startswith("hermes_state") or mod == "hermes_constants":
            del sys.modules[mod]
    from hermes_cli import kanban_db
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch
    monkeypatch.setattr(kanban_db_dispatch, "_system_memory_sample", dict)
    monkeypatch.setattr(kanban_db_dispatch, "review_dispatch_enabled", lambda: True)
    with kbc.connect_closing():
        kanban_db.create_board(slug="default", name="Test")
    yield kanban_db


def _spawn(*args, **kwargs):
    return 12345


def _make(kb, assignee, skills, title="card", parents=None):
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        return kb.create_task(conn, title=title, assignee=assignee, skills=skills, parents=parents or [])


def _tick(**over):
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    kw: dict[str, Any] = dict(max_in_progress=6, max_in_progress_per_lane={"ready": 6}, hold_slots=True,
                              dispatch_hold=False, own_lane_profiles=[], repo_lanes={}, lane_units=2,
                              lane_unit_cost=COST, lane_count=3)
    kw.update(over)
    with kbc.connect_closing() as conn:
        return kbd.dispatch_once(conn, spawn_fn=_spawn, dry_run=False, **kw)


def _built(kb, tid, builder, status, assignee):
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        conn.execute("UPDATE task_runs SET ended_at = ?, status = 'done', outcome = 'review_requested' "
                     "WHERE task_id = ? AND ended_at IS NULL", (int(time.time()), tid))
        conn.execute("UPDATE task_runs SET started_at = started_at - 600, profile = ? WHERE task_id = ?",
                     (builder, tid))
        conn.execute("UPDATE tasks SET status = ?, assignee = ?, claim_lock = NULL, claim_expires = NULL, "
                     "worker_pid = NULL WHERE id = ?", (status, assignee, tid))
        conn.commit()


def _spawned(res):
    return [s[0] for s in res.spawned]


def test_three_lanes_hold_six_sonnet_cards_of_any_repos(kb):
    ids = [_make(kb, "sonnet-a", A), _make(kb, "sonnet-b", A, "second repo-A card, no link"),
           _make(kb, "sonnet-a", B), _make(kb, "sonnet-b", B), _make(kb, "sonnet-a", C),
           _make(kb, "sonnet-b", None, "no skill pinned")]
    extra = _make(kb, "sonnet-a", C)
    res = _tick(max_in_progress=8, max_in_progress_per_lane={"ready": 8})  # the units bind, not the count
    assert sorted(_spawned(res)) == sorted(ids)
    assert (extra, "board", 6) in res.skipped_lane_full


def test_opus_takes_a_whole_lane(kb):
    opus = [_make(kb, "opus-a", A), _make(kb, "opus-a", B)]
    sonnet = [_make(kb, "sonnet-a", C), _make(kb, "sonnet-b", C)]
    waits = _make(kb, "opus-a", None)
    res = _tick()
    assert sorted(_spawned(res)) == sorted(opus + sonnet)  # 2 + 2 + 1 + 1 = 6 units
    assert (waits, "board", 6) in res.skipped_lane_full


def test_links_keep_a_repos_cards_in_series(kb):
    first = _make(kb, "sonnet-a", A)
    _make(kb, "sonnet-b", A, "next in the series", parents=[first])
    assert _spawned(_tick()) == [first]


def test_a_review_keeps_its_units_ahead_of_new_cards(kb):
    running = [_make(kb, "sonnet-a", A), _make(kb, "sonnet-b", B), _make(kb, "sonnet-a", C)]
    built = _make(kb, "sonnet-b", None, "built, waiting for its review")
    _tick()
    _built(kb, built, "sonnet-b", "review", "rev")
    new = [_make(kb, "sonnet-a", None, "new 1"), _make(kb, "sonnet-b", None, "new 2")]
    res = _tick()
    # 3 running + the review's 2 kept = 5 of 6, plus the card's held unit: no new card yet
    assert _spawned(res) == [built]
    assert all(any(e[0] == t for e in res.skipped_lane_full) for t in new)
    # the review runs now (3 + 2 = 5 of 6): one new card takes the last unit
    res = _tick()
    assert len([t for t in _spawned(res) if t in new]) == 1
    assert len(running) == 3


def test_without_the_reservation_new_cards_would_have_taken_the_room(kb):
    for _ in range(4):
        _make(kb, "sonnet-a", None, "runs")
    _tick()
    built = _make(kb, "sonnet-b", None, "to review")
    _tick(max_in_progress=8, max_in_progress_per_lane={"ready": 8})
    _built(kb, built, "sonnet-b", "review", "rev")  # 4 running + its held unit
    fresh = _make(kb, "sonnet-a", None, "fresh")
    res = _tick(max_in_progress=8, max_in_progress_per_lane={"ready": 8})
    assert built in _spawned(res)
    assert fresh not in _spawned(res)
    assert any(e[0] == fresh for e in res.skipped_lane_full)


def test_lane_count_unset_keeps_the_repo_lane_model(kb):
    from hermes_cli import kanban_db_dispatch as kbd
    assert kbd.parse_lane_units(3) == 3
    for _ in range(3):
        _make(kb, "opus-a", None)
    res = _tick(lane_count=None, repo_lanes=None, lane_units=None, max_in_progress=2)
    assert len(res.spawned) == 2 and res.skipped_lane_full == []
