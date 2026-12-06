"""LOCAL COMMIT (desktop): repo lanes sized in units.

the owner, 2026-12-05: "each lane can have either 1 opus worker or 2 sonnet workers at
a time ... there could be 1 opus worker in one lane and 2 sonnet workers in
another, or there could be 2 sonnet workers in each lane (for a total of four
sonnet workers)". Card links still decide which cards may run. Asked how the
Opus reviewer of a Sonnet-built card counts: "As an Opus worker: a review waits
until nothing else in that lane is running".
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from typing import Any

import pytest

LANES = {"Portfolio": ["one-worker"], "Dashboard": ["two-worker"]}
COST = {"sonnet-*": 1}
P, D = ["one-worker"], ["two-worker"]


@pytest.fixture()
def kb(monkeypatch):
    test_home = tempfile.mkdtemp(prefix="kanban_lane_units_test_")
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


def _make(kb, assignee, skills, title="card"):
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        return kb.create_task(conn, title=title, assignee=assignee, skills=skills)


def _tick(lanes=LANES, **over):
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    kw: dict[str, Any] = dict(max_in_progress=4, max_in_progress_per_lane={"ready": 4}, hold_slots=True,
              dispatch_hold=False, own_lane_profiles=[], repo_lanes=lanes, lane_units=2,
              lane_unit_cost=COST)
    kw.update(over)
    with kbc.connect_closing() as conn:
        return kbd.dispatch_once(conn, spawn_fn=_spawn, dry_run=False, **kw)


def _built(kb, tid, builder, status, assignee):
    """The card's build run (by ``builder``) is over; it now sits in ``status``
    assigned to ``assignee`` (the reviewer for ``review``)."""
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        conn.execute("UPDATE task_runs SET ended_at = ?, status = 'done', outcome = 'review_requested' "
                     "WHERE task_id = ? AND ended_at IS NULL", (int(time.time()), tid))
        if not conn.execute("SELECT 1 FROM task_runs WHERE task_id = ?", (tid,)).fetchone():
            conn.execute("INSERT INTO task_runs (task_id, profile, status, started_at, ended_at, outcome) "
                         "VALUES (?, ?, 'done', ?, ?, 'review_requested')",
                         (tid, builder, int(time.time()) - 600, int(time.time())))
        conn.execute("UPDATE task_runs SET started_at = started_at - 600, profile = ? WHERE task_id = ?",
                     (builder, tid))
        conn.execute("UPDATE tasks SET status = ?, assignee = ?, claim_lock = NULL, claim_expires = NULL, "
                     "worker_pid = NULL WHERE id = ?", (status, assignee, tid))
        conn.commit()


def _spawned(res):
    return [s[0] for s in res.spawned]


def test_two_sonnet_in_each_lane_four_in_all(kb):
    ids = [_make(kb, "sonnet-a", P), _make(kb, "sonnet-b", P), _make(kb, "sonnet-a", D),
           _make(kb, "sonnet-b", D)]
    extra = _make(kb, "sonnet-a", P)
    res = _tick(max_in_progress=6, max_in_progress_per_lane={"ready": 6})  # the lane binds, not the count
    assert sorted(_spawned(res)) == sorted(ids)
    assert (extra, "Portfolio", 2) in res.skipped_lane_full


def test_one_opus_fills_its_lane_while_the_other_lane_runs_two_sonnet(kb):
    opus = _make(kb, "opus-a", P)
    waits = _make(kb, "sonnet-a", P)
    d1, d2 = _make(kb, "sonnet-a", D), _make(kb, "sonnet-b", D)
    res = _tick()
    assert sorted(_spawned(res)) == sorted([opus, d1, d2])
    assert (waits, "Portfolio", 2) in res.skipped_lane_full


def test_an_opus_card_waits_for_room_beside_a_running_sonnet(kb):
    s = _make(kb, "sonnet-a", P)
    _tick()
    opus = _make(kb, "opus-a", P)
    res = _tick()
    assert _spawned(res) == []
    assert (opus, "Portfolio", 1) in res.skipped_lane_full
    assert s


def test_the_opus_review_of_a_sonnet_card_waits_until_nothing_else_runs_in_its_lane(kb):
    a = _make(kb, "sonnet-a", P)
    b = _make(kb, "sonnet-b", P)
    assert sorted(_spawned(_tick())) == sorted([a, b])
    _built(kb, a, "sonnet-a", "review", "rev")
    res = _tick()
    assert _spawned(res) == []  # B still builds: the review (2 units) does not fit
    assert (a, "Portfolio", 1) in res.skipped_lane_full
    _built(kb, b, "sonnet-b", "review", "rev")
    res = _tick()
    assert len(res.spawned) == 1  # one review at a time in the lane
    assert len([e for e in res.skipped_lane_full if e[1] == "Portfolio"]) == 1


def test_cards_between_runs_keep_new_cards_out(kb):
    a = _make(kb, "sonnet-a", P)
    b = _make(kb, "sonnet-b", P)
    _tick()
    _built(kb, a, "sonnet-a", "review", "rev")
    _built(kb, b, "sonnet-b", "review", "rev")
    new = _make(kb, "sonnet-a", P)
    res = _tick()
    assert new not in _spawned(res)
    assert any(e[0] == new for e in res.skipped_lane_full)


def test_a_review_goes_ahead_of_a_new_card_in_its_lane(kb):
    a = _make(kb, "sonnet-a", P)
    _tick()
    _built(kb, a, "sonnet-a", "review", "rev")
    new = _make(kb, "sonnet-b", P)  # would fit beside A's held unit, but A's review goes first
    res = _tick()
    assert _spawned(res) == [a]
    assert (new, "Portfolio", 1) in res.skipped_lane_full


def test_a_fix_card_spawns_into_its_cards_units(kb):
    a = _make(kb, "sonnet-a", P)
    b = _make(kb, "sonnet-b", P)
    _tick()
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        fix = kb.create_task(conn, title="Round 1 fixes: A", assignee="sonnet-a", skills=P)
        conn.execute("INSERT INTO task_links (parent_id, child_id) VALUES (?, ?)", (fix, a))
        conn.commit()
    _built(kb, a, "sonnet-a", "todo", "rev")
    new = _make(kb, "sonnet-b", P)
    res = _tick()
    assert _spawned(res) == [fix]
    assert any(e[0] == new for e in res.skipped_lane_full)
    assert b


def test_cards_with_no_lane_draw_on_the_board_total(kb):
    loose = [_make(kb, "opus-a", None, "no lane opus"), _make(kb, "sonnet-a", None, "no lane sonnet")]
    p = _make(kb, "sonnet-b", P)
    d = _make(kb, "sonnet-a", D)
    res = _tick()
    assert sorted(_spawned(res)) == sorted(loose + [p])  # 2 + 1 + 1 = 4 units
    assert (d, "board", 4) in res.skipped_lane_full


def test_links_still_decide_what_may_run(kb):
    from hermes_cli import kanban_db_connect as kbc
    a = _make(kb, "sonnet-a", P)
    with kbc.connect_closing() as conn:
        kb.create_task(conn, title="next in the series", assignee="sonnet-b", skills=P, parents=[a])
    assert _spawned(_tick()) == [a]


def test_off_without_the_settings(kb):
    for _ in range(3):
        _make(kb, "opus-a", P)
    res = _tick(lanes=None, lane_units=None, max_in_progress=2)
    assert len(res.spawned) == 2
    assert res.skipped_lane_full == []


def test_parsers(kb):
    from hermes_cli import kanban_db_dispatch as kbd
    assert kbd.parse_repo_lanes({"A": ["x", "y"], "B": "z, x"}) == {"x": "A", "y": "A", "z": "B"}
    assert kbd.parse_repo_lanes(None) == {}
    assert kbd.parse_lane_units(2) == 2
    assert kbd.parse_lane_units(0) is None and kbd.parse_lane_units(True) is None
    costs = kbd.parse_lane_unit_cost({"sonnet-*": 1, "sonnet-x": 2, "bad": 0})
    assert costs == [("sonnet-x", 2), ("sonnet-*", 1)]
    assert kbd.lane_unit_cost_for(costs, "sonnet-high", 2) == 1
    assert kbd.lane_unit_cost_for(costs, "sonnet-x", 2) == 2
    assert kbd.lane_unit_cost_for(costs, "opus55-max", 2) == 2
    assert kbd.repo_lane_of_skills('["a", "one-worker"]', {"one-worker": "P"}) == "P"
    assert kbd.repo_lane_of_skills(None, {"one-worker": "P"}) is None
