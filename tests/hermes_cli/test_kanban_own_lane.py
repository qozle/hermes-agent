"""LOCAL COMMIT (desktop): own-lane profiles (``kanban.own_lane_profiles``).

the owner, 2026-12-04: the deepseek worker gets its own lane, "up to three can run at
a time but the third must be deepseek and there can only be one deepseek worker
at a time". The two-card limit (max_in_progress and its lane/origin caps) is
for the Claude models' usage, so own-lane cards neither count toward it nor
wait on it; max_in_progress_per_profile caps them.
"""
from __future__ import annotations

import os
import sys
import tempfile

import pytest

OWN = ["deepseek"]
CAPS = dict(max_in_progress=2, max_in_progress_per_profile={"deepseek": 1},
            max_in_progress_per_lane={"ready": 2}, max_in_progress_per_origin=2,
            hold_slots=True, dispatch_hold=False)


@pytest.fixture()
def kb(monkeypatch):
    test_home = tempfile.mkdtemp(prefix="kanban_own_lane_test_")
    for prof in ("deepseek", "sonnet", "opus", "default"):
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
    with kbc.connect_closing() as conn:
        kanban_db.create_board(slug="default", name="Test")
    yield kanban_db


def _spawn(*args, **kwargs):
    return 12345


def _make(kb, *assignees):
    from hermes_cli import kanban_db_connect as kbc
    ids = []
    with kbc.connect_closing() as conn:
        for i, a in enumerate(assignees):
            ids.append(kb.create_task(conn, title=f"{a}{i}", assignee=a))
    return ids


def _tick(own=OWN, **over):
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    kw = dict(CAPS, **over)
    with kbc.connect_closing() as conn:
        return kbd.dispatch_once(conn, spawn_fn=_spawn, dry_run=False, own_lane_profiles=own, **kw)


def _running(kb):
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        return sorted(r[0] for r in conn.execute(
            "SELECT assignee FROM tasks WHERE status = 'running'"))


def test_two_claude_plus_one_deepseek(kb):
    _make(kb, "sonnet", "sonnet", "sonnet", "deepseek", "deepseek")
    _tick()
    assert _running(kb) == ["deepseek", "sonnet", "sonnet"]
    res = _tick()
    assert res.spawned == []
    assert _running(kb) == ["deepseek", "sonnet", "sonnet"]


def test_deepseek_starts_when_the_claude_lanes_are_full(kb):
    _make(kb, "sonnet", "sonnet")
    _tick()
    _make(kb, "deepseek")
    res = _tick()
    assert [s[1] for s in res.spawned] == ["deepseek"]


def test_a_running_deepseek_card_takes_no_claude_slot(kb):
    _make(kb, "deepseek")
    _tick()
    _make(kb, "sonnet", "sonnet", "sonnet")
    _tick()
    assert _running(kb) == ["deepseek", "sonnet", "sonnet"]


def test_without_the_setting_deepseek_shares_the_two_slots(kb):
    _make(kb, "sonnet", "sonnet", "deepseek")
    _tick(own=[])
    assert len(_running(kb)) == 2


def test_dispatch_hold_stops_the_own_lane_too(kb):
    _make(kb, "deepseek")
    res = _tick(dispatch_hold=True)
    assert res.spawned == []
    assert _running(kb) == []


def test_links_still_decide_what_may_run(kb):
    from hermes_cli import kanban_db_connect as kbc
    (parent,) = _make(kb, "sonnet")
    with kbc.connect_closing() as conn:
        kb.create_task(conn, title="child", assignee="deepseek", parents=[parent])
    _tick()
    assert _running(kb) == ["sonnet"]


def test_a_deepseek_card_in_review_holds_its_own_lane_not_a_claude_slot(kb, monkeypatch):
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    monkeypatch.setattr(kbd, "review_dispatch_enabled", lambda: True)
    (built,) = _make(kb, "deepseek")
    _tick()
    with kbc.connect_closing() as conn:
        with kb.write_txn(conn):
            conn.execute("UPDATE task_runs SET started_at = started_at - 600 WHERE task_id = ?", (built,))
        ok = kb.request_review(conn, built, summary="built", reviewer="opus")
    assert ok
    assert _running(kb) == []
    new_deepseek, _, _ = _make(kb, "deepseek", "sonnet", "sonnet")
    res = _tick(max_in_progress=3, max_in_progress_per_origin=3)  # room for the reviewer + both sonnet cards
    started = sorted(s[1] for s in res.spawned)
    assert started == ["opus", "sonnet", "sonnet"]
    assert new_deepseek in res.skipped_slot_held


def test_parse_own_lane_profiles(kb):
    from hermes_cli import kanban_db_dispatch as kbd
    assert kbd.parse_own_lane_profiles(["deepseek"]) == frozenset({"deepseek"})
    assert kbd.parse_own_lane_profiles("deepseek, other") == frozenset({"deepseek", "other"})
    assert kbd.parse_own_lane_profiles(None) == frozenset()
    assert kbd.parse_own_lane_profiles(3) == frozenset()
