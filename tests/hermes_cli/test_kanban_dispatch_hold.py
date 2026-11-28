"""LOCAL COMMIT (desktop): ``kanban.dispatch_hold``.

the owner, 2026-11-28: the agent may cycle the gateway itself, and it "should always be done
gracefully so that working cards are not interrupted and work is not lost". The cycle helper
turns this hold on, waits until no card is running, cycles, and turns it off; while it is on
the dispatcher starts nothing new (no build, no review) and running cards carry on.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time

import pytest


@pytest.fixture()
def home(monkeypatch):
    test_home = tempfile.mkdtemp(prefix="kanban_dispatch_hold_test_")
    for prof in ("alpha", "beta", "rev", "default"):
        os.makedirs(os.path.join(test_home, "profiles", prof), exist_ok=True)
        with open(os.path.join(test_home, "profiles", prof, "config.yaml"), "w") as fh:
            fh.write("{}\n")
    monkeypatch.setenv("HERMES_HOME", test_home)
    for var in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_HOME"):
        monkeypatch.delenv(var, raising=False)
    for mod in list(sys.modules.keys()):
        if mod.startswith("hermes_cli") or mod.startswith("hermes_state") or mod == "hermes_constants":
            del sys.modules[mod]
    from hermes_cli import kanban_db
    from hermes_cli import kanban_db_dispatch
    monkeypatch.setattr(kanban_db_dispatch, "_system_memory_sample", dict)
    yield kanban_db


def _spawn(*args, **kwargs):
    return 12345


def _tick(conn, hold):
    from hermes_cli import kanban_db_dispatch as kbd
    return kbd.dispatch_once(
        conn, spawn_fn=_spawn, max_in_progress=2, hold_slots=True, dispatch_hold=hold,
        max_in_progress_per_lane={"ready": 2},
    )


def test_hold_starts_no_new_card_and_release_starts_it(home):
    kb = home
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        a = kb.create_task(conn, title="A ready", assignee="alpha")
    with kbc.connect_closing() as conn:
        res = _tick(conn, hold=True)
    assert res.spawned == []
    assert res.skipped_dispatch_hold == [a]
    with kbc.connect_closing() as conn:
        res = _tick(conn, hold=False)
    assert [s[0] for s in res.spawned] == [a]


def test_hold_starts_no_review_either(home, monkeypatch):
    kb = home
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    monkeypatch.setattr(kbd, "review_dispatch_enabled", lambda: True)
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        b = kb.create_task(conn, title="B built, waiting for its review", assignee="rev")
        conn.execute(
            "INSERT INTO task_runs (task_id, status, started_at, ended_at, outcome) "
            "VALUES (?, 'done', ?, ?, 'review_requested')",
            (b, int(time.time()) - 60, int(time.time())),
        )
        conn.execute("UPDATE tasks SET status = 'review' WHERE id = ?", (b,))
        conn.commit()
    with kbc.connect_closing() as conn:
        res = _tick(conn, hold=True)
    assert res.spawned == []
    assert b in res.skipped_dispatch_hold


def test_setting_parses(home, monkeypatch):
    from hermes_cli import kanban_db_dispatch as kbd
    import hermes_cli.config as cfg
    for raw, want in ((True, True), ("true", True), ("on", True), (False, False), ("false", False), (None, False)):
        monkeypatch.setattr(cfg, "load_config_readonly", lambda raw=raw: {"kanban": {"dispatch_hold": raw}})
        assert kbd.configured_dispatch_hold() is want
    monkeypatch.setattr(cfg, "load_config_readonly", lambda: {"kanban": {}})
    assert kbd.configured_dispatch_hold() is False
