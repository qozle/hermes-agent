"""LOCAL COMMIT (desktop): ``kanban.max_in_progress_per_profile`` as a
{profile: cap} mapping caps only the profiles it names (the owner, 2026-12-04: one
deepseek worker at a time; the HPE's model server answers one conversation at
a time). An int still caps every profile.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile

import pytest


@pytest.fixture()
def kanban_home(monkeypatch):
    test_home = tempfile.mkdtemp(prefix="kanban_per_profile_map_test_")
    for prof in ("deepseek", "sonnet", "default"):
        os.makedirs(os.path.join(test_home, "profiles", prof), exist_ok=True)
        with open(os.path.join(test_home, "profiles", prof, "config.yaml"), "w") as fh:
            fh.write("{}\n")
    monkeypatch.setenv("HERMES_HOME", test_home)
    for mod in list(sys.modules.keys()):
        if mod.startswith("hermes_cli") or mod.startswith("hermes_state") or mod == "hermes_constants":
            del sys.modules[mod]
    from hermes_cli import kanban_db
    from hermes_cli import kanban_db_dispatch
    monkeypatch.setattr(kanban_db_dispatch, "_system_memory_sample", dict)
    yield kanban_db


def _fake_spawn(*args, **kwargs):
    return 12345


def _seed(kb, n_deepseek, n_sonnet):
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        for i in range(n_deepseek):
            kb.create_task(conn, title=f"d{i}", assignee="deepseek")
        for i in range(n_sonnet):
            kb.create_task(conn, title=f"s{i}", assignee="sonnet")


def test_parse_accepts_int_mapping_and_drops_invalid(kanban_home):
    from hermes_cli import kanban_db_dispatch as kbd
    p = kbd.parse_max_in_progress_per_profile
    assert p(None) is None
    assert p(2) == 2
    assert p("3") == 3
    assert p(0) is None
    assert p("x") is None
    assert p({"deepseek": 1}) == {"deepseek": 1}
    assert p({"deepseek": "1", "bad": 0, "worse": "x", " ": 4}) == {"deepseek": 1}
    assert p({"bad": 0}) is None
    assert kbd.profile_cap_for({"deepseek": 1}, "deepseek") == 1
    assert kbd.profile_cap_for({"deepseek": 1}, "sonnet") is None
    assert kbd.profile_cap_for(2, "sonnet") == 2
    assert kbd.profile_cap_for(None, "sonnet") is None


def test_mapping_caps_only_the_named_profile(kanban_home):
    """{deepseek: 1}: one deepseek card starts, the other two wait; every sonnet card starts."""
    kb = kanban_home
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    _seed(kb, 3, 3)
    with kbc.connect_closing() as conn:
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, dry_run=True,
                                max_in_progress_per_profile={"deepseek": 1})
    spawned = [s[1] for s in res.spawned]
    capped = [c[1] for c in res.skipped_per_profile_capped]
    assert spawned.count("deepseek") == 1
    assert spawned.count("sonnet") == 3
    assert capped == ["deepseek", "deepseek"]


def test_mapping_counts_a_running_card(kanban_home):
    """A deepseek card already running holds the cap across ticks."""
    kb = kanban_home
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    _seed(kb, 2, 0)
    with kbc.connect_closing() as conn:
        res1 = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, dry_run=False,
                                 max_in_progress_per_profile={"deepseek": 1})
    assert len(res1.spawned) == 1
    with kbc.connect_closing() as conn:
        res2 = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, dry_run=False,
                                 max_in_progress_per_profile={"deepseek": 1})
    assert res2.spawned == []
    assert [c[1] for c in res2.skipped_per_profile_capped] == ["deepseek"]


def test_cli_dispatch_passes_a_mapping_through(kanban_home, monkeypatch):
    from hermes_cli import kanban as kb_cli
    from hermes_cli import kanban_db
    from hermes_cli import kanban_db_dispatch as kbd
    monkeypatch.setattr("hermes_cli.config.load_config",
                        lambda: {"kanban": {"max_in_progress_per_profile": {"deepseek": 1}}})
    captured = {}

    def fake_dispatch_once(conn, **kwargs):
        captured.update(kwargs)
        return kanban_db.DispatchResult()

    monkeypatch.setattr(kbd, "dispatch_once", fake_dispatch_once)
    kb_cli._cmd_dispatch(argparse.Namespace(dry_run=True, max=None, failure_limit=2, json=False))
    assert captured.get("max_in_progress_per_profile") == {"deepseek": 1}


def test_gateway_settings_parse_a_mapping(kanban_home):
    from gateway import kanban_watchers_dispatcher as gw
    from hermes_cli import kanban_db
    settings = gw._resolve_dispatcher_settings({"max_in_progress_per_profile": {"deepseek": 1}}, kanban_db)
    assert settings.max_in_progress_per_profile == {"deepseek": 1}
    settings = gw._resolve_dispatcher_settings({"max_in_progress_per_profile": 2}, kanban_db)
    assert settings.max_in_progress_per_profile == 2
