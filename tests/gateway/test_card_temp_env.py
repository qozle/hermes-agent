"""Each card gets its own temp folder (local commit #48, frankentrait 2026-11-28).

Two cards on one worker profile, or on one repo, shared the profile's scratch dir as TMPDIR, and
test runs piled up there until /home filled. With HERMES_KANBAN_CARD_TMP_ROOT set, the bound card
process and everything it runs use <root>/<task id> instead.
"""
import json
import os
import stat
import tempfile

import pytest

from gateway import session_kanban


def test_unset_root_changes_nothing(monkeypatch):
    monkeypatch.delenv("HERMES_KANBAN_CARD_TMP_ROOT", raising=False)
    assert session_kanban.card_temp_env("t_1234abcd") == {}


def test_root_set_gives_the_card_its_own_owner_only_folder(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_KANBAN_CARD_TMP_ROOT", str(tmp_path))
    env = session_kanban.card_temp_env("t_1234abcd")
    card = tmp_path / "t_1234abcd"
    assert env == {"TMPDIR": str(card), "TMP": str(card), "TEMP": str(card)}
    assert card.is_dir() and stat.S_IMODE(card.stat().st_mode) == 0o700
    other = session_kanban.card_temp_env("t_99990000")
    assert other["TMPDIR"] == str(tmp_path / "t_99990000") != env["TMPDIR"]


@pytest.mark.parametrize("task_id", ["../escape", "t_ABCDEF", "t_12/../x", "", None, "x_1234"])
def test_odd_task_ids_get_nothing_and_create_nothing(monkeypatch, tmp_path, task_id):
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setenv("HERMES_KANBAN_CARD_TMP_ROOT", str(root))
    before = sorted(str(p) for p in tmp_path.rglob("*"))
    assert session_kanban.card_temp_env(task_id) == {}
    assert sorted(str(p) for p in tmp_path.rglob("*")) == before and list(root.iterdir()) == []


def test_missing_root_changes_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_KANBAN_CARD_TMP_ROOT", str(tmp_path / "not-mounted"))
    assert session_kanban.card_temp_env("t_1234abcd") == {}
    assert not (tmp_path / "not-mounted").exists()


def test_bound_card_process_and_its_children_use_the_card_folder(monkeypatch, tmp_path):
    """Through bind_worker_context on a real board: os.environ, tempfile and a child env built
    the way the terminal tool builds it (apply_scratch_tmp_env) all land in the card folder."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect_closing
    from hermes_constants import apply_scratch_tmp_env

    home = tmp_path / "home"
    home.mkdir()
    card_root = tmp_path / "card-tmp"
    card_root.mkdir()
    workspace = tmp_path / "ws"
    workspace.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_CARD_TMP_ROOT", str(card_root))
    monkeypatch.setattr(session_kanban, "_watch_submitter", lambda *a, **k: None)
    monkeypatch.chdir(tmp_path)
    kb.init_db()
    path = kb.kanban_db_path()
    with connect_closing(path) as conn:
        task_id = kb.create_task(conn, title="tmp", assignee="default")
        task = kb.claim_task(conn, task_id, claimer="private-host:owner")
    context = {"task_id": task_id, "board": "default", "db": str(path), "run_id": task.current_run_id,
               "claim_lock": task.claim_lock, "workspace": str(workspace),
               "workspaces_root": str(tmp_path), "profile": "default", "branch": None, "tenant": None,
               "goal_mode": False, "max_runtime_seconds": None}
    frame = {"policy": {"kanban_json": json.dumps(context), "source": "kanban"}}
    saved_env, saved_tempdir = dict(os.environ), tempfile.tempdir
    try:
        session_kanban.bind_worker_context(frame)
        card = str(card_root / task_id)
        assert os.environ["TMPDIR"] == os.environ["TMP"] == os.environ["TEMP"] == card
        assert tempfile.gettempdir() == card
        child = dict(os.environ)
        apply_scratch_tmp_env(child)  # what the terminal tool does to every command's env
        assert child["TMPDIR"] == card
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
        tempfile.tempdir = saved_tempdir
