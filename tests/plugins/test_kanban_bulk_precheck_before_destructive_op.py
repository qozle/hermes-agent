"""POST /tasks/bulk must validate the WHOLE payload before applying the first,
potentially destructive op for a task (t_3e216b70, finding 1).

Before the fix, ``_bulk_apply_one`` applied ``status`` first: for a drag-drop verb
(``ready``/``todo``/``triage``) that reaches ``_drag_to`` -> ``_set_status_direct``,
which (for a currently-``running`` task) ends the run as ``'reclaimed'`` and signals
the worker — all committed — and only THEN checked ``assignee``. A payload carrying a
refused assignee name alongside a status verb and ``reclaim_first=true`` against a
running task therefore killed the live run and reported the patch as refused in the
same response.

Proven red against dev (status applies before the assignee is validated, so the task
is reclaimed even though the whole patch is reported refused) and green after
(``_bulk_precheck_refusal`` runs first; nothing applies when it finds a refusal).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc

BAD_SPACE_PUNCTUATION = "not a profile!"


def _load_plugin_router():
    repo_root = Path(__file__).resolve().parents[2]
    plugin_file = repo_root / "plugins" / "kanban" / "dashboard" / "plugin_api.py"
    assert plugin_file.exists(), f"plugin file missing: {plugin_file}"
    spec = importlib.util.spec_from_file_location(
        "hermes_dashboard_plugin_kanban_bulk_precheck_test", plugin_file,
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def plugin_module(kanban_home):
    return _load_plugin_router()


@pytest.fixture
def client(plugin_module):
    app = FastAPI()
    app.include_router(plugin_module.router, prefix="/api/plugins/kanban")
    return TestClient(app)


@pytest.fixture
def conn(kanban_home):
    c = kbc.connect()
    yield c
    c.close()


def _create(client, **kwargs) -> dict:
    body = {"title": "task", "assignee": "worker"}
    body.update(kwargs)
    r = client.post("/api/plugins/kanban/tasks", json=body)
    assert r.status_code == 200, r.text
    return r.json()["task"]


def _row(conn, tid):
    return conn.execute(
        "SELECT status, claim_lock, worker_pid, current_run_id, assignee FROM tasks WHERE id = ?",
        (tid,),
    ).fetchone()


def _run_row(conn, run_id):
    return conn.execute(
        "SELECT status, outcome, ended_at FROM task_runs WHERE id = ?", (run_id,),
    ).fetchone()


def test_bulk_status_and_refused_assignee_with_reclaim_first_refuses_without_killing_worker(
    client, conn,
):
    """Acceptance #1: status + a refused assignee + reclaim_first=true against a
    running task must refuse without touching the task at all."""
    task = _create(client)
    claimed = kb.claim_task(conn, task["id"])
    assert claimed is not None and claimed.status == "running"
    before = _row(conn, task["id"])
    assert before["status"] == "running"
    assert before["current_run_id"] is not None
    run_id_before = before["current_run_id"]
    assert _run_row(conn, run_id_before)["ended_at"] is None

    r = client.post(
        "/api/plugins/kanban/tasks/bulk",
        json={
            "ids": [task["id"]],
            "status": "ready",
            "assignee": BAD_SPACE_PUNCTUATION,
            "reclaim_first": True,
        },
    )
    assert r.status_code == 200, r.text
    entry = r.json()["results"][0]
    assert entry["id"] == task["id"]
    assert entry["ok"] is False
    assert "not a valid profile name" in entry["error"], entry

    after = _row(conn, task["id"])
    assert after["status"] == "running", "a refused patch must not reclaim the running task"
    assert after["current_run_id"] == run_id_before, "the live run must not be closed"
    assert after["claim_lock"] == before["claim_lock"], "the claim must survive a refused patch"
    assert after["worker_pid"] == before["worker_pid"]
    assert after["assignee"] == before["assignee"], "a refused patch must not change the assignee"

    run_after = _run_row(conn, run_id_before)
    assert run_after["ended_at"] is None, "the run must still be open, not closed as 'reclaimed'"
    assert run_after["outcome"] is None


def test_bulk_status_and_refused_assignee_leaves_todo_task_untouched(client, conn):
    """Same shape, a non-running task: the status move (ready->todo via _drag_to)
    must not apply either when the assignee in the same payload is refused."""
    task = _create(client)
    before = _row(conn, task["id"])
    assert before["status"] == "ready"

    r = client.post(
        "/api/plugins/kanban/tasks/bulk",
        json={"ids": [task["id"]], "status": "todo", "assignee": BAD_SPACE_PUNCTUATION},
    )
    assert r.status_code == 200, r.text
    entry = r.json()["results"][0]
    assert entry["ok"] is False
    assert "not a valid profile name" in entry["error"], entry

    after = _row(conn, task["id"])
    assert after["status"] == "ready", "the status must not move when the assignee refuses"


def test_bulk_status_and_valid_assignee_with_reclaim_first_still_applies_both(client, conn):
    """Mirror of the above: a VALID payload is unaffected by the precheck — both the
    status drag and the reassign-with-reclaim still happen.

    GATE: no-fail-at-base — a payload with nothing to refuse was never broken by
    the bug (the bug only showed up when a refused op sat alongside a
    destructive one); the precheck adds no new refusal here. This guards
    against a future regression where the precheck itself blocks a valid
    payload, and is expected to pass identically at base and head.
    """
    task = _create(client)
    claimed = kb.claim_task(conn, task["id"])
    assert claimed is not None and claimed.status == "running"

    r = client.post(
        "/api/plugins/kanban/tasks/bulk",
        json={
            "ids": [task["id"]],
            "status": "ready",
            "assignee": "other-worker",
            "reclaim_first": True,
        },
    )
    assert r.status_code == 200, r.text
    entry = r.json()["results"][0]
    assert entry == {"id": task["id"], "ok": True}, entry

    after = _row(conn, task["id"])
    assert after["status"] != "running"
    assert after["assignee"] == "other-worker"


@pytest.mark.parametrize(
    "extra_fields",
    [
        pytest.param({"reasoning_effort": "bogus"}, id="bad-reasoning-effort"),
        pytest.param({"provider_override": "x", "model_override": ""}, id="bad-provider-override"),
    ],
)
def test_bulk_valid_assignee_and_reclaim_with_refusal_on_an_unrelated_field_kills_nothing(
    client, conn, extra_fields,
):
    """Round 1 (t_3e216b70's reviewer, reproduced on HPE): a precheck refusal on a
    field OTHER than assignee — a bad ``reasoning_effort`` or an invalid
    ``provider_override``/``model_override`` combination — must still block the
    assignee/``reclaim_first`` op in the SAME payload. Before this fix,
    ``_bulk_precheck_refusal`` only gated ``archive`` and the status transition: the
    assignee block ran unconditionally, so a status="ready" + valid assignee +
    reclaim_first=true + a bad reasoning_effort still reclaimed-and-killed the
    running worker and changed the assignee, even though the response reported the
    whole patch refused.
    """
    task = _create(client)
    claimed = kb.claim_task(conn, task["id"])
    assert claimed is not None and claimed.status == "running"
    before = _row(conn, task["id"])
    assert before["status"] == "running"
    assert before["current_run_id"] is not None
    run_id_before = before["current_run_id"]
    assert _run_row(conn, run_id_before)["ended_at"] is None

    body = {
        "ids": [task["id"]],
        "status": "ready",
        "assignee": "other-worker",
        "reclaim_first": True,
    }
    body.update(extra_fields)
    r = client.post("/api/plugins/kanban/tasks/bulk", json=body)
    assert r.status_code == 200, r.text
    entry = r.json()["results"][0]
    assert entry["id"] == task["id"]
    assert entry["ok"] is False, entry

    after = _row(conn, task["id"])
    assert after["status"] == "running", "a refused patch must not reclaim the running task"
    assert after["current_run_id"] == run_id_before, "the live run must not be closed"
    assert after["claim_lock"] == before["claim_lock"], "the claim must survive a refused patch"
    assert after["worker_pid"] == before["worker_pid"]
    assert after["assignee"] == before["assignee"], "a refused patch must not change the assignee"

    run_after = _run_row(conn, run_id_before)
    assert run_after["ended_at"] is None, "the run must still be open, not closed as 'reclaimed'"
    assert run_after["outcome"] is None


def test_bulk_valid_status_and_priority_with_refusal_on_assignee_leaves_priority_untouched(client, conn):
    """A precheck refusal on the assignee field must also block an unrelated
    ``priority`` change in the same payload (not just the destructive archive/status
    ops) — the whole payload is refused, so nothing in it applies."""
    task = _create(client)
    before = _row(conn, task["id"])
    assert before["status"] == "ready"
    before_priority = conn.execute(
        "SELECT priority FROM tasks WHERE id = ?", (task["id"],),
    ).fetchone()["priority"]

    r = client.post(
        "/api/plugins/kanban/tasks/bulk",
        json={
            "ids": [task["id"]],
            "assignee": BAD_SPACE_PUNCTUATION,
            "priority": (before_priority or 0) + 5,
        },
    )
    assert r.status_code == 200, r.text
    entry = r.json()["results"][0]
    assert entry["ok"] is False
    assert "not a valid profile name" in entry["error"], entry

    after_priority = conn.execute(
        "SELECT priority FROM tasks WHERE id = ?", (task["id"],),
    ).fetchone()["priority"]
    assert after_priority == before_priority, "priority must not apply when the assignee refuses"
