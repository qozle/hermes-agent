"""An invalid assignee must answer 400 (client error), never 500, everywhere the
dashboard's write API can reach ``kanban_db._canonical_assignee``'s profile-name
validation (F1968): ``PATCH /tasks/{id}``, ``POST /tasks/bulk`` and
``POST /tasks/{id}/reassign``. Each route is proven red against dev 36362867 (a bare
ValueError escaping to FastAPI's default 500 handler) and green at head (mapped to 400
via the file's existing ``_value_error_400`` helper), while the pre-existing 409
"still running" conflict path keeps working.
"""

from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc

# Same three inputs the finding measured against dev 36362867: validate_profile_name
# (via normalize_profile_name) refuses all three with a ValueError.
BAD_SPACE_PUNCTUATION = "not a profile!"
BAD_OVERLONG = "x" * 200
BAD_NEWLINE = "a\nb"


def _load_plugin_router():
    repo_root = Path(__file__).resolve().parents[2]
    plugin_file = repo_root / "plugins" / "kanban" / "dashboard" / "plugin_api.py"
    assert plugin_file.exists(), f"plugin file missing: {plugin_file}"
    spec = importlib.util.spec_from_file_location(
        "hermes_dashboard_plugin_kanban_assignee_validation_test", plugin_file,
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
    body = {"title": "task"}
    body.update(kwargs)
    r = client.post("/api/plugins/kanban/tasks", json=body)
    assert r.status_code == 200, r.text
    return r.json()["task"]


# ---------------------------------------------------------------------------
# 1-2. PATCH /tasks/{id}: a bad assignee is 400, never 500
# ---------------------------------------------------------------------------


def test_patch_assignee_space_and_punctuation_is_400(client):
    task = _create(client)
    r = client.patch(f"/api/plugins/kanban/tasks/{task['id']}", json={"assignee": BAD_SPACE_PUNCTUATION})
    assert r.status_code == 400, r.text
    assert "not a valid profile name" in r.json()["detail"]


def test_patch_assignee_overlong_is_400(client):
    task = _create(client)
    r = client.patch(f"/api/plugins/kanban/tasks/{task['id']}", json={"assignee": BAD_OVERLONG})
    assert r.status_code == 400, r.text
    assert "not a valid profile name" in r.json()["detail"]


def test_patch_assignee_with_newline_is_400(client):
    task = _create(client)
    r = client.patch(f"/api/plugins/kanban/tasks/{task['id']}", json={"assignee": BAD_NEWLINE})
    assert r.status_code == 400, r.text
    assert "not a valid profile name" in r.json()["detail"]


# ---------------------------------------------------------------------------
# 3. POST /tasks/bulk: one bad name in a batch doesn't abort the rest
# ---------------------------------------------------------------------------


def test_bulk_three_tasks_invalid_assignee_200_overall_nothing_else_applies(client):
    """Acceptance #3: the bulk route with three tasks given one (shared — ``assignee`` is
    a single field for the whole call, there is no per-id override) invalid assignee:
    200 overall, every entry marked not-ok with the validator's reason (not a 500).

    A malformed assignee name is caught by ``_bulk_precheck_refusal`` (a static,
    whole-payload check), which since t_3e216b70's round 1 gates EVERY op in the
    same payload, not just the assignee itself — so the OTHER op in the same request
    (``priority``) must NOT land for any of the three ids either."""
    t1, t2, t3 = (_create(client)["id"] for _ in range(3))
    r = client.post(
        "/api/plugins/kanban/tasks/bulk",
        json={"ids": [t1, t2, t3], "assignee": BAD_SPACE_PUNCTUATION, "priority": 9})
    assert r.status_code == 200, r.text
    results = {e["id"]: e for e in r.json()["results"]}
    assert set(results) == {t1, t2, t3}
    for tid, entry in results.items():
        assert entry["ok"] is False, entry
        assert "not a valid profile name" in entry["error"], entry
    for tid in (t1, t2, t3):
        got = client.get(f"/api/plugins/kanban/tasks/{tid}").json()["task"]
        assert got["priority"] == 0, "priority must not apply when the whole payload is precheck-refused"
        assert got["assignee"] is None


def test_bulk_separate_calls_good_bad_good_each_apply_independently(client):
    """Three tasks exercised through the bulk route one call at a time — the only way
    one of three to differ from the other two, since ``assignee`` has no per-id form:
    the bad-assignee call's single entry is ``ok: False`` with its reason and the
    good-assignee calls both still assign normally, none of them 500."""
    t1, t2, t3 = (_create(client)["id"] for _ in range(3))

    r1 = client.post("/api/plugins/kanban/tasks/bulk", json={"ids": [t1], "assignee": "worker"})
    assert r1.status_code == 200, r1.text
    assert r1.json()["results"] == [{"id": t1, "ok": True}]

    r2 = client.post("/api/plugins/kanban/tasks/bulk", json={"ids": [t2], "assignee": BAD_SPACE_PUNCTUATION})
    assert r2.status_code == 200, r2.text
    entry = r2.json()["results"][0]
    assert entry["id"] == t2 and entry["ok"] is False
    assert "not a valid profile name" in entry["error"]

    r3 = client.post("/api/plugins/kanban/tasks/bulk", json={"ids": [t3], "assignee": "worker"})
    assert r3.status_code == 200, r3.text
    assert r3.json()["results"] == [{"id": t3, "ok": True}]

    assert client.get(f"/api/plugins/kanban/tasks/{t1}").json()["task"]["assignee"] == "worker"
    assert client.get(f"/api/plugins/kanban/tasks/{t2}").json()["task"]["assignee"] is None
    assert client.get(f"/api/plugins/kanban/tasks/{t3}").json()["task"]["assignee"] == "worker"


def test_bulk_invalid_assignee_precheck_refusal_blocks_this_tasks_other_ops(client):
    """``_bulk_apply_one``'s own docstring (round 1, t_3e216b70): a malformed assignee
    name is caught by ``_bulk_precheck_refusal`` BEFORE any op applies, so the
    ``priority`` write in the SAME payload for the SAME task must not land either —
    the whole payload is refused together, not op-by-op."""
    task = _create(client)
    r = client.post(
        "/api/plugins/kanban/tasks/bulk",
        json={"ids": [task["id"]], "assignee": BAD_SPACE_PUNCTUATION, "priority": 7})
    assert r.status_code == 200, r.text
    entry = r.json()["results"][0]
    assert entry["ok"] is False and "not a valid profile name" in entry["error"]
    got = client.get(f"/api/plugins/kanban/tasks/{task['id']}").json()["task"]
    assert got["priority"] == 0, "priority must not apply when the whole payload is precheck-refused"
    assert got["assignee"] is None


def test_bulk_invalid_reviewer_via_review_status_precheck_blocks_other_ops(client):
    """The ``status='review'`` verb also threads ``payload.assignee`` through as the
    reviewer (kanban_db.request_review); that malformed name is caught by
    ``_bulk_precheck_refusal`` BEFORE anything applies, so the ``priority`` write in
    the same payload must not land either (status never did — it was already gated)."""
    task = _create(client)
    r = client.post(
        "/api/plugins/kanban/tasks/bulk",
        json={"ids": [task["id"]], "status": "review", "assignee": BAD_NEWLINE, "priority": 3})
    assert r.status_code == 200, r.text
    entry = r.json()["results"][0]
    assert entry["ok"] is False and "not a valid profile name" in entry["error"]
    got = client.get(f"/api/plugins/kanban/tasks/{task['id']}").json()["task"]
    assert got["priority"] == 0, "priority must not apply when the whole payload is precheck-refused"
    # request_review's ValueError fires inside its own write_txn, which rolls back whole —
    # the task never actually reached 'review'.
    assert got["status"] == "ready"


# ---------------------------------------------------------------------------
# 4. A valid assignee still assigns, exactly as before
# ---------------------------------------------------------------------------


def test_patch_valid_assignee_still_assigns(client):
    task = _create(client)
    r = client.patch(f"/api/plugins/kanban/tasks/{task['id']}", json={"assignee": "worker"})
    assert r.status_code == 200, r.text
    assert r.json()["task"]["assignee"] == "worker"


def test_bulk_valid_assignee_still_assigns(client):
    t1 = _create(client)["id"]
    t2 = _create(client)["id"]
    r = client.post("/api/plugins/kanban/tasks/bulk", json={"ids": [t1, t2], "assignee": "worker"})
    assert r.status_code == 200, r.text
    assert all(e["ok"] for e in r.json()["results"])
    for tid in (t1, t2):
        assert client.get(f"/api/plugins/kanban/tasks/{tid}").json()["task"]["assignee"] == "worker"


# ---------------------------------------------------------------------------
# 5. The running-and-claimed case still answers 409 (ValueError mapping didn't
#    swallow the RuntimeError path)
# ---------------------------------------------------------------------------


def test_patch_assignee_on_running_claimed_task_is_still_409(client, conn):
    task = _create(client, assignee="worker")
    claimed = kb.claim_task(conn, task["id"])
    assert claimed is not None and claimed.status == "running"

    r = client.patch(f"/api/plugins/kanban/tasks/{task['id']}", json={"assignee": "other-worker"})
    assert r.status_code == 409, r.text
    assert "running" in r.json()["detail"]


# ---------------------------------------------------------------------------
# POST /tasks/{id}/reassign: swept alongside the two named routes — it had NO
# error mapping at all (a bare ValueError reached FastAPI unguarded).
# ---------------------------------------------------------------------------


def test_reassign_endpoint_invalid_profile_is_400(client):
    task = _create(client)
    r = client.post(f"/api/plugins/kanban/tasks/{task['id']}/reassign", json={"profile": BAD_OVERLONG})
    assert r.status_code == 400, r.text
    assert "not a valid profile name" in r.json()["detail"]


def test_reassign_endpoint_valid_profile_still_assigns(client):
    task = _create(client)
    r = client.post(f"/api/plugins/kanban/tasks/{task['id']}/reassign", json={"profile": "worker"})
    assert r.status_code == 200, r.text
    assert r.json()["assignee"] == "worker"


# ---------------------------------------------------------------------------
# 6. The listing-route finding: list_tasks(assignee=<invalid>) still raises (it used
# to return an empty list) — but no GET route in this plugin reaches it with a raw
# assignee, so the dashboard itself has nothing to fix here. Pinned both ways: the
# DB-layer behavior, and the absence of a reachable route.
# ---------------------------------------------------------------------------


def test_list_tasks_with_invalid_assignee_still_raises(conn):
    with pytest.raises(ValueError):
        kb.list_tasks(conn, assignee=BAD_SPACE_PUNCTUATION)


def test_no_dashboard_get_route_filters_tasks_by_assignee(plugin_module):
    """Guards the finding: if a future GET route ever wires a raw ``assignee=`` query
    param into ``kanban_db.list_tasks`` (whose ValueError on an invalid name would
    500 the same way), this fails loudly here instead of silently in production."""
    get_routes = [
        route for route in plugin_module.router.routes
        if "GET" in getattr(route, "methods", set()) and getattr(route, "endpoint", None)]
    assert get_routes, "the plugin router should expose at least one GET route"
    for route in get_routes:
        assert "assignee" not in inspect.signature(route.endpoint).parameters, route.path
