"""F1413's item-3 grep: every OTHER security wrap ``_default_spawn`` applies to a
dispatched worker's env or argv before ``subprocess.Popen``, each checked for a
test that actually fails when it is removed (not just a builder test in
isolation -- the same gap the jail wrap had).

Inventory (``hermes_cli/kanban_db_dispatch.py``, inside ``_default_spawn``):

1. ``build_subprocess_env(scrub_secrets=...)`` -- the credential/secret scrub for a
   routed/multiplexed worker. COVERED: neutralising it to ``scrub_secrets=False``
   turns ``test_kanban_worker_terminal_scope.py::
   test_worker_for_another_profile_never_inherits_the_dispatchers_credentials``,
   ``test_kanban_gateway_restart_handoff.py::
   test_managed_gateway_worker_is_spawned_in_restart_safe_scope`` and
   ``test_kanban_worker_spawn_toolsets.py::
   test_default_spawn_resolves_env_passthrough_under_multiplex`` red.
2. The ``_VAR_MAP`` strip ("the dispatcher is detached from every conversation").
   COVERED: deleting the loop turns
   ``test_kanban_db.py::TestSharedBoardPaths::
   test_dispatcher_spawn_injects_kanban_paths_without_stale_session`` red.
3. ``strip_launch_profile_env(env, profile_home)``. COVERED: deleting the call
   turns ``test_kanban_multiplex_served_profile_parity.py::
   test_worker_for_served_profile_gets_its_own_env_and_toolset_pin`` red.
4. ``env.pop(DELEGATED_CHILD_ENV_MARKER, None)`` -- "the grant boundary: the
   dispatcher assigned this new worker's task". **NOT COVERED before this file**:
   deleting the line left the entire 11-file, ~148-test ``_default_spawn`` slice
   green (measured). Fixed here.
5. ``pin_hermes_tree_on_pythonpath(env, ...)``. COVERED: deleting the call turns
   ``test_kanban_worker_terminal_scope.py::
   test_worker_for_another_profile_can_still_import_hermes`` and
   ``test_kanban_db.py::test_default_spawn_pins_repo_root_on_module_worker_pythonpath``
   red.
6. ``_sandbox_worker_argv`` (the bubblewrap jail) and ``_restart_safe_worker_argv``
   (the cgroup escape) are each already covered by their own dedicated test
   files (``test_kanban_default_spawn_jail_wrap.py``,
   ``test_kanban_gateway_restart_handoff.py``).

Only item 4 needed a new test; this file is that test.
"""
from __future__ import annotations

import subprocess


def _make_task(kb):
    return kb.Task(
        id="t_marker_leak",
        title="delegated-child marker probe",
        body=None,
        assignee="elias",
        status="running",
        priority=0,
        created_by="test",
        created_at=1,
        started_at=None,
        completed_at=None,
        workspace_kind="dir",
        workspace_path=None,
        claim_lock="lock",
        claim_expires=None,
        tenant=None,
        current_run_id=7,
    )


def test_default_spawn_never_leaks_the_delegated_child_marker_from_the_dispatchers_own_env(
        monkeypatch, tmp_path):
    """Red if ``env.pop(DELEGATED_CHILD_ENV_MARKER, None)`` is ever removed from
    ``_default_spawn``: ``build_subprocess_env`` snapshots ``os.environ`` by
    default, and nothing else strips this name, so a dispatcher process that is
    itself running with a stale fence (spawned by a cron job, or by an outer
    delegated context) would hand its freshly claimed worker that same fence --
    exactly what the call site's own comment calls 'the grant boundary'."""
    root = tmp_path / ".hermes"
    (root / "profiles" / "elias").mkdir(parents=True)
    root.joinpath("config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))

    from agent.delegation_context import DELEGATED_CHILD_ENV_MARKER
    monkeypatch.setenv(DELEGATED_CHILD_ENV_MARKER, "/some/stale/fenced/board/root")

    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_dispatch as kbd
    monkeypatch.setattr(kbd, "_sandbox_worker_argv", lambda c: c)

    captured: dict = {}

    class FakeProc:
        pid = 4321

    def fake_popen(cmd, *args, **kwargs):
        captured["env"] = dict(kwargs.get("env") or {})
        return FakeProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    pid = kbd._default_spawn(_make_task(kb), str(workspace))

    assert pid == 4321
    assert DELEGATED_CHILD_ENV_MARKER not in captured["env"], (
        "worker inherited a stale delegated-child fence from the dispatcher's own "
        f"ambient env: {captured['env'].get(DELEGATED_CHILD_ENV_MARKER)!r}")
