"""The gateway-worker-scope-owner token's PRODUCTION WIRING, end to end:
``gateway/session_managed_worker.py::_bootstrap`` (owner side) embeds this
gateway's own owner token in the frame it hands a worker; ``gateway/session_kanban.py::
bind_worker_context`` (worker side) exports it as ``HERMES_GATEWAY_WORKER_SCOPE_OWNER``;
``tools/worker_jail.py::_memory_capped_scope_argv`` reads that env var into every per-command
scope's unit name. Every OTHER test covering this (``test_worker_jail_command_scopes.py``,
``test_managed_worker_command_scope_cleanup.py``, ``test_startup_worker_command_scope_sweep.py``)
sets ``HERMES_GATEWAY_WORKER_SCOPE_OWNER``/the owner token by hand or monkeypatches
``gateway_worker_scope_owner_token`` outright -- none of them would notice ``_bootstrap``
dropping the ``gateway_worker_scope_owner`` key (R1) or ``bind_worker_context`` never exporting
the env var (R2); the wiring between the two had no test at all. This one drives the real
frame through both real hops and only fakes the jail/systemd probes a real command spawn needs.
"""
import fnmatch
import json
import os
import shutil
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tools import worker_jail as wj


@pytest.fixture(autouse=True)
def _reset_owner_token_cache():
    wj._reset_gateway_worker_scope_owner_token_cache_for_tests()
    yield
    wj._reset_gateway_worker_scope_owner_token_cache_for_tests()
    wj._reset_worker_command_scope_tracking_for_tests()


@pytest.mark.allow_real_home_io
def test_bootstrap_frame_through_bind_worker_context_names_a_unit_close_can_stop(tmp_path, monkeypatch):
    from gateway.session_kanban import bind_worker_context
    from gateway.session_local import _bypass_policy
    from gateway.session_managed_worker import _bootstrap
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect_closing

    # This gateway's own identity, as the owner side would resolve it -- a PROFILE
    # install, so the built unit name only matches ITS OWN owner/task globs, never
    # the default's (test_default_owner_token_never_prefix_matches... covers that
    # separately; this test is about the hop-to-hop wiring, not the naming itself).
    monkeypatch.setattr("hermes_cli.gateway.get_service_name", lambda: "hermes-gateway-zzrev319")
    monkeypatch.setattr("gateway.session_policy.launch_key", lambda *args: None)

    home = tmp_path / "home"
    home.mkdir()
    workspace = tmp_path / "ws"
    workspace.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    kb.init_db()
    db_path = kb.kanban_db_path()
    with connect_closing(db_path) as conn:
        task_id = kb.create_task(conn, title="tmp", assignee="default")
        task = kb.claim_task(conn, task_id, claimer="private-host:owner")
    context = {"task_id": task_id, "board": "default", "db": str(db_path), "run_id": task.current_run_id,
               "claim_lock": task.claim_lock, "workspace": str(workspace), "workspaces_root": str(tmp_path),
               "profile": "zzrev319", "branch": None, "tenant": None, "goal_mode": False,
               "max_runtime_seconds": None}

    policy = _bypass_policy({"cwd": str(tmp_path), "model": "fixture", "provider": "custom",
                              "base_url": "http://127.0.0.1:9/v1", "ignore_user_config": True},
                             private_secrets={})
    policy = replace(policy, source="kanban", kanban_json=json.dumps(context))
    live = SimpleNamespace(source=SimpleNamespace(user_id="u", chat_id="c"), route="managed-wiring")
    authority = SimpleNamespace(sessions={"sid": live}, runner=None, profile_id=str(tmp_path))
    ref = SimpleNamespace(session_id="sid")
    row = {"payload": {"text": "hello", "finite": True, "unattended": False}}
    scope = {"profile_id": str(tmp_path), "session_id": "sid", "execution_id": "x", "generation": 1,
             "pid": os.getpid(), "birth": 0, "secret": "s", "epoch": 1}

    # --- owner side: _bootstrap builds the frame a worker is handed ---
    frame = _bootstrap(authority, ref, row, policy, scope)
    assert frame.get("gateway_worker_scope_owner"), (
        "R1: _bootstrap dropped 'gateway_worker_scope_owner' from the frame"
    )

    # Round-trip through the real wire format (the pipe carries one JSON line) and the
    # real receiver-side validator, exactly as agent/managed_worker.py::main() does --
    # never bind_worker_context(frame) directly, which would not notice a frame shape
    # the real worker's validate_bootstrap rejects.
    from agent.managed_worker import validate_bootstrap
    frame = validate_bootstrap(json.loads(json.dumps(frame)))

    # --- worker side: bind_worker_context (the adopted private exec) reads the frame ---
    saved_env, saved_cwd = dict(os.environ), os.getcwd()
    monkeypatch.setattr("gateway.session_kanban._watch_submitter", lambda *a, **k: None)
    try:
        bind_worker_context(frame)
        owner_env = os.environ.get(wj.GATEWAY_WORKER_SCOPE_OWNER_ENV)
        assert owner_env, (
            "R2: bind_worker_context never exported HERMES_GATEWAY_WORKER_SCOPE_OWNER"
        )
        assert os.environ.get("HERMES_KANBAN_TASK") == task_id

        # --- this worker's own command spawn: tools/worker_jail.py reads that env ---
        monkeypatch.delenv("HERMES_KANBAN_NO_SANDBOX", raising=False)
        monkeypatch.setattr(wj, "_sandbox_switch_enabled", lambda: True)
        monkeypatch.setattr(wj, "_bwrap_usable", lambda: (True, ""))
        monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
        monkeypatch.setattr("tools.process_registry._systemd_run_user_scope_available", lambda: True)
        monkeypatch.setattr("tools.process_registry._systemd_scope_oompolicy_continue_available", lambda: True)
        wj.reset_probe_cache()

        argv = wj.wrap_worker_subprocess_argv(["true"])
        unit_name = f"{argv[argv.index('--unit') + 1]}.scope"

        owner_token = wj.gateway_worker_scope_owner_token()
        # Same glob ManagedWorker.close()'s per-worker reap (stop_worker_command_scopes_for_task)
        # and the gateway-wide sweep (stop_all_worker_command_scopes) build from that owner token.
        assert fnmatch.fnmatch(unit_name, wj._worker_command_scope_glob(owner_token)), (
            f"{unit_name} does not match the gateway-wide sweep glob for owner {owner_token!r}"
        )
        assert fnmatch.fnmatch(unit_name, wj._worker_command_scope_glob(owner_token, task_id)), (
            f"{unit_name} does not match close()'s own per-task glob for task {task_id!r}"
        )
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
        os.chdir(saved_cwd)
        wj.reset_probe_cache()
