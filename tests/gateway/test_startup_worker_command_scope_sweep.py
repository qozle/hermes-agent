"""Gateway startup must sweep leftover worker-command scopes (round 1 review
finding 3): a crash, the shutdown watchdog's ``os._exit``, or a SIGKILL past
``TimeoutStopSec`` all skip ``_stop_finalize_agents_and_adapters`` (the graceful
shutdown sweep), and the gateway unit is ``Restart=always``, so those leftovers
would otherwise outlive the restart -- before PR #23 they died with the cgroup
instead.
"""
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.run import GatewayRunner


@pytest.mark.asyncio
async def test_start_sweep_worker_command_scopes_calls_the_gateway_scoped_sweep(monkeypatch):
    """The new startup step itself: it must call stop_all_worker_command_scopes with
    THIS gateway's own owner token (never a bare host-wide sweep -- round 1 review
    finding 4), off the event loop (asyncio.to_thread, like the shutdown-path sweep)."""
    import threading
    calls = []
    call_thread = {}
    loop_thread = threading.current_thread()
    monkeypatch.setattr(
        "tools.worker_jail.gateway_worker_scope_owner_token", lambda: "hermes-gateway-profa")

    def _fake_sweep(owner_token):
        calls.append(owner_token)
        call_thread["thread"] = threading.current_thread()
        return True

    monkeypatch.setattr("tools.worker_jail.stop_all_worker_command_scopes", _fake_sweep)

    runner = object.__new__(GatewayRunner)
    await runner._start_sweep_worker_command_scopes()

    assert calls == ["hermes-gateway-profa"]
    assert call_thread["thread"] is not loop_thread, (
        "the sweep must run off the event loop, like the shutdown-path sweep does"
    )


@pytest.mark.asyncio
async def test_start_sweep_worker_command_scopes_is_best_effort(monkeypatch):
    """A sweep failure (systemd gone, a transient subprocess error) must never block
    or fail gateway startup."""
    def _boom(owner_token):
        raise RuntimeError("systemctl exploded")

    monkeypatch.setattr("tools.worker_jail.gateway_worker_scope_owner_token", lambda: "hermes-gateway-profa")
    monkeypatch.setattr("tools.worker_jail.stop_all_worker_command_scopes", _boom)

    runner = object.__new__(GatewayRunner)
    await runner._start_sweep_worker_command_scopes()  # must not raise


@pytest.mark.asyncio
async def test_start_impl_sweeps_worker_command_scopes_before_spawning_the_dispatcher_watcher(monkeypatch):
    """Ordering proof: the sweep must run before _start_spawn_background_watchers
    (which starts _kanban_dispatcher_watcher, the first point a fresh worker could be
    spawned) -- never after, or a crash-recovery sweep could race a brand new
    worker's own in-flight command scope."""
    order: list[str] = []

    async def _noop_async(*a, **k):
        return None

    def _noop(*a, **k):
        return None

    async def _sweep_stub(self):
        order.append("sweep")

    def _watchers_stub(self):
        order.append("watchers")

    monkeypatch.setattr(GatewayRunner, "_start_install_faulthandler", _noop)
    monkeypatch.setattr(GatewayRunner, "_start_sweep_worker_command_scopes", _sweep_stub)
    monkeypatch.setattr(GatewayRunner, "_start_log_startup_environment", _noop_async)
    monkeypatch.setattr(GatewayRunner, "_abort_startup_if_shutdown_requested", AsyncMock(return_value=False))
    monkeypatch.setattr(GatewayRunner, "_start_check_access_policy", lambda self: False)
    monkeypatch.setattr(GatewayRunner, "_start_recover_previous_run", _noop_async)
    monkeypatch.setattr(GatewayRunner, "_start_startup_warmup", _noop)
    monkeypatch.setattr(
        GatewayRunner, "_start_prefilter_platforms",
        AsyncMock(return_value=(False, 1, [], [])))
    monkeypatch.setattr(GatewayRunner, "_start_connect_pending", AsyncMock(return_value=[]))
    monkeypatch.setattr(GatewayRunner, "_start_aggregate_connect_results", AsyncMock(return_value=1))
    monkeypatch.setattr(
        GatewayRunner, "_start_secondary_profiles", AsyncMock(return_value=(False, 1)))
    monkeypatch.setattr(
        GatewayRunner, "_start_handle_no_connections", lambda self, *a, **k: False)
    monkeypatch.setattr(GatewayRunner, "_wire_teams_pipeline_runtime", _noop)
    monkeypatch.setattr(GatewayRunner, "_install_plugin_message_injector", _noop)
    monkeypatch.setattr(GatewayRunner, "_update_runtime_status", _noop)
    monkeypatch.setattr(GatewayRunner, "_serving_state", lambda self: "running")
    monkeypatch.setattr(GatewayRunner, "_start_finish_wiring", _noop_async)
    monkeypatch.setattr(GatewayRunner, "_start_spawn_background_watchers", _watchers_stub)
    monkeypatch.setattr(
        "hermes_cli.observability.shared_metrics_startup.record_process_ready", lambda *a, **k: None)

    runner = object.__new__(GatewayRunner)
    runner.adapters = {}
    runner.delivery_router = MagicMock()

    assert await runner._start_impl() is True
    assert order == ["sweep", "watchers"], order
