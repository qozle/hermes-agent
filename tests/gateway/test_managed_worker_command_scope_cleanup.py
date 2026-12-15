"""Owner-side per-worker command-scope cleanup (round 1 review finding 2).

A worker ended by SIGTERM or SIGKILL (a Stop, a runtime timeout, a reclaim) never
runs its own ``atexit``-registered ``stop_recorded_worker_command_scopes``
(``tools/worker_jail.py``) -- only a clean interpreter exit does. The probe in the
review showed a detached ``setsid sleep 300``'s scope still ``active`` after the
worker process itself had already exited with status 143 (SIGTERM). These tests
pin ``ManagedWorker.close()``'s fix: the OWNER stops that worker's own command
scopes itself, once it has reaped the process, however the run ended.

Same "real child process, mocked systemd call" shape as
``tests/gateway/test_managed_worker_kill_escalation.py``: no real bwrap/systemd-run
needed here -- only ``tools.worker_jail.stop_worker_command_scopes_for_task`` is
stubbed, so these run anywhere, jailed or not.
"""
import signal
import subprocess
import sys

import pytest

from gateway.session_managed_worker import ManagedWorker


def _spawn(code: str) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        close_fds=True,
    )


@pytest.mark.platforms("linux", "macos")
def test_close_stops_this_workers_own_command_scopes_after_sigterm_reaps_it(monkeypatch):
    """A worker that exits cleanly on SIGTERM (the common case: Stop/timeout before
    the 5s SIGKILL escalation) must still have close() stop its own recorded scopes
    -- it never got the chance to run its own atexit hook, since SIGTERM in Python
    does not fire atexit unless the process installs its own handler (it does not
    here)."""
    process = _spawn("import signal, time\n"
                      "signal.signal(signal.SIGTERM, lambda *a: exit(0))\n"
                      "print(1, flush=True)\ntime.sleep(120)")
    assert process.stdout.readline() == b"1\n"

    calls = []
    monkeypatch.setattr(
        "tools.worker_jail.gateway_worker_scope_owner_token", lambda: "hermes-gateway-profa")
    monkeypatch.setattr(
        "tools.worker_jail.stop_worker_command_scopes_for_task",
        lambda owner_token, task_token: calls.append((owner_token, task_token)) or True)

    worker = ManagedWorker(process)
    worker.kanban_task_scope_token = "t_abc123"
    worker.close()

    assert calls == [("hermes-gateway-profa", "t_abc123")]


@pytest.mark.platforms("linux", "macos")
def test_close_stops_this_workers_own_command_scopes_after_sigkill_reaps_it(monkeypatch):
    """A worker that ignores SIGTERM entirely (close() escalates to SIGKILL after the
    5s ack window) must ALSO have its scopes stopped by the owner -- the exact probe
    shape the review ran: `[sigterm] worker exit status 143` with the scope still
    `active` afterwards."""
    process = _spawn("import signal, time\n"
                      "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                      "print(1, flush=True)\ntime.sleep(120)")
    assert process.stdout.readline() == b"1\n"

    calls = []
    monkeypatch.setattr(
        "tools.worker_jail.gateway_worker_scope_owner_token", lambda: "hermes-gateway-profa")
    monkeypatch.setattr(
        "tools.worker_jail.stop_worker_command_scopes_for_task",
        lambda owner_token, task_token: calls.append((owner_token, task_token)) or True)

    worker = ManagedWorker(process)
    worker.kanban_task_scope_token = "t_def456"
    worker.close()

    assert calls == [("hermes-gateway-profa", "t_def456")]


def test_close_skips_the_cleanup_for_a_non_kanban_managed_worker(monkeypatch):
    """A managed worker with no kanban task (the ordinary Bot Chat/custom-provider
    case) never built any command scope in the first place -- close() must not shell
    out for it at all."""
    process = _spawn("print(1, flush=True)\nexit(0)")
    assert process.stdout.readline() == b"1\n"

    calls = []
    monkeypatch.setattr(
        "tools.worker_jail.stop_worker_command_scopes_for_task",
        lambda owner_token, task_token: calls.append((owner_token, task_token)) or True)

    worker = ManagedWorker(process)
    assert worker.kanban_task_scope_token is None
    worker.close()

    assert calls == []


def test_close_cleanup_failure_never_breaks_worker_teardown(monkeypatch):
    """Best-effort: an error stopping the scopes (systemd gone, a transient
    subprocess failure) must never propagate out of close() and break the rest of
    its teardown (pipes/reader/stderr-drain all still need to run)."""
    process = _spawn("print(1, flush=True)\nexit(0)")
    assert process.stdout.readline() == b"1\n"

    def _boom(owner_token, task_token):
        raise RuntimeError("systemctl exploded")

    monkeypatch.setattr("tools.worker_jail.gateway_worker_scope_owner_token", lambda: "hermes-gateway-profa")
    monkeypatch.setattr("tools.worker_jail.stop_worker_command_scopes_for_task", _boom)

    worker = ManagedWorker(process)
    worker.kanban_task_scope_token = "t_boom"
    worker.close()  # must not raise

    assert process.stdin.closed and process.stdout.closed
