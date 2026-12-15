"""Per-command systemd scope bookkeeping (tools/worker_jail.py).

Split out of test_worker_jail.py (already at the file-size target) per
root AGENTS.md's facade+siblings rule: new tests get a new topical file
rather than growing an already-capped one further.

Covers the fix for the security review's PR #23 caveat: a worker command
that detaches a process past its own lifetime (``setsid sleep 93``, a tool
that daemonises itself) used to leave its ``hermes-worker-cmd-*.scope``
running forever -- nothing ever recorded the unit name, so nothing ever
stopped it. Three things are proven here:
  1. every scope ``_memory_capped_scope_argv`` builds is recorded by its
     exact unit name;
  2. ``stop_recorded_worker_command_scopes`` (the worker-RUN-end call) stops
     every scope recorded so far and forgets them, and the lazy ``atexit``
     hook that calls it is registered exactly once;
  3. wrapping (and "running") a single command never stops its own scope --
     only the run-end call may, which is what lets a command's own
     intentionally-detached daemon (the browser-harness daemon) keep serving
     every later command in the same run.
``stop_all_worker_command_scopes`` (the gateway's own belt-and-braces sweep,
by the shared glob, for a worker that never got to run its own exit hook) is
covered here too.
"""
from __future__ import annotations

import shutil

import pytest

from tools import worker_jail as wj


def _stub_jail(monkeypatch):
    """A fast, real-bwrap-free jail: these tests only care about the OUTER
    systemd-run wrap wrap_worker_subprocess_argv adds, not the inner bwrap
    argv itself, so build_jail_argv's own probe is stubbed to succeed."""
    monkeypatch.setattr(wj, "_bwrap_usable", lambda: (True, ""))
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")


def _worker_env(monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test")
    monkeypatch.delenv("HERMES_KANBAN_NO_SANDBOX", raising=False)
    monkeypatch.setattr(wj, "_sandbox_switch_enabled", lambda: True)
    wj.reset_probe_cache()
    _stub_jail(monkeypatch)


@pytest.fixture(autouse=True)
def _reset_recorded_command_scopes():
    """Every test in this module shares wj's module-level recorded-scope list; reset it
    before AND after so a test that records scopes (or leaves the exit hook registered)
    cannot leak into its neighbours."""
    wj._reset_worker_command_scope_tracking_for_tests()
    yield
    wj._reset_worker_command_scope_tracking_for_tests()


@pytest.mark.allow_real_home_io
def test_memory_scope_records_the_unit_it_builds(monkeypatch):
    """Point 1: every scope _memory_capped_scope_argv actually builds is recorded by
    its exact unit name (the same one systemd-run was told to use), not merely counted
    -- stop_recorded_worker_command_scopes (below) needs the real name to target it."""
    _worker_env(monkeypatch)
    monkeypatch.setattr("tools.process_registry._systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr("tools.process_registry._systemd_scope_oompolicy_continue_available", lambda: True)

    argv = wj.wrap_worker_subprocess_argv(["true"])

    unit_name = argv[argv.index("--unit") + 1]
    assert unit_name.startswith("hermes-worker-cmd-")
    # systemd-run auto-appends ".scope" to a --unit name that lacks it when run with
    # --scope (same convention ProcessRegistry._scope_argv's own systemd_unit field
    # documents) -- the recorded name must be the one systemctl will actually see live.
    assert wj._recorded_command_scopes == [f"{unit_name}.scope"]
    wj.reset_probe_cache()


@pytest.mark.allow_real_home_io
def test_memory_scope_builds_no_record_when_systemd_unavailable(monkeypatch):
    """Item 4: when systemd-run can't be used at all, nothing is wrapped and nothing is
    recorded -- there is no scope for stop_recorded_worker_command_scopes to chase."""
    _worker_env(monkeypatch)
    monkeypatch.setattr("tools.process_registry._systemd_run_user_scope_available", lambda: False)
    monkeypatch.setattr(wj, "_memory_scope_unavailable_logged", False)

    wj.wrap_worker_subprocess_argv(["true"])

    assert wj._recorded_command_scopes == []


@pytest.mark.allow_real_home_io
def test_a_command_ending_does_not_stop_its_own_scope(monkeypatch):
    """Item 3, the mutant that would send this red if the stop call were moved into
    _memory_capped_scope_argv itself: wrapping (and 'running') one command must never
    call _stop_systemd_unit by itself -- only stop_recorded_worker_command_scopes (the
    worker-RUN-end call) may. This is what lets a command's own intentionally-detached
    daemon (the browser-harness daemon) keep serving every LATER command in the same
    run: if the scope were stopped the instant its own command's argv returned, that
    daemon's cgroup would be torn down with it immediately."""
    _worker_env(monkeypatch)
    monkeypatch.setattr("tools.process_registry._systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr("tools.process_registry._systemd_scope_oompolicy_continue_available", lambda: True)
    stop_calls = []
    monkeypatch.setattr("tools.process_registry._stop_systemd_unit", lambda unit: stop_calls.append(unit) or True)

    wj.wrap_worker_subprocess_argv(["true"])  # one command, built and "run" (simulated)

    assert stop_calls == [], "a single command's own scope must never be stopped by wrapping it"
    assert len(wj._recorded_command_scopes) == 1  # still pending for the run's own end
    wj.reset_probe_cache()


@pytest.mark.allow_real_home_io
def test_stop_recorded_worker_command_scopes_stops_every_recorded_unit_and_forgets_them(monkeypatch):
    """Item 2: a worker run that built several per-command scopes (sequential
    terminal/execute_code/browser_exec commands) has ALL of them stopped, by name,
    when the run ends -- the proof's shape (before/after), minus the live systemctl
    call itself (that's the live probe in test_worker_jail.py::TestLiveJailProbe)."""
    _worker_env(monkeypatch)
    monkeypatch.setattr("tools.process_registry._systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr("tools.process_registry._systemd_scope_oompolicy_continue_available", lambda: True)
    stop_calls = []
    monkeypatch.setattr("tools.process_registry._stop_systemd_unit", lambda unit: stop_calls.append(unit) or True)

    argv1 = wj.wrap_worker_subprocess_argv(["true"])
    argv2 = wj.wrap_worker_subprocess_argv(["true"])
    unit1 = f"{argv1[argv1.index('--unit') + 1]}.scope"
    unit2 = f"{argv2[argv2.index('--unit') + 1]}.scope"
    assert len(wj._recorded_command_scopes) == 2

    wj.stop_recorded_worker_command_scopes()

    assert sorted(stop_calls) == sorted([unit1, unit2])
    assert wj._recorded_command_scopes == []  # forgotten: a second call stops nothing more
    wj.reset_probe_cache()


def test_stop_recorded_worker_command_scopes_noop_with_nothing_recorded():
    """A worker run that built no scopes at all (sandbox off, systemd unavailable, an
    interactive session) must never shell out to systemctl -- _stop_systemd_unit is a
    real subprocess call, and calling it with nothing to stop would be pure overhead on
    every single such run, since this fires on every process exit once registered."""
    calls = []
    import tools.process_registry as pr
    orig = pr._stop_systemd_unit
    pr._stop_systemd_unit = lambda unit: calls.append(unit)
    try:
        wj.stop_recorded_worker_command_scopes()
    finally:
        pr._stop_systemd_unit = orig
    assert calls == []


@pytest.mark.allow_real_home_io
def test_recording_registers_the_atexit_hook_exactly_once(monkeypatch):
    """The worker-run-end half of the cleanup must fire even for a process that never
    explicitly calls stop_recorded_worker_command_scopes itself (a real worker's normal
    interpreter exit) -- registered lazily on the FIRST scope recorded, and only once
    even across many commands in the same run (a second atexit.register of the same
    function would run the stop sweep twice, harmlessly but needlessly)."""
    _worker_env(monkeypatch)
    monkeypatch.setattr("tools.process_registry._systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr("tools.process_registry._systemd_scope_oompolicy_continue_available", lambda: True)
    registered = []
    monkeypatch.setattr(wj.atexit, "register", lambda fn: registered.append(fn))

    wj.wrap_worker_subprocess_argv(["true"])
    wj.wrap_worker_subprocess_argv(["true"])
    wj.wrap_worker_subprocess_argv(["true"])

    assert registered == [wj.stop_recorded_worker_command_scopes]
    wj.reset_probe_cache()


def test_stop_all_worker_command_scopes_sweeps_by_the_shared_glob(monkeypatch):
    """The gateway's own belt-and-braces net (item 2): a fleet-wide sweep targets the
    shared hermes-worker-cmd-* glob directly through _stop_systemd_unit, never a single
    worker's own recorded list (that would miss a crashed worker's leftovers entirely,
    the exact gap this function exists to close)."""
    calls = []
    monkeypatch.setattr("tools.process_registry._stop_systemd_unit", lambda unit: calls.append(unit) or True)
    assert wj.stop_all_worker_command_scopes() is True
    assert calls == [wj.WORKER_COMMAND_SCOPE_GLOB]
