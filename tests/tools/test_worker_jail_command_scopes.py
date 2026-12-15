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

import fnmatch
import shutil
from unittest.mock import patch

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
    wj._reset_gateway_worker_scope_owner_token_cache_for_tests()
    yield
    wj._reset_worker_command_scope_tracking_for_tests()
    wj._reset_gateway_worker_scope_owner_token_cache_for_tests()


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


def _real_jail_worker_env(monkeypatch):
    """Like ``_worker_env``, but WITHOUT the fast fake jail (``_stub_jail``): this
    test actually RUNS the wrapped command for real, through the production
    foreground spawn site, so it needs the real ``bwrap``/``systemd-run`` binaries,
    not a faked ``shutil.which``."""
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test")
    monkeypatch.delenv("HERMES_KANBAN_NO_SANDBOX", raising=False)
    monkeypatch.setattr(wj, "_sandbox_switch_enabled", lambda: True)
    wj.reset_probe_cache()


@pytest.mark.allow_real_home_io
def test_a_command_ending_does_not_stop_its_own_scope(monkeypatch, tmp_path):
    """Item 3/6, the mutant that would send this red if a stop were added right after
    a command's own return at the SPAWN SITE (``tools/environments/local.py``'s
    foreground path), not just inside ``_memory_capped_scope_argv`` itself: only
    ``stop_recorded_worker_command_scopes`` (the worker-RUN-end call) may ever stop a
    command's own scope. ``test_memory_scope_records_the_unit_it_builds`` and its
    neighbours above only drive ``wrap_worker_subprocess_argv`` directly -- a stop
    added at the real foreground call site (after the command returns, never inside
    ``wrap_worker_subprocess_argv`` itself) would stay green there. This drives the
    REAL foreground spawn path (``LocalEnvironment.execute``, the same call site
    ``tests/tools/test_worker_jail.py::TestLiveJailProbe::test_local_env_run_bash_call_site_is_jailed``
    exercises) for two commands, the first leaving a detached child behind -- with
    the real bwrap+systemd-run wrap, never a mocked Popen. ``_stop_systemd_unit`` is
    replaced with a SPY, not a bare stub: it still performs the real stop, so the
    run-end cleanup in the ``finally`` block genuinely tears down what this test
    built instead of leaving a live scope (and a `sleep`) on the shared host."""
    _real_jail_worker_env(monkeypatch)
    monkeypatch.setattr("tools.process_registry._systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr("tools.process_registry._systemd_scope_oompolicy_continue_available", lambda: True)
    import tools.process_registry as pr
    real_stop_systemd_unit = pr._stop_systemd_unit
    stop_calls: list[str] = []

    def _spy_stop(unit):
        stop_calls.append(unit)
        return real_stop_systemd_unit(unit)

    monkeypatch.setattr(pr, "_stop_systemd_unit", _spy_stop)

    from tools.environments.local import LocalEnvironment
    with patch.object(LocalEnvironment, "init_session", autospec=True, return_value=None):
        env = LocalEnvironment(cwd=str(tmp_path), timeout=15)
    try:
        result1 = env.execute("setsid sleep 60 >/dev/null 2>&1 & disown; exit 0")
        assert result1["returncode"] == 0, result1["output"]
        assert stop_calls == [], (
            "a single command's own scope must never be stopped by its own spawn "
            f"site returning: {stop_calls}"
        )
        assert len(wj._recorded_command_scopes) == 1

        result2 = env.execute("true")
        assert result2["returncode"] == 0, result2["output"]
        assert stop_calls == [], (
            "a single command's own scope must never be stopped by its own spawn "
            f"site returning: {stop_calls}"
        )
        assert len(wj._recorded_command_scopes) == 2
    finally:
        wj.stop_recorded_worker_command_scopes()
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


def test_stop_all_worker_command_scopes_sweeps_by_this_gateways_own_glob(monkeypatch):
    """The gateway's own belt-and-braces net (item 2): a fleet-wide sweep targets
    THIS gateway's own ``hermes-worker-cmd-<owner_token>-*`` glob directly through
    _stop_systemd_unit, never a single worker's own recorded list (that would miss a
    crashed worker's leftovers entirely, the exact gap this function exists to
    close) -- and never a BARE host-wide glob either (round 1 review finding: that
    reached every OTHER profile's gateway sharing the same user systemd manager)."""
    calls = []
    monkeypatch.setattr("tools.process_registry._stop_systemd_unit", lambda unit: calls.append(unit) or True)
    assert wj.stop_all_worker_command_scopes("hermes-gateway-profa") is True
    assert calls == ["hermes-worker-cmd-hermes-gateway-profa-*"]


def test_stop_all_worker_command_scopes_glob_differs_per_gateway_owner_token():
    """Item 4: two different gateways (profiles) must never compute the same sweep
    glob -- otherwise one profile's gateway restarting would still reach another's
    in-flight workers, exactly the bug the round 1 review found."""
    glob_a = wj._worker_command_scope_glob("hermes-gateway-profa")
    glob_b = wj._worker_command_scope_glob("hermes-gateway-profb")
    assert glob_a != glob_b
    assert glob_a.startswith(wj._WORKER_COMMAND_SCOPE_PREFIX)
    assert glob_b.startswith(wj._WORKER_COMMAND_SCOPE_PREFIX)


def test_default_owner_token_never_prefix_matches_a_profile_gateways_in_either_direction(monkeypatch):
    """Round 2 review finding 1: round 1's own test above only ever compared two
    PROFILE names against each other (``profa``/``profb``), never the bare DEFAULT
    install's name against a profile's -- the exact live collision Probe A found:
    ``hermes-gateway`` (default) is a literal string prefix of
    ``hermes-gateway-zzrev319`` (profile), so a real
    ``systemctl --user list-units 'hermes-worker-cmd-hermes-gateway-*'`` (the default
    gateway's own sweep glob) also selected a profile gateway's worker-command scope.
    Drives the real ``gateway_worker_scope_owner_token()`` (not a hand-picked string)
    under each service name and checks BOTH directions -- the sweep glob (task_token=None)
    and the narrower per-task glob -- with fnmatch against a unit name shaped exactly like
    ``_memory_capped_scope_argv`` builds one. Goes red on the pre-fix naming (the raw
    sanitized service name used bare as the owner token), since the default's glob then
    matches the profile's unit in the default-reaches-profile direction."""
    import fnmatch
    wj._reset_gateway_worker_scope_owner_token_cache_for_tests()
    monkeypatch.setattr("hermes_cli.gateway.get_service_name", lambda: "hermes-gateway")
    owner_default = wj.gateway_worker_scope_owner_token()
    wj._reset_gateway_worker_scope_owner_token_cache_for_tests()
    monkeypatch.setattr("hermes_cli.gateway.get_service_name", lambda: "hermes-gateway-zzrev319")
    owner_profile = wj.gateway_worker_scope_owner_token()
    wj._reset_gateway_worker_scope_owner_token_cache_for_tests()
    assert owner_default != owner_profile

    task = "t_rev319a"
    default_unit = f"hermes-worker-cmd-{owner_default}-{task}-079712d9dc07.scope"
    profile_unit = f"hermes-worker-cmd-{owner_profile}-{task}-079712d9dc07.scope"

    # Direction 1: the DEFAULT gateway's sweep/per-task glob must never reach a
    # PROFILE gateway's worker-command scope (the live collision Probe A hit).
    assert not fnmatch.fnmatch(profile_unit, wj._worker_command_scope_glob(owner_default))
    assert not fnmatch.fnmatch(profile_unit, wj._worker_command_scope_glob(owner_default, task))
    # Direction 2: a PROFILE gateway's glob must never reach the DEFAULT's scope either.
    assert not fnmatch.fnmatch(default_unit, wj._worker_command_scope_glob(owner_profile))
    assert not fnmatch.fnmatch(default_unit, wj._worker_command_scope_glob(owner_profile, task))


def test_stop_worker_command_scopes_for_task_glob_is_narrower_than_the_gateway_sweep(monkeypatch):
    """Item 2's owner-side per-worker stop must never reach a SIBLING worker of the
    same gateway still legitimately running its own commands: its glob carries both
    the gateway's own owner token AND this one worker's task token, which is strictly
    narrower than (and still a match under) the gateway-wide sweep's own glob."""
    calls = []
    monkeypatch.setattr("tools.process_registry._stop_systemd_unit", lambda unit: calls.append(unit) or True)
    assert wj.stop_worker_command_scopes_for_task("hermes-gateway-profa", "t_abc123") is True
    assert calls == ["hermes-worker-cmd-hermes-gateway-profa-t_abc123-*"]
    other_worker_glob = wj._worker_command_scope_glob("hermes-gateway-profa", "t_other")
    assert other_worker_glob != calls[0]


@pytest.mark.allow_real_home_io
def test_memory_scope_unit_name_embeds_the_gateway_owner_and_task_tokens(monkeypatch):
    """Item 2/4: the unit name a real command scope gets built with must carry BOTH
    this gateway's own owner token (set via HERMES_GATEWAY_WORKER_SCOPE_OWNER at
    worker spawn -- see gateway/session_kanban.py::bind_worker_context) and this
    worker's own kanban task token, so both the gateway-wide sweep and the owner's
    per-worker stop can find it by their own globs."""
    _worker_env(monkeypatch)
    monkeypatch.setenv("HERMES_GATEWAY_WORKER_SCOPE_OWNER", "hermes-gateway-profa")
    monkeypatch.setattr("tools.process_registry._systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr("tools.process_registry._systemd_scope_oompolicy_continue_available", lambda: True)

    argv = wj.wrap_worker_subprocess_argv(["true"])

    unit_name = argv[argv.index("--unit") + 1]
    prefix = "hermes-worker-cmd-hermes-gateway-profa-t_test-"
    assert unit_name.startswith(prefix), unit_name
    suffix = unit_name[len(prefix):]
    assert len(suffix) == 12 and all(c in "0123456789abcdef" for c in suffix), unit_name
    assert fnmatch.fnmatch(f"{unit_name}.scope", wj._worker_command_scope_glob("hermes-gateway-profa"))
    assert fnmatch.fnmatch(f"{unit_name}.scope", wj._worker_command_scope_glob("hermes-gateway-profa", "t_test"))
    assert not fnmatch.fnmatch(f"{unit_name}.scope", wj._worker_command_scope_glob("hermes-gateway-profb"))
    wj.reset_probe_cache()
