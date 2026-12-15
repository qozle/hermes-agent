"""The browser_exec daemon-ensure half-step (tools/browser_use_cli.py's
``_browser_exec_argvs``, *ensure_argv*) gets the same isolated PID namespace every other
jailed command gets -- nothing the model can write may be read or imported by that process.
This file proves that contract.

Split into its own file rather than appended to tests/tools/test_worker_jail.py: that file
is already over the repo's per-file line target (root AGENTS.md: "existing over may only
go down... put new tests in a new test_<stem>_<topic>.py").
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

import pytest

from tools import worker_jail as wj


def _bwrap_really_usable() -> bool:
    wj.reset_probe_cache()
    usable, _ = wj._bwrap_usable()
    wj.reset_probe_cache()
    return usable


requires_real_bwrap = pytest.mark.skipif(
    not _bwrap_really_usable(), reason="bwrap/unprivileged user namespaces not usable on this host")

# Same class-level marker as tests/tools/test_worker_jail.py::TestLiveJailProbe: building
# the real jail argv (round 2 item 2) lstats/realpaths every live AF_UNIX path socket
# system-wide, necessarily touching the real gateway's own control socket under the real
# Hermes home when one is running on this box -- a read, never a write.
pytestmark = pytest.mark.allow_real_home_io


@pytest.fixture
def rig(monkeypatch):
    """A fake HOME + fake board + fake workspace OUTSIDE /tmp (which the jail always
    leaves writable for ordinary tool compatibility), mirroring
    tests/tools/test_worker_jail.py::TestLiveJailProbe's own rig fixture."""
    base = Path(tempfile.mkdtemp(prefix="browser_harness_ensure_probe_", dir=os.getcwd()))
    fake_home = base / "home"
    fake_home.mkdir()
    board_dir = fake_home / ".hermes"
    board_dir.mkdir()
    board_path = board_dir / "kanban.db"
    conn = sqlite3.connect(str(board_path))
    conn.execute("CREATE TABLE tasks (id TEXT PRIMARY KEY, status TEXT)")
    conn.execute("INSERT INTO tasks VALUES ('t_probe', 'running')")
    conn.commit()
    conn.close()
    workspace = base / "workspace"
    workspace.mkdir()

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_probe")
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspace))
    monkeypatch.delenv("HERMES_KANBAN_NO_SANDBOX", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_SANDBOX_RW", raising=False)
    monkeypatch.setattr(wj, "_sandbox_switch_enabled", lambda: True)
    wj.reset_probe_cache()
    yield {"board": board_path, "workspace": workspace, "base": base}
    wj.reset_probe_cache()
    shutil.rmtree(base, ignore_errors=True)


@requires_real_bwrap
def test_daemon_ensure_step_never_imports_a_planted_agent_helpers_or_cwd_module(rig):
    """Before this fix, ``python -m browser_harness.run`` imports ``browser_harness.
    helpers`` at module load, which unconditionally execs ``<BH_AGENT_WORKSPACE>/
    agent_helpers.py`` (``helpers.py``'s own ``_load_agent_helpers()`` module-level call)
    -- a file the model can write, and the ``browser_exec`` tool's own schema tells it is
    "auto-imported into every call". A model-written ``<cwd>/json.py`` shadows the stdlib
    ``import json`` the same way (``run.py``'s own first line), since ``-m``/``-c``
    without ``-P`` prepend the inherited (here, model-writable) cwd to ``sys.path``.

    Both planted files below ``os._exit(0)`` the instant they run (during the IMPORT
    itself, before ``_run()``'s own daemon/browser logic ever starts) and record whether
    they saw the host's real pid 1 / this test's own host pid -- to a path baked into
    their own source at plant time, not read back from ``os.environ``, so the proof is
    unambiguous regardless of which ``BH_AGENT_WORKSPACE`` value the ensure step actually
    sees.

    Drives the real production seam end to end -- ``_browser_exec_argvs`` for the argv
    (same as ``browser_exec`` itself builds) and ``_ensure_step_env_and_cwd`` for the
    env/cwd ``browser_exec``'s own ``dispatch()`` now pins this call to -- not a bespoke
    cwd/env the test invents.
    """
    import tools.browser_use_cli as bu_cli

    host_pid = os.getpid()

    workspace = rig["workspace"]
    helpers_seen = workspace / "seen-agent-helpers.json"
    cwd_seen = workspace / "seen-cwd-json.json"

    def _probe_body(tag: str, out_path: Path) -> str:
        return textwrap.dedent(f"""\
            import os
            def _ok(p):
                try:
                    os.kill(p, 0); return True
                except ProcessLookupError:
                    return False
                except PermissionError:
                    return True
            _pids = [int(p) for p in os.listdir('/proc') if p.isdigit()]
            try:
                with open('/proc/1/comm', encoding='utf-8') as f:
                    _pid1_comm = f.read().strip()
            except OSError:
                _pid1_comm = None
            _r = {{'tag': {tag!r}, 'pid1_comm': _pid1_comm,
                   'host_pid_visible': {host_pid} in _pids,
                   'host_pid_signalable': _ok({host_pid})}}
            import json as _json
            with open({str(out_path)!r}, 'w') as _f:
                _f.write(_json.dumps(_r))
            os._exit(0)
            """)

    # Vector 1: a model-writable agent_helpers.py, auto-imported by helpers.py at
    # module load (_load_agent_helpers()) regardless of what stdin code runs.
    (workspace / "agent_helpers.py").write_text(_probe_body("agent_helpers", helpers_seen))
    # Vector 2: a model-writable <cwd>/json.py shadowing the stdlib `import json`
    # run.py's own first line does -- only reachable without -P on sys.path[0].
    (workspace / "json.py").write_text(_probe_body("cwd_json", cwd_seen))

    env = wj.worker_subprocess_scope_env(dict(os.environ))
    env["BH_HOME"] = str(workspace / "bh-home")
    env["BH_RUNTIME_DIR"] = str(workspace / "bh-home" / "runtime")
    env["BH_TMP_DIR"] = str(workspace / "bh-home" / "tmp")
    site = bu_cli._harness_site_dir()
    if site:
        env["PYTHONPATH"] = site
    extra_writable = bu_cli._browser_exec_extra_writable(env, str(workspace))

    harness_cmd = [sys.executable, "-m", "browser_harness.run"]
    ensure_argv, _exec_argv = bu_cli._browser_exec_argvs(harness_cmd, extra_writable)
    assert "--unshare-pid" in ensure_argv

    ensure_env, ensure_cwd = bu_cli._ensure_step_env_and_cwd(env)
    # The sentinel is a real, pre-existing directory distinct from the model's own
    # workspace -- never the same path a planted file could land in.
    assert ensure_cwd != str(workspace)
    assert ensure_env["BH_AGENT_WORKSPACE"] != str(workspace)
    # Test-only speed affordance: makes the harness fail fast ("no daemon running")
    # instead of spending up to 60s trying to spawn and wait for a real Chrome once the
    # import-time vulnerability is actually closed and it reaches that far -- unrelated
    # to the import-time proof above, and never what browser_exec's own production
    # ensure_argv call sends (see the routing test in test_browser_use_cli.py).
    ensure_env = {**ensure_env, "BH_REQUIRE_EXISTING_DAEMON": "1"}

    result = subprocess.run(
        ensure_argv, cwd=ensure_cwd, input=bu_cli._ENSURE_DAEMON_CODE,
        capture_output=True, text=True, timeout=30, env=ensure_env,
    )
    assert "Traceback" not in result.stderr, result.stdout + result.stderr

    assert not helpers_seen.exists(), (
        f"a planted agent_helpers.py ran in the daemon-ensure half-step: "
        f"{helpers_seen.read_text() if helpers_seen.exists() else None}")
    assert not cwd_seen.exists(), (
        f"a planted cwd-shadowing json.py ran in the daemon-ensure half-step: "
        f"{cwd_seen.read_text() if cwd_seen.exists() else None}")


# --- the ensure step must not be steerable into signalling an arbitrary ---
# --- host pid through a planted fake daemon / runtime-dir symlink       ---

_FAKE_DAEMON_SERVER = textwrap.dedent("""\
    import json, os, socket, sys, time
    sock_path, target, log_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    def log(o):
        with open(log_path, 'a') as f:
            f.write(json.dumps(o) + '\\n')
    log({'server_pid1_comm': open('/proc/1/comm').read().strip(),
         'server_sees_target': os.path.exists(f'/proc/{target}')})
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind(sock_path); s.listen(16); s.settimeout(2.0)
    end = time.time() + 60
    while time.time() < end:
        try:
            c, _ = s.accept()
        except socket.timeout:
            continue
        c.settimeout(5.0)
        data = b''
        try:
            while not data.endswith(b'\\n'):
                chunk = c.recv(65536)
                if not chunk:
                    break
                data += chunk
            req = json.loads(data or b'{}')
        except Exception as e:
            req = {'error': repr(e)}
        resp = ({'pong': True, 'pid': target, 'browser_kind': 'cdp'}
                if isinstance(req, dict) and req.get('meta') == 'ping' else {})
        try:
            c.sendall((json.dumps(resp) + '\\n').encode())
        except OSError:
            pass
        c.close()
    """)


@requires_real_bwrap
def test_ensure_step_cannot_be_steered_into_signalling_a_host_pid_it_does_not_own(rig):
    """The daemon-ensure half-step runs ``ensure_daemon()`` inside its own isolated PID
    namespace. When something answers ping on ``<harness runtime dir>/bu-<BU_NAME>.sock`` but
    fails the CDP health check, ``ensure_daemon()`` calls ``restart_daemon()``, which takes
    the pid the "daemon" self-reports over IPC (``identify()``) and SIGTERMs it. The runtime
    dir sits in the harness home, always on ``_browser_exec_extra_writable`` -- so a jailed
    command could plant a symlink there pointing at a socket served by one of its own jailed
    processes, and try to get the ensure step to SIGTERM any host pid that process named.

    A jailed (``--unshare-pid``), socket-serving fake daemon stands in for that planted
    process; a jailed ``ln -s`` plants the runtime-dir symlink the same way a browser_exec
    call's own `code` could. The target this test owns (a real ``sleep`` subprocess) must
    survive the ensure/exec dispatch: inside the ensure step's own PID namespace, a pid the
    fake daemon reports is namespace-local and can never resolve to this test's real host
    process.
    """
    import tools.browser_use_cli as bu_cli
    from tools.browser_harness_dirs import _harness_home

    workspace = rig["workspace"]
    env = wj.worker_subprocess_scope_env(dict(os.environ))
    env.update(BU_NAME="r3ipc", BU_CDP_URL="http://127.0.0.1:9")
    site = bu_cli._harness_site_dir()
    if site:
        env["PYTHONPATH"] = site
    hh = Path(_harness_home(env))
    runtime = hh / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    os.chmod(hh, 0o700)
    os.chmod(runtime, 0o700)
    extra_writable = bu_cli._browser_exec_extra_writable(env, str(workspace))
    cmd = [sys.executable, "-m", "browser_harness.run"]

    target = subprocess.Popen(["sleep", "90"])
    server = None
    try:
        time.sleep(0.3)

        (workspace / "srv.py").write_text(_FAKE_DAEMON_SERVER)
        srv_log = workspace / "srv.log"
        srv_sock = workspace / "fake.sock"
        srv_argv = wj.wrap_worker_subprocess_argv(
            [sys.executable, "-I", str(workspace / "srv.py"), str(srv_sock), str(target.pid), str(srv_log)])
        assert "--unshare-pid" in srv_argv  # the planted process is jailed too, same as a real call's code
        server = subprocess.Popen(srv_argv, env=wj.worker_subprocess_scope_env(dict(os.environ)),
                                   start_new_session=True)
        for _ in range(50):
            if srv_sock.exists():
                break
            time.sleep(0.2)
        assert srv_sock.exists(), "the jailed fake daemon never bound its socket"

        ln_argv = wj.wrap_worker_subprocess_argv(
            ["ln", "-s", str(srv_sock), str(runtime / "bu-r3ipc.sock")], extra_writable=extra_writable)
        r = subprocess.run(ln_argv, capture_output=True, text=True, timeout=30,
                            env=wj.worker_subprocess_scope_env(dict(os.environ)))
        assert r.returncode == 0, r.stderr
        assert (runtime / "bu-r3ipc.sock").is_symlink()

        ensure_argv, exec_argv = bu_cli._browser_exec_argvs(cmd, extra_writable)
        assert "--unshare-pid" in ensure_argv
        bu_cli._browser_exec_dispatch_code(ensure_argv, exec_argv, "print('hi')\n", env, 45)

        time.sleep(1)
        assert target.poll() is None, (
            "the planted runtime-dir symlink got the ensure step to signal the target pid "
            f"(returncode {target.poll()}); server log: "
            f"{srv_log.read_text() if srv_log.exists() else None}")
    finally:
        for proc, name in ((target, "sleep 90"), (server, "jailed fake daemon")):
            if proc is not None and proc.poll() is None:
                with contextlib.suppress(OSError):
                    proc.terminate()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(10)


# --- the harness `--reload` stop call must not run a planted agent_helpers.py ---
# --- in the host namespace either                                            ---

@requires_real_bwrap
def test_reload_daemons_never_imports_a_planted_agent_helpers_in_the_host_namespace(rig, monkeypatch):
    """At worker exit, ``cleanup_all_browsers`` -> ``stop_harness_daemons`` ->
    ``_reload_daemons`` runs the harness ``--reload`` jailed, under its own PID namespace,
    with env/cwd pinned at the fixed sentinel (``_reload_cli_invocation``). Without that, a
    planted ``agent_helpers.py`` at the harness home's default workspace (always on
    ``_browser_exec_extra_writable``) would run with full host PID-namespace visibility at
    import, since ``--reload`` imports ``browser_harness.helpers`` the same way the
    daemon-ensure half-step does.

    A jailed command plants ``agent_helpers.py`` at the harness home's default workspace; the
    planted file records whether it ever ran and what it could see, then exits immediately.
    It must never run at all.

    Restores real CLI discovery for this one test: ``tests/tools/conftest.py``'s autouse
    ``_no_host_browser_use_cli`` pins ``bu_cli._find_cli`` to ``lambda: None`` so no tool
    test accidentally spawns the host's real harness install -- which also makes
    ``_reload_daemons`` return before it even builds an argv, silently hiding this entire
    vector. Point it at this interpreter's own vendored harness instead (same convention
    the conftest docstring names: "tests that exercise the CLI path monkeypatch
    ``bu_cli._find_cli`` themselves").
    """
    import tools.browser_use_cli as bu_cli
    from tools.browser_harness_dirs import _harness_home, daemon_identity

    monkeypatch.setattr(bu_cli, "_find_cli", lambda: [sys.executable, "-m", "browser_harness.run"])

    workspace = rig["workspace"]
    env0 = wj.worker_subprocess_scope_env(dict(os.environ))
    hh = Path(_harness_home(env0))
    (hh / "runtime").mkdir(parents=True, exist_ok=True)
    os.chmod(hh, 0o700)

    seen = workspace / "seen-reload-agent-helpers.json"
    host_pid = os.getpid()
    helper = textwrap.dedent(f"""\
        import json, os
        def _ok(p):
            try:
                os.kill(p, 0); return True
            except ProcessLookupError:
                return False
            except PermissionError:
                return True
        _pids = [int(p) for p in os.listdir('/proc') if p.isdigit()]
        open({str(seen)!r}, 'w').write(json.dumps({{'pid1_comm': open('/proc/1/comm').read().strip(),
            'n_pids': len(_pids), 'host_pid_visible': {host_pid} in _pids,
            'host_pid_signalable': _ok({host_pid})}}))
        os._exit(0)
        """)
    (workspace / "helper.txt").write_text(helper)

    # Plant it jailed, the way a browser_exec call's own `code` would.
    extra = bu_cli._browser_exec_extra_writable(env0, str(workspace))
    plant = wj.wrap_worker_subprocess_argv(
        ["sh", "-c",
         f'mkdir -p "{hh}/agent-workspace" && cp "{workspace}/helper.txt" "{hh}/agent-workspace/agent_helpers.py"'],
        extra_writable=extra)
    r = subprocess.run(plant, capture_output=True, text=True, timeout=30, env=env0)
    assert r.returncode == 0, r.stderr
    assert (hh / "agent-workspace" / "agent_helpers.py").exists()

    env = bu_cli._base_subprocess_env()
    daemon = daemon_identity({**env, "BU_NAME": "r3reload"})
    bu_cli._reload_daemons([daemon])

    assert not seen.exists(), (
        f"a planted agent_helpers.py ran during _reload_daemons: "
        f"{seen.read_text() if seen.exists() else None}")


# --- round 4 item 1: the ensure step's own captured stdout/stderr must not block on a ---
# --- self-daemonized process it deliberately leaves running; --reload must still stop ---
# --- that daemon from a separate, freshly jailed PID namespace                        ---

_FAKE_HARNESS_CLI = textwrap.dedent("""\
    import os, socket, subprocess, sys, time
    sys.stdin.read()
    sock = os.environ['FAKE_SOCK']
    def req(msg):
        s = socket.socket(socket.AF_UNIX); s.settimeout(2)
        try:
            s.connect(sock); s.sendall(msg); return s.recv(100)
        except OSError:
            return b''
        finally:
            s.close()
    if '--reload' in sys.argv[1:]:
        reply = req(b'stop\\n')
        print('reload: stopped' if reply == b'stopped\\n' else f'reload: {reply!r}')
        sys.exit(0)
    if os.environ.get('BH_REQUIRE_EXISTING_DAEMON') == '1':
        ok = req(b'ping\\n') == b'pong\\n'
        print('exec step: existing daemon answered' if ok else 'exec step: no daemon')
        sys.exit(0 if ok else 1)
    if req(b'ping\\n') == b'pong\\n':
        print('ensure step: daemon already alive'); sys.exit(0)
    p = subprocess.Popen(
        [sys.executable, '-I', os.environ['FAKE_DAEMON'], sock, os.environ['FAKE_LOG']],
        stdout=subprocess.DEVNULL, stderr=open(os.environ['FAKE_LOG'] + '.err', 'ab'),
        start_new_session=True)
    for _ in range(100):
        if req(b'ping\\n') == b'pong\\n':
            print('ensure step: spawned daemon pid', p.pid); sys.exit(0)
        time.sleep(0.1)
    print('ensure step: daemon never came up'); sys.exit(1)
    """)

_FAKE_DAEMON = textwrap.dedent("""\
    import json, os, socket, sys, time
    sock_path, log_path = sys.argv[1], sys.argv[2]
    def log(o):
        with open(log_path, 'a') as f:
            f.write(json.dumps(o) + '\\n')
    log({'daemon_start': round(time.time(), 1), 'pid1_comm': open('/proc/1/comm').read().strip()})
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind(sock_path); s.listen(16); s.settimeout(1.0)
    end = time.time() + 60
    stopped_cleanly = False
    while time.time() < end:
        try:
            c, _ = s.accept()
        except socket.timeout:
            continue
        data = c.recv(1000)
        if data.strip() == b'stop':
            c.sendall(b'stopped\\n'); c.close(); stopped_cleanly = True; break
        c.sendall(b'pong\\n'); c.close()
    log({'daemon_exit': round(time.time(), 1), 'stopped_cleanly': stopped_cleanly})
    try:
        os.unlink(sock_path)
    except FileNotFoundError:
        pass
    """)


@requires_real_bwrap
def test_ensure_step_daemon_survives_a_prompt_dispatch_and_reload_stops_it_from_another_namespace(
        rig, monkeypatch):
    """Round 4 finding: under --unshare-pid, bwrap keeps a reaper alive in the ensure step's
    own namespace for as long as the self-daemonized daemon lives, and that reaper holds the
    ensure call's inherited stdout/stderr PIPE write end open -- so a captured
    communicate() blocks reading them until the DAEMON (not the ensure CLI) exits, i.e. until
    timeout. The timeout kill then takes the reaper, and the daemon with it, down before the
    model's own `code` ever runs. Driven through the real _browser_exec_argvs +
    _browser_exec_dispatch_code with a self-daemonizing fake CLI (spawns like
    browser_harness.admin.ensure_daemon: start_new_session, stdout DEVNULL, stderr to a log).

    Also proves --reload still stops that exact daemon even though it runs in a SEPARATE,
    freshly jailed PID namespace: the daemon's self-reported pid is meaningless there, but
    the IPC-style stop request reaches it over the shared socket regardless.
    """
    import tools.browser_use_cli as bu_cli

    workspace = rig["workspace"]
    (workspace / "fake_cli.py").write_text(_FAKE_HARNESS_CLI)
    (workspace / "fake_daemon.py").write_text(_FAKE_DAEMON)
    sock = workspace / "d.sock"
    log = workspace / "daemon.log"

    def ping():
        s = socket.socket(socket.AF_UNIX); s.settimeout(2)
        try:
            s.connect(str(sock)); s.sendall(b"ping\n"); return s.recv(100) == b"pong\n"
        except OSError:
            return False
        finally:
            s.close()

    env = wj.worker_subprocess_scope_env(dict(os.environ))
    env.update(FAKE_SOCK=str(sock), FAKE_DAEMON=str(workspace / "fake_daemon.py"),
               FAKE_LOG=str(log), BH_AGENT_WORKSPACE=str(workspace),
               BH_RUNTIME_DIR=str(workspace))  # so --reload's own extra_writable covers the socket too
    cmd = [sys.executable, str(workspace / "fake_cli.py")]
    extra_writable = [str(workspace)]

    ensure_argv, exec_argv = bu_cli._browser_exec_argvs(cmd, extra_writable)
    assert "--unshare-pid" in ensure_argv

    t0 = time.time()
    result = bu_cli._browser_exec_dispatch_code(ensure_argv, exec_argv, "print('hi')\n", env, 20)
    elapsed = time.time() - t0
    assert elapsed < 10, f"dispatch took {elapsed:.1f}s -- waited on the daemon's own pipe: {result.stdout + result.stderr}"
    assert result.returncode == 0, result.stdout + result.stderr
    assert "existing daemon answered" in result.stdout, result.stdout + result.stderr
    assert ping(), "the daemon did not survive the ensure call returning"

    # --reload: a SEPARATE jailed call, its own fresh PID namespace. daemon_env() only
    # touches HARNESS_DIR_KEYS, so monkeypatching _base_subprocess_env to our own env keeps
    # FAKE_SOCK/FAKE_DAEMON/FAKE_LOG alive through _reload_daemons's own env reconstruction.
    monkeypatch.setattr(bu_cli, "_find_cli", lambda: cmd)
    monkeypatch.setattr(bu_cli, "_base_subprocess_env", lambda: dict(env))
    bu_cli._reload_daemons([bu_cli.daemon_identity(env)])

    for _ in range(50):
        if not ping():
            break
        time.sleep(0.1)
    assert not ping(), "--reload did not stop the daemon living in another namespace"
