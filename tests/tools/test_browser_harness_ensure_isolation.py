"""Round 2 finding: the browser_exec daemon-ensure half-step (tools/browser_use_cli.py's
``_browser_exec_argvs``, *ensure_argv*) keeps sharing the host PID namespace on purpose
(see tests/tools/test_worker_jail.py's sibling probe for that documented exception), but
nothing the model can write may be read or imported by that process.

Split into its own file rather than appended to tests/tools/test_worker_jail.py: that file
is already over the repo's per-file line target (root AGENTS.md: "existing over may only
go down... put new tests in a new test_<stem>_<topic>.py").
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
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
    assert "--unshare-pid" not in ensure_argv  # the documented, still-live exception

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
