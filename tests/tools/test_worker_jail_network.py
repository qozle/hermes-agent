"""F1506 item 4: the dispatcher-owned worker jail (tools/worker_jail.py) shares
the host's network namespace.

Split out of test_worker_jail.py (same reason as every other topical sibling in
this repo: an already-at-cap file grows by moving new tests into their own
``test_<stem>_<topic>.py`` rather than past the FILE_LINES target). Same rig
shape as ``TestLiveJailProbe`` there, kept minimal and self-contained since
these two tests need nothing from that class but ``wrap_worker_subprocess_argv``
and a live bwrap.
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import tempfile
import threading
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


@requires_real_bwrap
class TestJailSharesTheNetworkNamespace:
    pytestmark = pytest.mark.allow_real_home_io

    @pytest.fixture
    def rig(self, monkeypatch):
        base = Path(tempfile.mkdtemp(prefix="worker_jail_net_probe_", dir=os.getcwd()))
        fake_home = base / "home"
        fake_home.mkdir()
        workspace = base / "workspace"
        workspace.mkdir()
        monkeypatch.setenv("HOME", str(fake_home))
        monkeypatch.setenv("HERMES_KANBAN_TASK", "t_probe")
        monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspace))
        monkeypatch.delenv("HERMES_KANBAN_NO_SANDBOX", raising=False)
        monkeypatch.delenv("HERMES_KANBAN_SANDBOX_RW", raising=False)
        monkeypatch.setattr(wj, "_sandbox_switch_enabled", lambda: True)
        wj.reset_probe_cache()
        yield {"workspace": workspace}
        wj.reset_probe_cache()
        shutil.rmtree(base, ignore_errors=True)

    def _run(self, shell_cmd: str, timeout: int = 30) -> subprocess.CompletedProcess:
        argv = wj.wrap_worker_subprocess_argv(["bash", "-c", shell_cmd])
        # See TestLiveJailProbe._run's identical comment: pair the wrapped argv with
        # the real bus-pair env every production spawn site applies alongside it, or
        # systemd-run fails outright under scripts/run_tests.sh's scrubbed `env -i`.
        run_env = wj.worker_subprocess_scope_env(dict(os.environ))
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=run_env, check=False)

    def test_loopback_listener_is_reachable_from_inside_the_jail(self, rig):
        """The module docstring and the dispatch-site comment both say this jail
        never unshares the network (card work needs it). Proves that
        behaviourally rather than just asserting the docstring's claim: a TCP
        listener this test opens on 127.0.0.1, from OUTSIDE the jail, actually
        receives a connection initiated by a jailed command -- today's shared
        network namespace, not an assumption about bwrap's defaults or about
        what --unshare-net would do. See the companion mutation test below for
        proof this check can fail."""
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(5)
        port = srv.getsockname()[1]
        received = []
        stop = threading.Event()

        def _serve():
            srv.settimeout(0.2)
            while not stop.is_set():
                try:
                    conn, _ = srv.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                try:
                    received.append(conn.recv(64))
                finally:
                    conn.close()

        t = threading.Thread(target=_serve, daemon=True)
        t.start()
        try:
            result = self._run(f"echo -n PROBE > /dev/tcp/127.0.0.1/{port}")
            assert result.returncode == 0, result.stdout + result.stderr
            for _ in range(30):
                if received:
                    break
                time.sleep(0.1)
            assert received and received[0] == b"PROBE", (
                f"jailed command's loopback connect never reached the listener: {received!r}"
            )
        finally:
            stop.set()
            t.join(timeout=2)
            srv.close()

    def test_goes_red_with_unshare_net_added(self, rig):
        """Mutation proof for the test above: with --unshare-net inserted into
        the real jail argv (the guard the paragraph says is absent), the same
        connect to the host's own loopback listener must fail -- not because
        the unshared namespace's lo is down (it is up: bwrap still brings its
        own fresh loopback up inside --unshare-net), but because that fresh
        loopback is a different interface than the host's; the listener in
        this test sits on the HOST's 127.0.0.1, which the jail's own network
        namespace has no route to.  So the previous test's "reachable"
        assertion is not a test that passes regardless of whether the jail
        actually shares the network."""
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(5)
        port = srv.getsockname()[1]
        stop = threading.Event()

        def _serve():
            srv.settimeout(0.2)
            while not stop.is_set():
                try:
                    conn, _ = srv.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                conn.close()

        t = threading.Thread(target=_serve, daemon=True)
        t.start()
        try:
            argv = wj.wrap_worker_subprocess_argv(
                ["bash", "-c", f"echo -n PROBE > /dev/tcp/127.0.0.1/{port}"])
            mutated = list(argv)
            sep = mutated.index("--")
            mutated.insert(sep, "--unshare-net")
            run_env = wj.worker_subprocess_scope_env(dict(os.environ))
            result = subprocess.run(mutated, capture_output=True, text=True, timeout=30, env=run_env, check=False)
            assert result.returncode != 0, result.stdout + result.stderr
        finally:
            stop.set()
            t.join(timeout=2)
            srv.close()
