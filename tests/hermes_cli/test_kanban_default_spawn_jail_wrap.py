"""F1413: ``_default_spawn`` must actually apply the bubblewrap jail to the argv
it launches, not merely call a builder that CAN produce a wrapped command.

``tests/hermes_cli/test_kanban_worker_sandbox_argv.py`` already proves
``_sandbox_worker_argv`` (the builder) wraps correctly in isolation. But every
existing ``_default_spawn`` test (``test_kanban_worker_spawn_toolsets.py``,
``test_kanban_worker_terminal_scope.py``, ``test_kanban_core_functionality.py``,
...) patches ``_sandbox_worker_argv`` to an identity passthrough
(``lambda c: c``) so it can ignore the jail while asserting on env/toolsets —
which means NONE of them would notice if ``_default_spawn`` stopped calling the
builder at all. Measured: deleting the ``cmd = _sandbox_worker_argv(cmd)`` line
in ``_default_spawn`` leaves the whole 14-file, 248-test slice green.

These tests wire in the REAL ``_sandbox_worker_argv`` (only its own two
dependencies — the config read and ``shutil.which`` — are patched, at the exact
seams ``test_kanban_worker_sandbox_argv.py`` uses: "patch where production
reads", since both are late imports inside the builder function, not
module-level names on ``kanban_db_dispatch``), so the only way the final argv
handed to ``subprocess.Popen`` can come out wrapped is if ``_default_spawn``
genuinely calls it and uses its result.
"""
from __future__ import annotations

import stat
import subprocess
import sys

import pytest


def _make_task(kb, *, assignee="elias"):
    return kb.Task(
        id="t_jailwrap",
        title="jail wrap probe",
        body=None,
        assignee=assignee,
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


def _wrapper_path(root):
    return root / "scripts" / "kanban-worker-sandbox"


def _make_executable_wrapper(root):
    wrapper = _wrapper_path(root)
    wrapper.parent.mkdir(parents=True, exist_ok=True)
    wrapper.write_text("#!/bin/sh\nexec \"$@\"\n")
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return wrapper


def _set_sandbox_config(monkeypatch, *, sandbox_workers):
    """``_sandbox_worker_argv`` late-imports this inside the function body, so the
    seam is the defining module's own attribute — identical to how
    ``test_kanban_worker_sandbox_argv.py`` patches it."""
    from hermes_cli import config_effective
    monkeypatch.setattr(
        config_effective, "load_user_config_effective",
        lambda *a, **k: {"kanban": {"sandbox_workers": sandbox_workers}})


def _rig(monkeypatch, tmp_path, *, assignee="elias"):
    root = tmp_path / ".hermes"
    profile = root / "profiles" / assignee
    profile.mkdir(parents=True)
    profile.joinpath("config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))

    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_dispatch as kbd

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return kb, kbd, root, workspace


def _spawn_capturing_popen(monkeypatch):
    captured: dict = {}

    class FakeProc:
        pid = 9999

    def fake_popen(cmd, *args, **kwargs):
        captured["cmd"] = list(cmd)
        return FakeProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    return captured


def test_default_spawn_wraps_the_launched_argv_in_the_real_jail(monkeypatch, tmp_path):
    """Red if ``cmd = _sandbox_worker_argv(cmd)`` is ever removed from
    ``_default_spawn``: with the real builder wired in (config on, a real
    executable wrapper file, ``bwrap`` 'on PATH'), the argv that reaches
    ``subprocess.Popen`` must be the wrapper followed by the untouched inner
    command — not the inner command alone."""
    kb, kbd, root, workspace = _rig(monkeypatch, tmp_path)
    _set_sandbox_config(monkeypatch, sandbox_workers=True)
    wrapper = _make_executable_wrapper(root)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/bwrap" if name == "bwrap" else None)
    monkeypatch.delenv("HERMES_KANBAN_NO_SANDBOX", raising=False)

    captured = _spawn_capturing_popen(monkeypatch)
    pid = kbd._default_spawn(_make_task(kb), str(workspace))

    assert pid == 9999
    assert captured["cmd"][0] == str(wrapper), f"worker launched unjailed: {captured['cmd']}"
    assert captured["cmd"][1:] == [sys.executable, "-m", "hermes_cli.kanban_worker_client"], (
        "the jail wrap must leave the inner command intact")


def test_default_spawn_skips_the_jail_only_through_the_documented_escape_hatch(monkeypatch, tmp_path):
    """The one sanctioned bare-launch path: ``HERMES_KANBAN_NO_SANDBOX=1``. Even
    with no wrapper file and no ``bwrap`` on PATH (either of which would
    otherwise raise ``KanbanSandboxUnavailable`` — see the next test), the
    escape hatch must still let the worker launch unwrapped. This proves the
    previous test is pinned on the real gate, not a stub that always wraps."""
    kb, kbd, _root, workspace = _rig(monkeypatch, tmp_path)
    _set_sandbox_config(monkeypatch, sandbox_workers=True)
    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.setenv("HERMES_KANBAN_NO_SANDBOX", "1")

    captured = _spawn_capturing_popen(monkeypatch)
    pid = kbd._default_spawn(_make_task(kb), str(workspace))

    assert pid == 9999
    assert captured["cmd"] == [sys.executable, "-m", "hermes_cli.kanban_worker_client"]


def test_default_spawn_raises_instead_of_launching_unconfined_when_jail_unbuildable(monkeypatch, tmp_path):
    """Sandboxing wanted (config on, no escape hatch) but the jail cannot be
    built (no wrapper file at all): ``_default_spawn`` must propagate
    ``KanbanSandboxUnavailable`` and never reach ``subprocess.Popen`` — the
    dispatcher's 'fail the spawn, never fall back to bare' policy, exercised at
    the real call site rather than on the builder alone."""
    kb, kbd, _root, workspace = _rig(monkeypatch, tmp_path)
    _set_sandbox_config(monkeypatch, sandbox_workers=True)
    monkeypatch.delenv("HERMES_KANBAN_NO_SANDBOX", raising=False)
    # No scripts/kanban-worker-sandbox under root at all.

    captured = _spawn_capturing_popen(monkeypatch)
    from hermes_cli.kanban_worker_sandbox_argv import KanbanSandboxUnavailable
    with pytest.raises(KanbanSandboxUnavailable):
        kbd._default_spawn(_make_task(kb), str(workspace))
    assert "cmd" not in captured, "worker must never spawn when the jail cannot be built"


def test_default_spawn_with_sandbox_workers_false_launches_bare(monkeypatch, tmp_path):
    """The gate's OFF branch, exercised with working infra (not the escape hatch, and not a
    missing wrapper/bwrap): ``kanban.sandbox_workers: false``, a real executable wrapper file,
    and ``bwrap`` genuinely on PATH. ``_default_spawn`` must still launch the bare command,
    because the config explicitly turned sandboxing off -- the ``true`` branch of this same
    gate already has ``test_default_spawn_wraps_the_launched_argv_in_the_real_jail`` above;
    this is its missing ``false`` sibling.

    Red if the gate's ``if not (...).get("sandbox_workers", True):`` is ever inverted to
    ``if (...).get("sandbox_workers", True):`` -- with the config explicitly False that flips
    to ``if False:``, falling through to the wrapper/bwrap checks and wrapping the command
    anyway: proven by a mutation run that inverts this gate's condition (the ``sandbox_gate``
    mutant) -- this test fails red there and passes here."""
    kb, kbd, root, workspace = _rig(monkeypatch, tmp_path)
    _set_sandbox_config(monkeypatch, sandbox_workers=False)
    _make_executable_wrapper(root)  # present and executable: the only reason to skip is the config gate
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/bwrap" if name == "bwrap" else None)
    monkeypatch.delenv("HERMES_KANBAN_NO_SANDBOX", raising=False)

    captured = _spawn_capturing_popen(monkeypatch)
    pid = kbd._default_spawn(_make_task(kb), str(workspace))

    assert pid == 9999
    assert captured["cmd"] == [sys.executable, "-m", "hermes_cli.kanban_worker_client"], (
        f"worker launched jailed even though kanban.sandbox_workers is false: {captured['cmd']}")
