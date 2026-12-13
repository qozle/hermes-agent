"""``_sandbox_worker_argv`` must fail the spawn when the jail cannot be built.

Regression for finding 6 of the 2026-12-11 security scan: with the bubblewrap
wrapper absent or ``bwrap`` missing from PATH, the function used to return the
bare, unjailed command with nothing logged and nothing recorded anywhere. The
two deliberate skips (config switched off, the ``HERMES_KANBAN_NO_SANDBOX=1``
escape hatch) must keep returning the command unchanged.
"""
from __future__ import annotations

import logging
import os
import stat
import sys

import pytest


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_KANBAN_NO_SANDBOX", raising=False)
    for mod in list(sys.modules.keys()):
        if mod.startswith("hermes_cli") or mod == "hermes_constants":
            del sys.modules[mod]
    from hermes_cli import kanban_worker_sandbox_argv as kwsa
    return kwsa


def _set_config(monkeypatch, *, sandbox_workers):
    """Patch the config read at its source (the module late-imports it)."""
    from hermes_cli import config_effective
    monkeypatch.setattr(
        config_effective,
        "load_user_config_effective",
        lambda *a, **k: {"kanban": {"sandbox_workers": sandbox_workers}},
    )


def _wrapper_path(tmp_path):
    return tmp_path / "scripts" / "kanban-worker-sandbox"


def _make_executable_wrapper(tmp_path):
    wrapper = _wrapper_path(tmp_path)
    wrapper.parent.mkdir(parents=True, exist_ok=True)
    wrapper.write_text("#!/bin/sh\nexec \"$@\"\n")
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return wrapper


# ---------------------------------------------------------------------------
# Config on, wrapper missing -> raise (the primary regression)
# ---------------------------------------------------------------------------

def test_config_on_no_wrapper_raises_naming_the_wrapper(home, tmp_path, monkeypatch, caplog):
    _set_config(monkeypatch, sandbox_workers=True)
    # No scripts/kanban-worker-sandbox under tmp_path at all.
    with caplog.at_level(logging.WARNING):
        with pytest.raises(home.KanbanSandboxUnavailable) as excinfo:
            home._sandbox_worker_argv(["hermes", "kanban-worker"])
    assert "kanban-worker-sandbox" in str(excinfo.value)
    assert any(
        rec.levelno == logging.WARNING and "wrapper" in rec.getMessage()
        for rec in caplog.records
    ), [rec.getMessage() for rec in caplog.records]


def test_config_on_wrapper_not_executable_raises(home, tmp_path, monkeypatch):
    _set_config(monkeypatch, sandbox_workers=True)
    wrapper = _wrapper_path(tmp_path)
    wrapper.parent.mkdir(parents=True, exist_ok=True)
    wrapper.write_text("#!/bin/sh\nexec \"$@\"\n")
    # Deliberately not chmod +x.
    os.chmod(wrapper, 0o644)
    with pytest.raises(home.KanbanSandboxUnavailable):
        home._sandbox_worker_argv(["hermes", "kanban-worker"])


# ---------------------------------------------------------------------------
# Config on, wrapper present, bwrap missing -> raise
# ---------------------------------------------------------------------------

def test_config_on_no_bwrap_raises(home, tmp_path, monkeypatch, caplog):
    _set_config(monkeypatch, sandbox_workers=True)
    _make_executable_wrapper(tmp_path)
    monkeypatch.setattr("shutil.which", lambda name: None)
    with caplog.at_level(logging.WARNING):
        with pytest.raises(home.KanbanSandboxUnavailable) as excinfo:
            home._sandbox_worker_argv(["hermes", "kanban-worker"])
    assert "bwrap" in str(excinfo.value)
    assert any(
        rec.levelno == logging.WARNING and "bwrap" in rec.getMessage()
        for rec in caplog.records
    )


# ---------------------------------------------------------------------------
# Escape hatch: unchanged command, no raise, logged at info
# ---------------------------------------------------------------------------

def test_escape_hatch_returns_command_unchanged_even_with_no_wrapper(home, tmp_path, monkeypatch, caplog):
    _set_config(monkeypatch, sandbox_workers=True)
    monkeypatch.setenv("HERMES_KANBAN_NO_SANDBOX", "1")
    # No wrapper present and no bwrap -- would raise if the escape hatch were
    # not checked first.
    monkeypatch.setattr("shutil.which", lambda name: None)
    with caplog.at_level(logging.INFO):
        result = home._sandbox_worker_argv(["hermes", "kanban-worker"])
    assert result == ["hermes", "kanban-worker"]
    assert any(
        rec.levelno == logging.INFO and "escape hatch" in rec.getMessage()
        for rec in caplog.records
    )


# ---------------------------------------------------------------------------
# Config off: unchanged command, no raise, logged at info
# ---------------------------------------------------------------------------

def test_config_off_returns_command_unchanged_even_with_no_wrapper(home, tmp_path, monkeypatch, caplog):
    _set_config(monkeypatch, sandbox_workers=False)
    # No wrapper present and no bwrap -- would raise if the config check did
    # not come first.
    monkeypatch.setattr("shutil.which", lambda name: None)
    with caplog.at_level(logging.INFO):
        result = home._sandbox_worker_argv(["hermes", "kanban-worker"])
    assert result == ["hermes", "kanban-worker"]
    assert any(
        rec.levelno == logging.INFO and "sandbox_workers is false" in rec.getMessage()
        for rec in caplog.records
    )


# ---------------------------------------------------------------------------
# Config on, wrapper + bwrap both present: still wraps the command
# ---------------------------------------------------------------------------

def test_config_on_wrapper_and_bwrap_present_wraps_command(home, tmp_path, monkeypatch):
    _set_config(monkeypatch, sandbox_workers=True)
    wrapper = _make_executable_wrapper(tmp_path)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/bwrap" if name == "bwrap" else None)
    result = home._sandbox_worker_argv(["hermes", "kanban-worker"])
    assert result == [str(wrapper), "hermes", "kanban-worker"]
