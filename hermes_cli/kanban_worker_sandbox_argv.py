"""Bubblewrap jail wrapping for a dispatched kanban worker's own process spawn.

Split out of ``hermes_cli.kanban_db_dispatch`` (LOCAL COMMIT, desktop
2026-09-23). Re-apply after ``hermes update``; see the hermes-instance-admin
skill's local-commit register. See also ``tools/worker_jail.py``, which wraps
the COMMANDS a running worker's terminal/execute_code/browser_exec subprocess
spawns start, through the same ``kanban.sandbox_workers`` /
``HERMES_KANBAN_NO_SANDBOX=1`` gate — this module instead wraps the worker
PROCESS ITSELF, once, at dispatch time.
"""
from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

_log = logging.getLogger(__name__)


class KanbanSandboxUnavailable(RuntimeError):
    """``kanban.sandbox_workers`` is on but the bubblewrap jail cannot be built.

    A missing/non-executable wrapper or no ``bwrap`` on PATH used to fall back
    to the bare, unjailed command with nothing logged and nothing on the card
    (found 2026-12-11: the wrapper is re-applied by hand after an update, so
    this was the normal post-update state). The jail must be built or the
    spawn must fail — never a silent unconfined run — so callers let this
    propagate into the spawn-failure path instead of swallowing it.
    """


def _sandbox_worker_argv(command: list[str]) -> list[str]:
    """Wrap a worker in the bubblewrap jail.

    The two deliberate skips (``kanban.sandbox_workers`` false, or the
    ``HERMES_KANBAN_NO_SANDBOX=1`` escape hatch) log at info and return the
    command unwrapped, as before. When sandboxing is wanted but the jail
    cannot be built (wrapper missing/not executable, or no ``bwrap`` on PATH)
    this logs at warning and raises ``KanbanSandboxUnavailable`` instead of
    returning the bare command, so the spawn fails and the card records it.
    """
    if os.environ.get("HERMES_KANBAN_NO_SANDBOX") == "1":
        _log.info("kanban: sandbox jail skipped, HERMES_KANBAN_NO_SANDBOX=1 escape hatch is set")
        return command
    try:
        from hermes_cli.config_effective import load_user_config_effective

        cfg = load_user_config_effective() or {}
        if not (cfg.get("kanban") or {}).get("sandbox_workers", True):
            _log.info("kanban: sandbox jail skipped, kanban.sandbox_workers is false")
            return command
    except Exception:  # health: allow BLE001 -- config read can fail many ways (YAML parse, disk I/O, a managed-overlay error); any of them means defaulting safely to sandboxed-on, never crashing the dispatcher
        # Config unreadable: fail toward the secure default (sandbox_workers
        # defaults to True), so fall through to the wrapper/bwrap checks below
        # rather than silently skipping the jail.
        _log.warning("kanban: could not read kanban.sandbox_workers; defaulting to on", exc_info=True)
    from hermes_constants import get_hermes_home

    wrapper = Path(get_hermes_home()) / "scripts" / "kanban-worker-sandbox"
    if not wrapper.is_file() or not os.access(wrapper, os.X_OK):
        _log.warning(
            "kanban: sandbox jail wrapper missing or not executable at %s; "
            "refusing to spawn a worker unconfined", wrapper,
        )
        raise KanbanSandboxUnavailable(f"kanban sandbox wrapper missing or not executable: {wrapper}")
    if not shutil.which("bwrap"):
        _log.warning("kanban: bwrap not found on PATH; refusing to spawn a worker unconfined")
        raise KanbanSandboxUnavailable("bwrap not found on PATH")
    return [str(wrapper), *command]
