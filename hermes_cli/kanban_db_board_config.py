"""``board_kanban_config()`` — the kanban: section of the board owner's config.yaml.

Split out of ``hermes_cli/kanban_db.py`` (facade + siblings layout, see that module's own
docstring and the root ``AGENTS.md``) to keep the facade under its line-count ratchet; this is
the only place that reads ``kanban_home()/config.yaml`` outside the active config path.
"""
from __future__ import annotations

from typing import Optional

# Hard ceiling on bytes read from the board's config.yaml in board_kanban_config(). The path
# is writable by any local process of the same user (same class of risk as the WORKER_PAUSE
# and ESTOP sentinels in agent/worker_pause.py / agent/estop.py), but it is also a legitimate,
# admin-owned config file that can carry every top-level config.yaml section, not just a short
# JSON sentinel — 1 MiB is generous for that (observed installs run a few KB) while still
# bounding a read that would otherwise have no cap at all.
MAX_BOARD_CONFIG_BYTES = 1_048_576


def board_kanban_config() -> dict:
    """The ``kanban:`` section of the BOARD OWNER's ``config.yaml``
    (``kanban_home()/config.yaml``), else the active config's.

    LOCAL COMMIT (desktop): a dispatched worker runs with HERMES_HOME
    rewritten to its tier profile, so ``load_config_readonly()`` inside it reads
    ``profiles/<tier>/config.yaml`` — a file that carries no board policy. Board
    policy (the review loop, its round cap, its fix assignee) is set once in the
    config next to ``kanban.db``, so every policy reader that can run inside a
    worker goes through here. Read from the active config only when it IS the
    board config (no profile) or the board config has no ``kanban:`` section.

    The board config path is any local process of the same user's to replace, so it is read
    with the same bounded, non-blocking helper as the WORKER_PAUSE and ESTOP sentinels
    (``agent/sentinel_io.py``) rather than a ``path.is_file()`` check followed by a plain
    ``open()`` — that pair leaves a gap where the path can be swapped for a FIFO between the
    two, and the read would otherwise hang forever. An unreadable board config (permissions,
    I/O, a non-regular file at the path, invalid-UTF-8 content, or one over
    ``MAX_BOARD_CONFIG_BYTES``) is treated the same as a missing one — fall through to the
    active config — rather than discarding all kanban policy over a transient read failure.
    Never raises.
    """
    try:
        from hermes_cli.config import get_config_path, load_config_readonly
        from hermes_cli.kanban_db import kanban_home

        board_cfg = kanban_home() / "config.yaml"
        if board_cfg.resolve() != get_config_path().resolve():
            from agent.sentinel_io import read_bounded_regular_file

            text: Optional[str]
            try:
                text = read_bounded_regular_file(
                    board_cfg, max_bytes=MAX_BOARD_CONFIG_BYTES, encoding="utf-8-sig",
                )
            except (OSError, ValueError):
                # Permissions, I/O, a non-regular file, one over the size cap, or invalid-UTF-8
                # content (UnicodeDecodeError, a ValueError subclass) — same as a missing board
                # config: fall through to the active config below rather than losing every
                # kanban policy key over a transient/malformed read.
                text = None
            if text is not None:
                try:
                    from utils import fast_safe_load as _safe_load
                except ImportError:  # pragma: no cover
                    import yaml
                    _safe_load = yaml.safe_load
                data = _safe_load(text) or {}
                kan = data.get("kanban") if isinstance(data, dict) else None
                if isinstance(kan, dict):
                    return kan
        kan = (load_config_readonly() or {}).get("kanban", {})
        return kan if isinstance(kan, dict) else {}
    except Exception:
        return {}
