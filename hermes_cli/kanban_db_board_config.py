"""``board_kanban_config()`` — the kanban: section of the board owner's config.yaml.

Split out of ``hermes_cli/kanban_db.py`` (facade + siblings layout, see that module's own
docstring and the root ``AGENTS.md``) to keep the facade under its line-count ratchet; this is
the only place that reads ``kanban_home()/config.yaml`` outside the active config path.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Hard ceiling on bytes read from the board's config.yaml in board_kanban_config(). The path
# is writable by any local process of the same user (same class of risk as the WORKER_PAUSE
# and ESTOP sentinels in agent/worker_pause.py / agent/estop.py), but it is also a legitimate,
# admin-owned config file that can carry every top-level config.yaml section, not just a short
# JSON sentinel — 1 MiB is generous for that (observed installs run a few KB) while still
# bounding a read that would otherwise have no cap at all.
MAX_BOARD_CONFIG_BYTES = 1_048_576


class _BoardConfigAliasRefused(Exception):
    """Raised by ``_board_config_safe_load`` when the document uses a YAML alias (``*name``)
    anywhere — defined or dangling. Caught locally in ``board_kanban_config`` and treated
    exactly like an unreadable file; never escapes this module."""


def _board_config_safe_load(text: str) -> Any:
    """Parse *text* as YAML with alias (``*name``) resolution refused outright.

    A YAML merge key (``<<: *anchor``) re-flattens its referenced mapping at every place it is
    referenced, and PyYAML/ruamel both cache the *parsed node*, not the *merged result* — so N
    nested levels of ``<<: [*prev, *prev]`` cost roughly O(2**N) construction time and memory.
    Measured on this parser: 23 levels, a 631-byte document, several seconds and climbing
    exponentially with each added level — comfortably inside ``MAX_BOARD_CONFIG_BYTES`` (1 MiB),
    so the byte cap alone does not bound it: it bounds what is read, not what parsing turns it
    into. Refusing any alias NODE at composition time — before any value is ever expanded or
    merged — keeps board config parsing O(document size) regardless of what anchors it defines;
    an anchor with no alias referencing it is untouched, only the ``*name`` use site is refused.

    Composition (not construction) is where PyYAML/ruamel decide whether to honour an alias, so
    the refusal is wired into a ``ruamel.yaml.composer.Composer`` subclass, matching the usual
    "SafeLoader that forbids aliases" shape. This always runs with ``pure=True``: ruamel's
    optional C-accelerated parser (``ruamel.yaml.clib``, installed on most platforms — see
    ``pyproject.toml``) composes mapping/sequence nodes itself in C and never calls back into a
    Python ``Composer`` subclass at all, so ``pure=False`` here would silently skip this check
    on exactly the hosts most likely to have the accelerator installed. Verified by hand: the
    same nested-alias document that raises ``_BoardConfigAliasRefused`` under ``pure=True``
    parses straight through, uninspected, under ``pure=False``.

    Any other malformed board config.yaml (bad syntax, an unresolvable tag, an impossible
    date/time such as ``2024-02-30``, deeply nested flow collections, ...) can still raise a
    plain ``ruamel.yaml.YAMLError``, or a builtin exception the safe constructor itself raises
    — ``ValueError`` for an impossible date/time, ``RecursionError`` for deep nesting — unchanged
    from before this function existed; only an alias reference raises ``_BoardConfigAliasRefused``.
    """
    from ruamel.yaml import YAML
    from ruamel.yaml.composer import Composer
    from ruamel.yaml.events import AliasEvent

    class _NoAliasComposer(Composer):
        def compose_node(self, parent: Any, index: Any) -> Any:
            if self.parser.check_event(AliasEvent):
                event = self.parser.get_event()
                raise _BoardConfigAliasRefused(
                    f"alias {event.anchor!r} at line {event.start_mark.line + 1}",
                )
            return super().compose_node(parent, index)

    yaml_ = YAML(typ="safe", pure=True)  # pure=True is load-bearing — see the docstring above
    yaml_.version = (1, 1)
    yaml_.Composer = _NoAliasComposer
    return yaml_.load(text)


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

    The board config is also parsed WITHOUT YAML alias expansion
    (``_board_config_safe_load``): an alias (``*name``) is refused outright rather than
    resolved, so a file well inside the byte cap can never make the parser do unbounded work.
    Any parse failure — a refused alias, plain malformed YAML (bad syntax, an unresolvable
    tag), or anything else ``_board_config_safe_load`` raises — is treated exactly like an
    unreadable file: fall through to the active config, with one debug line naming the file
    and the reason, rather than raising or discarding every kanban policy key. A future change
    to this function must keep parsing the board config through ``_board_config_safe_load``,
    never ``fast_safe_load``/``yaml.safe_load`` directly, or it reintroduces the alias-expansion
    gap this guards against.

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
                    data = _board_config_safe_load(text)
                # health: allow BLE001 -- deliberate catch-all parser boundary: every exception _board_config_safe_load can raise (YAMLError, _BoardConfigAliasRefused, or a builtin ValueError/RecursionError from ruamel's safe constructor) must fall through to the active config below, never discard all kanban policy; logged at debug, not exception, since a malformed board config.yaml is routine, not a bug to alert on.
                except Exception as exc:
                    # Malformed YAML (bad syntax, an unresolvable tag, a refused alias) raises
                    # ruamel.yaml.YAMLError / _BoardConfigAliasRefused; ruamel's safe constructor
                    # itself also raises plain builtin exceptions for some documents — ValueError
                    # for an impossible date/time (e.g. 2024-02-30), RecursionError for deeply
                    # nested flow collections — that are neither of those. Any of it is the same
                    # case as an unreadable file: fall through to the active config below rather
                    # than losing every kanban policy key to a bad board config. Catching
                    # Exception here (not a narrower tuple) is deliberate: this is the one call
                    # that must never let a parser implementation detail escape.
                    logger.debug("board config.yaml %s unparseable: %s", board_cfg, exc)
                    data = None
                else:
                    data = data or {}
                if data is not None:
                    kan = data.get("kanban") if isinstance(data, dict) else None
                    if isinstance(kan, dict):
                        return kan
        kan = (load_config_readonly() or {}).get("kanban", {})
        return kan if isinstance(kan, dict) else {}
    except Exception:
        return {}
