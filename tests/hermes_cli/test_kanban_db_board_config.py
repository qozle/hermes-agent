"""Tests for ``board_kanban_config()`` (hermes_cli.kanban_db_board_config).

Split into its own file (rather than tests/hermes_cli/test_kanban_db.py, which is already over
the file-size target) per the "put new tests in a new test_<stem>_<topic>.py" rule in the root
AGENTS.md.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_board_config import MAX_BOARD_CONFIG_BYTES


@pytest.mark.platforms("posix")
def test_board_config_toctou_fifo_does_not_block(tmp_path, monkeypatch):
    """F1443-class TOCTOU: the pre-fix ``board_kanban_config()`` checked ``board_cfg.is_file()``
    and then did a plain blocking ``open()`` — a gap where the path can be swapped for a FIFO
    between the two. Simulate that race by making ``is_file()`` answer "regular file" (as it
    would read a moment before an attacker's swap) while the path is actually a FIFO, and prove
    the call still returns within a deadline instead of trusting the stale check. Run on a
    background thread with a hard join deadline so a regression fails fast instead of hanging
    the whole test process."""
    board_root = tmp_path / "board_fifo"
    board_root.mkdir()
    cfg_path = board_root / "config.yaml"
    os.mkfifo(cfg_path)
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(board_root))

    real_is_file = Path.is_file

    def _lying_is_file(self):
        if self == cfg_path:
            return True
        return real_is_file(self)

    monkeypatch.setattr(Path, "is_file", _lying_is_file)

    result: dict = {}

    def _call():
        result["kan"] = kb.board_kanban_config()

    thread = threading.Thread(target=_call, daemon=True)
    thread.start()
    thread.join(timeout=5.0)
    assert not thread.is_alive(), "board_kanban_config blocked on a FIFO board config instead of returning"
    assert isinstance(result.get("kan"), dict)


def test_board_config_invalid_utf8_byte_falls_back_to_active_config(tmp_path, monkeypatch):
    """Round-2 regression (F1443/F1442): a decode failure (``UnicodeDecodeError``, itself a
    ``ValueError``) is not an ``OSError``, so the pre-fix ``except OSError: text = None``
    let it escape to the outer ``except Exception: return {}`` — losing every kanban policy
    key instead of the documented fall-through to the active config. Write a one-invalid-byte
    board config at a path distinct from the active config (which carries its own ``kanban:``
    section) and prove the active section comes back rather than ``{}``."""
    from hermes_cli.config import get_config_path

    get_config_path().parent.mkdir(parents=True, exist_ok=True)
    get_config_path().write_text(
        "kanban:\n  review_max_rounds: 7\n", encoding="utf-8",
    )

    board_root = tmp_path / "board_badbyte"
    board_root.mkdir()
    (board_root / "config.yaml").write_bytes(
        b"kanban:\n  default_assignee: should-never-be-read\n  reason: \"\xff bad byte\"\n"
    )
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(board_root))

    kan = kb.board_kanban_config()
    assert kan.get("review_max_rounds") == 7
    assert kan.get("default_assignee") != "should-never-be-read"


def test_board_config_oversized_falls_back_to_active_config(tmp_path, monkeypatch):
    """F1443 (the size half): a board config.yaml over MAX_BOARD_CONFIG_BYTES is dropped as
    unreadable — never loaded into memory whole — and the function falls back to the active
    config rather than silently discarding all kanban policy."""
    board_root = tmp_path / "board_big"
    board_root.mkdir()
    (board_root / "config.yaml").write_text(
        "kanban:\n  default_assignee: should-never-be-read\n"
        + ("# padding\n" * (MAX_BOARD_CONFIG_BYTES // 9 + 2)),
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(board_root))
    kan = kb.board_kanban_config()
    assert isinstance(kan, dict)
    assert kan.get("default_assignee") != "should-never-be-read"


def test_board_config_malformed_yaml_falls_back_to_active_config(tmp_path, monkeypatch):
    """Regression: a board config.yaml that reads cleanly (valid UTF-8, well under the byte
    cap) but is not valid YAML raised a plain ``ruamel.yaml.YAMLError`` out of the parse step;
    the pre-fix except clause around that parse caught only ``_BoardConfigAliasRefused``, so the
    YAMLError escaped to the outer ``except Exception: return {}`` — losing every kanban policy
    key instead of the documented fall-through to the active config. A tab character starting a
    block-mapping value is invalid YAML indentation (ruamel's safe loader raises a
    ``ScannerError``, a ``YAMLError`` subclass, on it) while the bytes themselves decode and fit
    the cap fine. Prove the active config's section comes back rather than ``{}``."""
    from hermes_cli.config import get_config_path

    get_config_path().parent.mkdir(parents=True, exist_ok=True)
    get_config_path().write_text(
        "kanban:\n  review_max_rounds: 7\n", encoding="utf-8",
    )

    board_root = tmp_path / "board_badyaml"
    board_root.mkdir()
    (board_root / "config.yaml").write_text(
        "kanban:\n\tdefault_assignee: should-never-be-read\n", encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(board_root))

    kan = kb.board_kanban_config()
    assert kan.get("review_max_rounds") == 7
    assert kan.get("default_assignee") != "should-never-be-read"


def test_board_config_well_formed_wins_over_active_config(tmp_path, monkeypatch):
    """Control for the regression above: a syntactically valid board config.yaml with its own
    ``kanban:`` section is read as-is, never falling back to the active config even though the
    active config also carries a (different) policy value."""
    from hermes_cli.config import get_config_path

    get_config_path().parent.mkdir(parents=True, exist_ok=True)
    get_config_path().write_text(
        "kanban:\n  review_max_rounds: 7\n", encoding="utf-8",
    )

    board_root = tmp_path / "board_good"
    board_root.mkdir()
    (board_root / "config.yaml").write_text(
        "kanban:\n  review_max_rounds: 3\n  default_assignee: sonnet-x\n", encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(board_root))

    kan = kb.board_kanban_config()
    assert kan.get("review_max_rounds") == 3
    assert kan.get("default_assignee") == "sonnet-x"


def test_board_config_impossible_date_falls_back_to_active_config(tmp_path, monkeypatch):
    """Round-1 fixes regression: ruamel's safe constructor raises a plain builtin
    ``ValueError`` (not ``ruamel.yaml.YAMLError``) for an impossible calendar date like
    ``2024-02-30`` anywhere in the document — even outside the ``kanban:`` section. The
    pre-fix except clause around the parse step caught only ``(YAMLError,
    _BoardConfigAliasRefused)``, so this ``ValueError`` escaped to the outer ``except
    Exception: return {}`` — losing every kanban policy key instead of the documented
    fall-through to the active config. Bytes decode fine and are well under the byte cap;
    only construction of the date scalar fails. Prove the active config's section comes
    back rather than ``{}``."""
    from hermes_cli.config import get_config_path

    get_config_path().parent.mkdir(parents=True, exist_ok=True)
    get_config_path().write_text(
        "kanban:\n  review_max_rounds: 7\n", encoding="utf-8",
    )

    board_root = tmp_path / "board_baddate"
    board_root.mkdir()
    (board_root / "config.yaml").write_text(
        "kanban:\n  default_assignee: should-never-be-read\nnote_date: 2024-02-30\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(board_root))

    kan = kb.board_kanban_config()
    assert kan.get("review_max_rounds") == 7
    assert kan.get("default_assignee") != "should-never-be-read"


def _nested_alias_bomb_yaml(levels: int) -> str:
    """A YAML document well inside MAX_BOARD_CONFIG_BYTES whose ``kanban:`` section expands
    multiplicatively under plain alias resolution: each level merges two aliases to the
    previous level (``<<: [*prev, *prev]``), so construction cost is O(2**levels) even though
    the document itself is a few hundred bytes. See _board_config_safe_load's docstring."""
    lines = ["a0: &a0", "  k0: \"lol\""]
    for i in range(1, levels):
        lines.append(f"a{i}: &a{i}")
        lines.append(f"  <<: [*a{i - 1}, *a{i - 1}]")
    lines.append(f"kanban:\n  <<: *a{levels - 1}\n  default_assignee: should-never-be-read")
    return "\n".join(lines) + "\n"


def test_board_config_nested_alias_bomb_does_not_expand(tmp_path, monkeypatch):
    """The security fix: a byte cap bounds what is READ, not what ``safe_load`` turns it into.
    A board config.yaml with nested YAML merge-key aliases is a few hundred bytes — comfortably
    inside MAX_BOARD_CONFIG_BYTES — but costs the parser roughly O(2**levels) time/memory to
    construct (measured on this parser's plain safe_load: 23 levels/631 bytes took several
    seconds and climbs exponentially with each added level). Run the call on a background
    thread with a hard deadline, as the FIFO test above does: pre-fix, the call is still inside
    yaml parsing when the deadline passes; post-fix, the alias is refused at composition time
    and the call returns almost immediately with the ACTIVE config's policy, never the board
    config's poisoned value."""
    from hermes_cli.config import get_config_path

    get_config_path().parent.mkdir(parents=True, exist_ok=True)
    get_config_path().write_text(
        "kanban:\n  review_max_rounds: 7\n", encoding="utf-8",
    )

    board_root = tmp_path / "board_bomb"
    board_root.mkdir()
    (board_root / "config.yaml").write_text(_nested_alias_bomb_yaml(24), encoding="utf-8")
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(board_root))

    result: dict = {}

    def _call():
        result["kan"] = kb.board_kanban_config()

    thread = threading.Thread(target=_call, daemon=True)
    thread.start()
    thread.join(timeout=2.0)
    assert not thread.is_alive(), (
        "board_kanban_config() expanded a nested-alias board config.yaml instead of "
        "refusing the alias and returning promptly"
    )
    kan = result.get("kan")
    assert isinstance(kan, dict)
    assert kan.get("review_max_rounds") == 7
    assert kan.get("default_assignee") != "should-never-be-read"
