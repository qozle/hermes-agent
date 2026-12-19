"""Security (F1958/F1959 round 2): the merge-key bound alone left plain alias expansion
unbounded. A config.yaml built only from ``*anchor`` references (no ``<<`` anywhere) parses
through ``hermes_yaml.safe_load`` in under a millisecond because ruamel shares one Node object
per anchor, but ``load_config()``'s ``_expand_env_vars`` walks every reference and rebuilds each
list it visits, so it does not share that identity and re-expands a shared alias at every
reference — measured through the real ``load_config()`` at the pre-fix head: 374 bytes took
11.2s, 426 bytes was killed at a 6 GB memory cap. The bound now lives in ``hermes_yaml`` itself
(the composed node graph, before any construction), so every caller — this one included — is
protected with no change in ``hermes_cli.config``.
"""

import os
import threading
from unittest.mock import patch

import pytest

from hermes_cli.config import load_config


def _alias_only_bomb(levels: int, width: int = 10) -> str:
    """A document of plain aliases that doubles (times *width*) in naive expanded size every
    level, with no merge key (``<<``) anywhere — built in the test, not a fixture blob."""
    lines = ["a0: &a0 [" + ",".join(["lol"] * width) + "]"]
    for i in range(1, levels + 1):
        lines.append(f"a{i}: &a{i} [" + ",".join([f"*a{i - 1}"] * width) + "]")
    return "\n".join(lines) + "\n"


def _call_with_hard_timeout(fn, timeout: float):
    """Run *fn* in a thread and fail the test at *timeout* instead of hanging the whole suite if
    the alias bound regresses (it would otherwise block for as long as the document's exponential
    expansion takes to finish)."""
    outcome: dict = {}

    def target():
        try:
            outcome["value"] = fn()
        except BaseException as exc:  # re-raised on the calling thread below
            outcome["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        pytest.fail(
            f"load_config() did not return within {timeout}s — the alias expansion bound "
            "appears to be missing (mutant-red: it must fail fast, not hang)"
        )
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def test_alias_only_bomb_through_load_config_is_refused_quickly(tmp_path):
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
        (tmp_path / "config.yaml").write_text(_alias_only_bomb(levels=6), encoding="utf-8")
        # Refused (degrades to defaults, like any other malformed config.yaml) well under the
        # 11.2s this exact shape took at the pre-fix head — the point is speed, not a particular
        # return shape, since load_config() never raises for a bad user file.
        config = _call_with_hard_timeout(load_config, timeout=5.0)
        # Pin the refusal itself, not just the wall clock: a cap that silently stopped refusing
        # (e.g. raised so high it never trips) would still pass the timeout check above by
        # returning fast with the bomb's own keys loaded — assert the bad file's keys never
        # reached the live config, same as any other malformed config.yaml.
        assert "a6" not in config
        assert "a0" not in config


def test_alias_reuse_of_realistic_size_still_loads_unchanged(tmp_path):
    """The bound must not refuse ordinary anchor reuse: a handful of shared lists (3 levels,
    width 10 — far below the cap) still loads and keeps its real values."""
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
        (tmp_path / "config.yaml").write_text(_alias_only_bomb(levels=3), encoding="utf-8")
        config = _call_with_hard_timeout(load_config, timeout=5.0)
        assert config["a0"] == ["lol"] * 10
        assert config["a3"] == [[[["lol"] * 10] * 10] * 10] * 10
