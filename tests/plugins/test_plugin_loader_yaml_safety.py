"""Security (F1958/F1959): plugin.yaml manifest reads go through hermes_yaml.safe_load, so a
manifest carrying a merge-key bomb must not hang ``read_plugin_description`` (its documented
contract already degrades to "" on any unreadable/malformed manifest — this just makes that
degrade fast instead of hanging)."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from plugins import plugin_loader


def _nested_merge_bomb(levels: int) -> str:
    lines = ["base: &a0 {x: 1}"]
    for i in range(1, levels + 1):
        lines.append(f"l{i}: &a{i} {{<<: [*a{i - 1}, *a{i - 1}]}}")
    return "\n".join(lines) + "\n"


def _call_with_hard_timeout(fn, timeout: float):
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
        pytest.fail(f"did not return within {timeout}s — the merge-expansion bound appears missing")
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def test_manifest_merge_bomb_degrades_to_empty_description_quickly(tmp_path: Path):
    plugin_dir = tmp_path / "evil-plugin"
    plugin_dir.mkdir()
    (plugin_dir / "plugin.yaml").write_text(_nested_merge_bomb(levels=24), encoding="utf-8")

    description = _call_with_hard_timeout(lambda: plugin_loader.read_plugin_description(plugin_dir), timeout=5.0)
    assert description == ""


def test_manifest_read_of_a_normal_plugin_is_unaffected(tmp_path: Path):
    plugin_dir = tmp_path / "good-plugin"
    plugin_dir.mkdir()
    (plugin_dir / "plugin.yaml").write_text(
        "name: good-plugin\ndescription: A perfectly normal plugin.\nversion: '1.0'\n",
        encoding="utf-8",
    )
    assert plugin_loader.read_plugin_description(plugin_dir) == "A perfectly normal plugin."


def test_sibling_plugins_still_list_when_one_manifest_is_a_bomb(tmp_path: Path):
    """The bomb manifest degrading to '' must not take down the listing of other plugins
    ("leaves previous state untouched") — the per-plugin try/except already guarantees this;
    this proves it stays true (and stays fast) with the bound in place."""
    for name in ("good-one", "good-two"):
        d = tmp_path / name
        d.mkdir()
        (d / "__init__.py").write_text("", encoding="utf-8")
        (d / "plugin.yaml").write_text(f"name: {name}\ndescription: fine\n", encoding="utf-8")
    evil = tmp_path / "evil"
    evil.mkdir()
    (evil / "__init__.py").write_text("", encoding="utf-8")
    (evil / "plugin.yaml").write_text(_nested_merge_bomb(levels=24), encoding="utf-8")

    dirs = plugin_loader.iter_plugin_dirs(tmp_path)
    assert {d.name for d in dirs} == {"good-one", "good-two", "evil"}
    descriptions = _call_with_hard_timeout(
        lambda: {d.name: plugin_loader.read_plugin_description(d) for d in dirs}, timeout=10.0,
    )
    assert descriptions["good-one"] == "fine"
    assert descriptions["good-two"] == "fine"
    assert descriptions["evil"] == ""
