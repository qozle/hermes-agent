"""Security (F1958/F1959 — the higher-value, remote-attacker half): a downloaded plugin update
feed carrying a merge-key bomb must not hang the update check. Through the real caller
(``check_provenanced``, with ``fetch`` stubbed — never fetches the network), not the
``parse_feed_yml``/``hermes_yaml.safe_load`` helpers directly."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from hermes_cli.plugins_provenance import Provenance, ProvenanceClass
from hermes_cli.plugins_updates import check_provenanced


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


def _git_provenance(tmp_path: Path, *, update_url: str) -> Provenance:
    plugin_dir = tmp_path / "some-plugin"
    plugin_dir.mkdir()
    (plugin_dir / "plugin.yaml").write_text(f"update_url: {update_url}\n", encoding="utf-8")
    row = {"revision": "a" * 40, "update_url": update_url, "pinned": False}
    return Provenance(name="some-plugin", klass=ProvenanceClass.GIT, path=plugin_dir, row=row)


def _never_called(url: str) -> str:
    raise AssertionError(f"ls_remote must not be reached when a feed URL is saved: {url!r}")


def test_feed_merge_bomb_is_refused_fast_and_leaves_update_status_unknown(tmp_path):
    feed_url = "https://example.invalid/feed.yml"
    prov = _git_provenance(tmp_path, update_url=feed_url)

    def stub_fetch(url: str) -> str:
        assert url == feed_url
        return _nested_merge_bomb(levels=24)

    result = _call_with_hard_timeout(
        lambda: check_provenanced(prov, fetch=stub_fetch, ls_remote=_never_called),
        timeout=5.0,
    )
    assert result.reason.startswith("feed unparseable:")
    assert "merge-key" in result.reason
    # Previous state untouched: no false "update available" verdict from a bomb document.
    assert result.update_available is None
    assert result.latest is None


def test_normal_feed_still_reports_an_update(tmp_path):
    feed_url = "https://example.invalid/feed.yml"
    prov = _git_provenance(tmp_path, update_url=feed_url)

    def stub_fetch(url: str) -> str:
        assert url == feed_url
        return "version: 9.9.9\nmin_hermes: '1.0.0'\n"

    result = check_provenanced(prov, fetch=stub_fetch, ls_remote=_never_called)
    assert "unparseable" not in result.reason
    assert result.latest == "9.9.9"


def test_feed_with_a_self_referencing_anchor_is_refused_not_crashed(tmp_path):
    """A pre-fix expansion-cap walk visited a node that refers back to itself (``&a [1, *a]``)
    by recursing once per level and only marking it visited once its children finished, so this
    14-byte feed recursed forever and raised ``RecursionError`` out of ``parse_feed_yml`` — which
    catches only ``yaml.YAMLError`` and re-raises as ``ValueError``, so a ``RecursionError``
    passed straight through — and then out of ``check_provenanced``, whose own ``try`` around
    the parse catches only ``ValueError``. A few bytes from any update feed must degrade the same
    way any other unparseable feed does, never crash the caller."""
    feed_url = "https://example.invalid/feed.yml"
    prov = _git_provenance(tmp_path, update_url=feed_url)

    def stub_fetch(url: str) -> str:
        assert url == feed_url
        return "version: '1'\na: &a [1, *a]\n"

    result = check_provenanced(prov, fetch=stub_fetch, ls_remote=_never_called)
    assert result.reason.startswith("feed unparseable:")
    assert result.update_available is None
    assert result.latest is None


def _deeply_nested_merge_feed(levels: int) -> str:
    """``levels`` levels of nested inline merge keys under an ordinary feed body — the same
    F2169 shape tested directly against ``hermes_yaml.safe_load`` in
    ``tests/test_hermes_yaml.py``, reached here through the real caller to prove the crash is
    gone end-to-end, not only at the helper that happens to own the cap."""
    doc = "{a: 1}"
    for _ in range(levels):
        doc = "{<<: " + doc + "}"
    return "version: '1'\nbomb: " + doc + "\n"


def test_feed_with_deep_nesting_is_refused_not_a_bare_recursionerror(tmp_path):
    """F2169: a feed with ~1,000 levels of nested inline merge keys has no repeated anchor, so
    the merge/alias expansion cap never engages — it instead blows the interpreter's recursion
    limit inside ruamel's own composer/constructor and, before the fix, raised a bare
    ``RecursionError`` straight out of ``check_provenanced``: past ``parse_feed_yml``'s
    ``except yaml.YAMLError`` (which a ``RecursionError`` is not), and past
    ``check_provenanced``'s own ``except ValueError`` around the parse. A downloaded update feed
    of any shape must degrade to a reason, never crash the update check."""
    feed_url = "https://example.invalid/feed.yml"
    prov = _git_provenance(tmp_path, update_url=feed_url)

    def stub_fetch(url: str) -> str:
        assert url == feed_url
        return _deeply_nested_merge_feed(levels=1_000)

    result = _call_with_hard_timeout(
        lambda: check_provenanced(prov, fetch=stub_fetch, ls_remote=_never_called),
        timeout=5.0,
    )
    assert result.reason.startswith("feed unparseable:")
    assert result.update_available is None
    assert result.latest is None
