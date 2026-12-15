"""Tests: gateway.kanban_notification_redact (F1400).

This module covers host names, the home folder and other filesystem paths -- the class
``gateway.kanban_notification_centre._redact``'s docstring promises but, before this fix,
delegated entirely to a credential scrubber that never touched any of them. See
``tests/test_kanban_notification_centre.py`` for the composed-``_redact`` integration tests
(the credential scrub still runs, and ordinary text survives unchanged).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from gateway.kanban_notification_redact import redact_hosts_and_paths


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Isolate ``Path.home()`` the way tests/AGENTS.md prescribes, so this test never reads
    (or could leak) the real box's home directory."""
    fake_home = tmp_path / "home-dir"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    return fake_home


# ── the home folder ──────────────────────────────────────────────────────────

def test_a_path_under_the_home_folder_collapses_to_its_display_form(home):
    text = f"see {home}/.hermes/kanban/notes.md for the backstory"
    out = redact_hosts_and_paths(text)
    assert str(home) not in out
    assert out == "see ~/.hermes/kanban/notes.md for the backstory"


def test_the_bare_home_folder_with_nothing_after_it_still_collapses(home):
    out = redact_hosts_and_paths(f"the box's home is {home}")
    assert str(home) not in out
    assert out == "the box's home is ~"


def test_a_sibling_directory_with_the_same_prefix_is_not_mistaken_for_home(home):
    """``/home/x`` must not eat the start of ``/home/x2`` (a different, real directory): the
    sibling is a path like any other, so it is still shortened by the other-paths pass -- just
    not by the home collapse, and not into a mangled ``~2``."""
    sibling = home.parent / (home.name + "2")
    out = redact_hosts_and_paths(f"compare {home} against {sibling}")
    assert str(home) not in out
    assert str(sibling) not in out
    assert "~2" not in out
    assert out == f"compare ~ against .../{sibling.name}"


# ── other absolute paths ─────────────────────────────────────────────────────

def test_an_absolute_path_outside_the_home_folder_is_shortened_to_its_tail(home):
    out = redact_hosts_and_paths("wrote the report to /var/lib/secret-app/quarterly.json")
    assert "/var/lib/secret-app" not in out
    assert out == "wrote the report to .../quarterly.json"


def test_a_short_single_segment_root_is_left_alone(home):
    """``/etc`` alone identifies nothing; the shortener only fires on 2+ segments."""
    out = redact_hosts_and_paths("check /etc for the usual suspects")
    assert out == "check /etc for the usual suspects"


def test_a_url_path_is_not_mistaken_for_a_filesystem_path(home):
    out = redact_hosts_and_paths("see https://example.com/docs/guide for details")
    assert out == "see https://example.com/docs/guide for details"


def test_a_numeric_fraction_is_not_mistaken_for_a_path(home):
    out = redact_hosts_and_paths("used 3/4 cup of flour and a 16/9 ratio")
    assert out == "used 3/4 cup of flour and a 16/9 ratio"


# ── machine-name-shaped tokens ───────────────────────────────────────────────

def test_a_tailnet_hostname_is_masked(home):
    out = redact_hosts_and_paths("ssh to devbox-07.tailabc123def.ts.net and check the logs")
    assert "devbox-07.tailabc123def.ts.net" not in out
    assert "ssh to \u00abredacted-host\u00bb and check the logs" == out


def test_an_ordinary_word_is_not_mistaken_for_a_tailnet_hostname(home):
    out = redact_hosts_and_paths("the retail outlet closed early")
    assert out == "the retail outlet closed early"


# ── ordinary text ─────────────────────────────────────────────────────────────

def test_ordinary_title_and_summary_text_is_unchanged(home):
    text = "Round 2 fixes landed on PR #21, new head 92f337616d on top of reviewed cf2b4c5707."
    assert redact_hosts_and_paths(text) == text


def test_empty_and_falsy_input_pass_through(home):
    assert redact_hosts_and_paths("") == ""
    assert redact_hosts_and_paths(None) is None


# ── all three classes together ───────────────────────────────────────────────

def test_all_three_classes_in_one_body_are_each_handled(home):
    text = (
        f"deployed from {home}/etc_dash_dev to prod-07.tail9c2e1f.ts.net, "
        "config pulled from /opt/secrets/app.yaml"
    )
    out = redact_hosts_and_paths(text)
    assert str(home) not in out
    assert "prod-07.tail9c2e1f.ts.net" not in out
    assert "/opt/secrets" not in out
    assert out == (
        "deployed from ~/etc_dash_dev to \u00abredacted-host\u00bb, "
        "config pulled from .../app.yaml"
    )
