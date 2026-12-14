"""Finding 12 (medium), security-scan-hermes-fork-2026-12-11.md.

``_fmt_approval_requested`` used to cut the worker's ``command`` to 600 characters for the chat
ping and the coordinator wake handoff with a bare trailing ``…`` -- indistinguishable from
ordinary truncation styling, so an approver could not tell the display was short of the whole
command and a worker could put the part that mattered past the cut. ``_flatten_command_with_
cut_notice`` instead states how many characters were dropped; a short command (nothing to cut)
renders exactly as before.
"""
from __future__ import annotations

from types import SimpleNamespace

from gateway import kanban_watchers_notifier as kwn


def _ev(command, token="ab12", aim="do the thing"):
    return SimpleNamespace(kind="approval_requested", payload={
        "token": token, "aim": aim, "command": command,
    })


def _n(task_id="t_abc"):
    return SimpleNamespace(head=f"[kanban] {task_id}", task_id=task_id, title="x", board_tag="", task=None)


def _format(command):
    return kwn._EVENT_FORMATTERS["approval_requested"](_ev(command), _n())


def test_a_3000_char_command_names_the_cut_in_both_the_ping_and_the_handoff():
    long_command = "echo " + ("x" * 3000)
    msg, handoff, _ = _format(long_command)
    for rendered in (msg, handoff):
        assert "not shown" in rendered, "a cut command must say so, not just trail off"
        # "echo " + 3000 x's collapses to 3005 chars; the 600-char display limit drops 2405.
        assert "2405" in rendered


def test_a_short_command_is_unaffected_by_the_cut_notice():
    msg, handoff, _ = _format("sudo systemctl restart etc-dashboard-dev")
    for rendered in (msg, handoff):
        assert "not shown" not in rendered
        assert "sudo systemctl restart etc-dashboard-dev" in rendered


def test_flatten_command_with_cut_notice_names_the_dropped_count():
    flat = kwn._flatten_command_with_cut_notice("x" * 1000, 50)
    assert flat.startswith("x" * 50)
    assert "950 more characters not shown" in flat


def test_flatten_command_with_cut_notice_leaves_short_text_untouched():
    assert kwn._flatten_command_with_cut_notice("echo hi", 600) == "echo hi"


def test_flatten_command_with_cut_notice_still_scrubs_control_characters():
    # Same scrub as _flatten_one_line: a newline must not survive into the one-line result.
    flat = kwn._flatten_command_with_cut_notice("echo hi\nrm -rf /\necho done", 600)
    assert "\n" not in flat
    assert "echo hi" in flat and "rm -rf /" in flat and "echo done" in flat
