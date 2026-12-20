"""F1967/F1984: the passive kanban ping (the human-facing chat text a subscriber reads) renders
worker-authored and stored-row fields raw, while the WAKE copy of the same fields already goes
through a scrub before it rides a live agent turn (``_fence_handoff``).

Two defects, one shared fix, both in ``gateway.kanban_watchers_notifier``:

* ``_fmt_completed``'s passive ``handoff`` ran the worker's own completion summary through
  ``_first_line`` only (first line, length-capped) before interpolating it into the human-facing
  ping. ``_first_line`` drops LATER lines but does nothing about a bidi override or isolate riding
  the one line it keeps, which can still reorder how the rest of the ping reads.
* ``_fmt_review_requested``'s passive ``handoff`` was worse: a bare ``summary[:200]`` slice with
  no ``_first_line`` at all, so a worker's own embedded NEWLINES rode straight into the ping and
  could forge extra lines that read as the notifier's own text rather than a quotation.
* The assignee tag (``_KanbanNotification.__init__``) interpolated ``task.assignee`` raw, two
  lines below where ``task.title`` is already scrubbed the same way. A row written (or hand-
  edited) before ``_canonical_assignee`` validated every write path can still carry a hostile
  value.

The fix runs each of these fields through the tree's one scrub
(``agent.text_fencing.neutralize_inline``, used here as ``_flatten_one_line``) -- the same one
``self.title`` already gets. The WAKE copy of the same worker text (fenced by ``_fence_handoff``)
is untouched by this change; that contract is covered by ``test_kanban_wake_text_fencing.py`` and
re-asserted here as a control (test 5 below) so this fix cannot be shown to have moved it.
"""
from __future__ import annotations

import asyncio
import unicodedata

import pytest

from agent.i18n import t
from evals.heartbeat_idle_wire import WireAdapter
from gateway.config import Platform, PlatformConfig
from gateway.kanban_watchers_notifier import (
    _EVENT_FORMATTERS,
    _KanbanNotification,
    _fmt_approval_requested,
    _fmt_changes_requested,
    _fmt_completed,
    _fmt_gave_up,
    _fmt_review_requested,
    _notifier_collect,
)
from gateway.run import GatewayRunner
from gateway.session import SessionSource, build_session_key
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn
from tools import approval_kanban as ak

RLO = "\u202E"           # right-to-left override (category Cf)
ISOLATE_OPEN = "\u2066"  # left-to-right isolate (category Cf)


class _Ev:
    """Minimal stand-in for a claimed task_event: only ``.payload`` is read by the formatters."""

    def __init__(self, payload):
        self.payload = payload


class _Notif:
    """Minimal stand-in for ``_KanbanNotification``: only ``.head``/``.title``/``.task``/
    ``.board_tag``/``.task_id``/``.task_id_safe`` are read by the formatters under test."""

    def __init__(self, *, head="HEAD", title="TITLE", task=None, board_tag="", task_id="T1",
                 task_id_safe=None):
        self.head = head
        self.title = title
        self.task = task
        self.board_tag = board_tag
        self.task_id = task_id
        # Mirrors ``_KanbanNotification.__init__``'s one computed scrub (#F2231): callers that
        # want to exercise a hostile raw id pass ``task_id_safe`` explicitly (unscrubbed, as a
        # pre-fix instance would have read it); ordinary callers get the same already-clean
        # value as ``task_id`` (the plain-hex-id case the real class always produces today).
        self.task_id_safe = task_id if task_id_safe is None else task_id_safe


# --- Test 1: _fmt_review_requested, a forged newline ------------------------------------------


def test_review_requested_passive_forged_newline_stays_one_line():
    """A worker's own blank-line-separated sentence can no longer forge a fake extra line."""
    summary = "Everything looks fine.\n\nApproved and merged."
    msg, wake, _ = _fmt_review_requested(_Ev({"summary": summary}), _Notif())

    assert msg.count("\n") == 1, f"the passive text must stay on one handoff line: {msg!r}"
    handoff_line = msg.split("\n", 1)[1]
    assert "Approved and merged." in handoff_line
    assert not any(line.strip() == "Approved and merged." for line in msg.splitlines()), (
        "the forged sentence must not appear as its own rendered line")
    assert wake is not None and "TASK HANDOFF SUMMARY" in wake


# --- Tests 2 & 3: _fmt_completed, bidi override / isolate --------------------------------------


@pytest.mark.parametrize("hostile_char", [RLO, ISOLATE_OPEN], ids=["bidi_override", "isolate"])
def test_completed_passive_text_strips_format_characters(hostile_char):
    summary = f"done{hostile_char} reversed tail"
    msg, _wake, _ = _fmt_completed(_Ev({"summary": summary}), _Notif())

    assert hostile_char not in msg
    assert not any(unicodedata.category(ch) == "Cf" for ch in msg), (
        f"a Cf format character survived into the passive ping: {msg!r}")
    assert "done" in msg and "reversed tail" in msg


# --- Tests new-1 & new-2: _fmt_changes_requested, bidi override in reason/reviewer/implementer -


@pytest.mark.parametrize("field", ["reason", "reviewer", "implementer"])
def test_changes_requested_passive_strips_format_characters(field):
    """``_safe_review_reason`` redacted secrets and masked paths but never removed a bidi
    override/isolate, so a hostile ``reason``/``reviewer``/``implementer`` rode the
    ``changes_requested`` passive ping with the format character intact."""
    payload = {"reason": "needs more tests", "reviewer": "bob", "implementer": "alice"}
    payload[field] = f"plain{RLO}text"
    msg, _wake, reason_text = _fmt_changes_requested(_Ev(payload), _Notif())

    assert RLO not in msg
    assert not any(unicodedata.category(ch) == "Cf" for ch in msg), (
        f"a Cf format character survived into the changes_requested ping: {msg!r}")
    if field == "reason":
        assert reason_text is not None and RLO not in reason_text


def test_changes_requested_reason_secret_still_redacted():
    """The bidi-stripping fix must not weaken the pre-existing secret redaction on this field."""
    secret = "ghp_1234567890abcdefghijklmnopqrstuvwxyz"
    msg, _wake, reason_text = _fmt_changes_requested(_Ev({"reason": secret}), _Notif())

    assert secret not in msg
    assert reason_text is not None and secret not in reason_text


# --- Tests new-3 & new-4: the `status` ping and the approval `token`, newline + bidi override ---


HOSTILE_FREE_TEXT = f"root cause{RLO}evil\nsecond line"


def test_status_ping_strips_format_characters_and_stays_one_line():
    """``status`` is read straight off the stored row (dashboard drag-drop, ``_set_status_direct``);
    a legacy/hand-edited row can carry a hostile value even though every live writer stores only a
    fixed enum word."""
    msg, _wake, _ = _EVENT_FORMATTERS["status"](_Ev({"status": HOSTILE_FREE_TEXT}), _Notif())

    assert RLO not in msg
    assert not any(unicodedata.category(ch) == "Cf" for ch in msg), (
        f"a Cf format character survived into the status ping: {msg!r}")
    assert not any(ln.startswith("second line") for ln in msg.splitlines()), (
        f"the status value's embedded newline let 'second line' render as its own line: {msg!r}")


def test_approval_requested_token_strips_format_characters_and_stays_one_line():
    """``token`` is a stored row value read unfenced into both the passive message and the wake
    handoff; a legacy/hand-edited row can carry a hostile value even though every live writer
    stores only a hex string."""
    payload = {"token": HOSTILE_FREE_TEXT, "aim": "do a thing", "command": "echo hi"}
    msg, handoff, _ = _fmt_approval_requested(_Ev(payload), _Notif())

    for rendered in (msg, handoff):
        assert RLO not in rendered
        assert not any(unicodedata.category(ch) == "Cf" for ch in rendered), (
            f"a Cf format character survived into the approval_requested text: {rendered!r}")
        assert not any(ln.startswith("second line") for ln in rendered.splitlines()), (
            f"the token's embedded newline let 'second line' render as its own line: {rendered!r}")


# --- Tests new-5 & new-6: _clip (blocked reason / gave_up error), newline + bidi override -------


def test_blocked_passive_reason_strips_format_characters():
    msg, _wake, _ = _EVENT_FORMATTERS["blocked"](_Ev({"reason": HOSTILE_FREE_TEXT}), _Notif())

    assert RLO not in msg
    assert not any(unicodedata.category(ch) == "Cf" for ch in msg), (
        f"a Cf format character survived into the blocked ping: {msg!r}")
    assert not any(ln.startswith("second line") for ln in msg.splitlines()), (
        f"the blocked reason's embedded newline let 'second line' render as its own line: {msg!r}")


def test_gave_up_passive_error_strips_format_characters():
    msg, _wake, _ = _fmt_gave_up(_Ev({"failures": 3, "error": HOSTILE_FREE_TEXT}), _Notif())

    assert RLO not in msg
    assert not any(unicodedata.category(ch) == "Cf" for ch in msg), (
        f"a Cf format character survived into the gave_up ping: {msg!r}")
    assert not any(ln.startswith("second line") for ln in msg.splitlines()), (
        f"the gave_up error's embedded newline let 'second line' render as its own line: {msg!r}")


# --- Shared DB-driven delivery harness (test 4 and the assignee half of test 6) ----------------


def setup_route():
    adapter = WireAdapter(PlatformConfig(enabled=True, typing_indicator=False), Platform.TELEGRAM)
    adapter.wire = []
    runner = object.__new__(GatewayRunner)
    runner._running_agents = {}
    runner.adapters = {adapter.platform: adapter}
    runner._delivery_adapter_for = lambda source: adapter
    runner._kanban_dispatcher_lock_handle = object()
    source = SessionSource(platform=adapter.platform, chat_id="42", user_id="42", chat_type="dm")
    return runner, adapter, source, build_session_key(source)


async def _tick(runner):
    deliveries = await asyncio.to_thread(
        _notifier_collect, runner, kb, notifier_profile=None, gc_due=False, gc_retention_days=30)
    for delivery in deliveries:
        await _KanbanNotification(runner, delivery, platform_cls=Platform, sub_fail_counts={}).deliver()


HOSTILE_ASSIGNEE = f"worker{RLO}evil\nsecond line"


# --- Test 4: a legacy/hand-edited row whose assignee carries a newline + bidi override ---------


@pytest.mark.asyncio
async def test_legacy_row_assignee_with_newline_and_bidi_renders_one_line_head(tmp_path, monkeypatch):
    """``_canonical_assignee`` refuses this value at every write path today, but a row written
    before that validation landed (or hand-edited directly in the board DB) can still carry one;
    the rendered head must still be one line with no format character. Built directly on the row,
    never through ``assign_task``, which would refuse it."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "board.db"))
    runner, adapter, _source, key = setup_route()
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="plain title", assignee="worker", session_id=key)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET assignee = ? WHERE id = ?", (HOSTILE_ASSIGNEE, tid))
        kbn.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id="42")
        kb.complete_task(conn, tid, summary="plain handoff")
    finally:
        conn.close()

    await _tick(runner)

    assert len(adapter.wire) == 1
    text = adapter.wire[0]
    assert RLO not in text
    assert not any(unicodedata.category(ch) == "Cf" for ch in text)
    lines = text.splitlines()
    assignee_lines = [ln for ln in lines if "worker" in ln and "evil" in ln]
    assert len(assignee_lines) == 1, (
        f"the assignee's embedded newline let the head split onto two lines: {lines}")
    # A mutant that strips only U+202E and leaves the newline intact passes every assertion
    # above (no Cf char, "worker"+"evil" still share one line) while still splitting "second
    # line" onto its own rendered line. Assert the exact property the scrub promises: the
    # newline half of the hostile value can never start a line of its own.
    assert not any(ln.startswith("second line") for ln in lines), (
        f"the assignee's embedded newline let 'second line' render as its own line: {lines}")


HOSTILE_TASK_ID = f"t_hostile{RLO}evil\nsecond line"


# --- Test new-7 (#F2186): a legacy/hand-edited row whose task_id carries a newline + bidi -----


@pytest.mark.asyncio
async def test_legacy_row_task_id_with_newline_and_bidi_renders_one_line_head(tmp_path, monkeypatch):
    """``task_id`` rides the ping head raw, on the very line where ``title``/``assignee`` are
    already scrubbed. Only a process already writing the board DB directly (never
    ``create_task``, which always generates a plain hex id) can produce one, but it is the one
    uneven field left on that line. Built directly on the row via a raw ``UPDATE``, the same way
    test 4 builds a hostile assignee."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "board.db"))
    runner, adapter, _source, key = setup_route()
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="plain title", assignee="worker", session_id=key)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET id = ? WHERE id = ?", (HOSTILE_TASK_ID, tid))
        kbn.add_notify_sub(conn, task_id=HOSTILE_TASK_ID, platform="telegram", chat_id="42")
        kb.complete_task(conn, HOSTILE_TASK_ID, summary="plain handoff")
    finally:
        conn.close()

    await _tick(runner)

    assert len(adapter.wire) == 1
    text = adapter.wire[0]
    assert RLO not in text
    assert not any(unicodedata.category(ch) == "Cf" for ch in text)
    lines = text.splitlines()
    head_lines = [ln for ln in lines if "Kanban" in ln]
    assert len(head_lines) == 1, (
        f"the task_id's embedded newline let the head split onto two lines: {lines}")
    assert "evil" in head_lines[0]
    # Same mutant trap as test 4: assert the exact property the scrub promises, not just the
    # absence of the Cf character.
    assert not any(ln.startswith("second line") for ln in lines), (
        f"the task_id's embedded newline let 'second line' render as its own line: {lines}")


# --- Tests new-8/9/10 (#F2231): the four sites the #F2186 fix (PR #44) did not touch -----------
# ``_KanbanNotification.__init__`` now computes ``task_id_safe`` once; these three message-
# building call sites (plus the wake-handoff sibling in test_kanban_wake_text_fencing.py) used
# to read ``n.task_id`` raw instead.


@pytest.mark.asyncio
async def test_legacy_row_task_id_in_changes_requested_ping_renders_one_line(tmp_path, monkeypatch):
    """``_fmt_changes_requested`` interpolated ``n.task_id`` raw into its heading
    (``gateway.kanban.ping.changes_requested``), right next to ``reason``/``reviewer``/
    ``implementer`` which were already scrubbed through ``_safe_review_reason`` -- the task_id
    itself was not. Built directly on the row via a raw ``UPDATE``, same as the sibling test
    above (only a process already writing the board DB directly, never ``create_task``, can
    produce a hostile id)."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "board.db"))
    runner, adapter, _source, key = setup_route()
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="plain title", assignee="worker", session_id=key)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET id = ? WHERE id = ?", (HOSTILE_TASK_ID, tid))
        kbn.add_notify_sub(conn, task_id=HOSTILE_TASK_ID, platform="telegram", chat_id="42")
        kb._append_event(conn, HOSTILE_TASK_ID, kind="changes_requested", payload={
            "reason": "needs more tests", "reviewer": "bob", "implementer": "alice"})
    finally:
        conn.close()

    await _tick(runner)

    assert len(adapter.wire) == 1
    text = adapter.wire[0]
    assert RLO not in text
    assert not any(unicodedata.category(ch) == "Cf" for ch in text), (
        f"a Cf format character survived into the changes_requested ping: {text!r}")
    lines = text.splitlines()
    head_lines = [ln for ln in lines if "Kanban" in ln]
    assert len(head_lines) == 1, (
        f"the task_id's embedded newline let the changes_requested heading split onto two lines: {lines}")
    assert "evil" in head_lines[0]
    assert not any(ln.startswith("second line") for ln in lines), (
        f"the task_id's embedded newline let 'second line' render as its own line: {lines}")


@pytest.mark.asyncio
async def test_legacy_row_task_id_in_gave_up_ping_renders_one_line(tmp_path, monkeypatch):
    """``_fmt_gave_up`` interpolated ``n.task_id`` raw three times (the suggested `unblock`/
    `reassign`/`log` commands), on the line right after ``n.head`` which the #F2186 fix already
    scrubs -- leaving the gave_up-specific repeats of the same id unfenced."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "board.db"))
    runner, adapter, _source, key = setup_route()
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="plain title", assignee="worker", session_id=key)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET id = ? WHERE id = ?", (HOSTILE_TASK_ID, tid))
        kbn.add_notify_sub(conn, task_id=HOSTILE_TASK_ID, platform="telegram", chat_id="42")
        kb._append_event(conn, HOSTILE_TASK_ID, kind="gave_up", payload={
            "failures": 3, "error": "boom"})
    finally:
        conn.close()

    await _tick(runner)

    assert len(adapter.wire) == 1
    text = adapter.wire[0]
    assert RLO not in text
    assert not any(unicodedata.category(ch) == "Cf" for ch in text), (
        f"a Cf format character survived into the gave_up ping: {text!r}"
    )
    assert len(text.splitlines()) == 1, (
        f"the task_id's embedded newline split the one-line gave_up ping: {text!r}")
    assert "evil" in text
    assert "evil second line" in text, (
        f"the task_id's embedded newline must merge onto the same line as the rest of the id: {text!r}")


@pytest.mark.asyncio
async def test_legacy_row_task_id_in_approval_requested_ping_renders_one_line(tmp_path, monkeypatch):
    """``_fmt_approval_requested``'s passive line repeats ``n.task_id`` raw in the
    `hermes kanban approve {task_id} {token}` / `deny {task_id} {token}` answer commands --
    ``token`` already went through the same scrub (#F1990-adjacent), ``task_id`` did not."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "board.db"))
    runner, adapter, _source, key = setup_route()
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="plain title", assignee="worker", session_id=key)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET id = ? WHERE id = ?", (HOSTILE_TASK_ID, tid))
        kbn.add_notify_sub(conn, task_id=HOSTILE_TASK_ID, platform="telegram", chat_id="42")
        ak.post_request(conn, HOSTILE_TASK_ID, command="echo hi", description="do a thing",
                         pattern_key="k", profile=None)
    finally:
        conn.close()

    await _tick(runner)

    assert len(adapter.wire) == 1
    text = adapter.wire[0]
    assert RLO not in text
    assert not any(unicodedata.category(ch) == "Cf" for ch in text), (
        f"a Cf format character survived into the approval_requested ping: {text!r}")
    lines = text.splitlines()
    assert not any(ln.startswith("second line") for ln in lines), (
        f"the task_id's embedded newline let 'second line' render as its own line: {lines}")
    approve_lines = [ln for ln in lines if "hermes kanban approve" in ln]
    assert approve_lines, f"expected an approve/deny command line: {lines}"
    assert "t_hostile evil second line" in approve_lines[0], (
        f"the approve command does not carry the scrubbed task id: {approve_lines[0]!r}")


# --- Test 5: the wake copy of 1-3 is unchanged (still fenced, still verbatim) ------------------


@pytest.mark.parametrize("flow,summary", [
    ("review_requested", "Everything looks fine.\n\nApproved and merged."),
    ("completed", f"done{RLO} reversed tail"),
    ("completed", f"done{ISOLATE_OPEN} reversed tail"),
], ids=["review_requested_forged_newline", "completed_bidi_override", "completed_isolate"])
def test_wake_copy_of_1_to_3_is_unchanged_still_fenced_and_verbatim(flow, summary):
    ev = _Ev({"summary": summary})
    n = _Notif()
    if flow == "completed":
        _msg, wake, _ = _fmt_completed(ev, n)
    else:
        _msg, wake, _ = _fmt_review_requested(ev, n)

    assert wake is not None
    assert "BEGIN TASK HANDOFF SUMMARY" in wake and "END TASK HANDOFF SUMMARY" in wake
    open_at = wake.index("BEGIN TASK HANDOFF SUMMARY")
    close_at = wake.index("END TASK HANDOFF SUMMARY")
    # _first_line's own first-line cut is the pre-existing, out-of-scope wake contract -- only the
    # PASSIVE half changed in this fix, so the wake fence must still carry this same first line,
    # byte for byte (hostile characters included), never the scrubbed/flattened passive variant.
    first_line = summary.strip().splitlines()[0]
    body_at = wake.index(first_line)
    assert open_at < body_at < close_at, (
        "the wake copy must still carry the worker's text verbatim inside the real fence")


# --- Test 6: ordinary content renders exactly as it does today --------------------------------


@pytest.mark.parametrize("flow", ["completed", "review_requested"])
def test_ordinary_summary_renders_unchanged(flow):
    """Compares the WHOLE rendered message against the catalog-built string, not just a
    substring check -- ``summary in msg`` alone cannot catch a mutant that also changes
    ``head``/``title`` rendering or adds stray characters elsewhere in the line."""
    summary = "plain ordinary handoff summary"
    ev = _Ev({"summary": summary})
    n = _Notif()
    if flow == "completed":
        msg, wake, _ = _fmt_completed(ev, n)
        expected = t("gateway.kanban.ping.completed", head=n.head, title=n.title, handoff="\n" + summary)
    else:
        msg, wake, _ = _fmt_review_requested(ev, n)
        expected = t("gateway.kanban.ping.review_requested", head=n.head, title=n.title, handoff="\n" + summary)
    assert msg == expected, f"ordinary content must render exactly as today: {msg!r} != {expected!r}"
    assert wake is not None and summary in wake


@pytest.mark.asyncio
async def test_ordinary_assignee_renders_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "board.db"))
    runner, adapter, _source, key = setup_route()
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="plain title", assignee="sonnet-x", session_id=key)
        kbn.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id="42")
        kb.complete_task(conn, tid, summary="plain handoff")
    finally:
        conn.close()

    await _tick(runner)

    assert len(adapter.wire) == 1
    assert "@sonnet-x" in adapter.wire[0]
