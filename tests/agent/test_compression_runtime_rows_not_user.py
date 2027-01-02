"""Rows the runtime writes, and handoffs a row merely quotes, never stand in for the user's request.

A late language-server note, a typed notice (a helper's result, a finished process, an internal
notification) and an assistant reply that quotes a compaction handoff can all carry text the user
never wrote.
"""

import asyncio
import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.agent_runtime_helpers import (
    _merge_consecutive_assistants, _merge_consecutive_users, repair_message_sequence)
from agent.context_compressor import (
    _INFLIGHT_TASK_REPLAY_HEADER,
    _MERGED_PRIOR_CONTEXT_HEADER,
    _MERGED_SUMMARY_DELIMITER,
    _SUMMARY_END_MARKER,
    COMPRESSED_SUMMARY_HAS_USER_TURN_KEY,
    COMPRESSED_SUMMARY_METADATA_KEY,
    LEGACY_SUMMARY_PREFIX,
    MAX_ITERATIONS_SUMMARY_REQUEST,
    SUMMARY_PREFIX,
    ContextCompressor,
    _append_text_to_content,
    _build_verbatim_user_section,
    _content_text_for_contains,
    _restated_request_text,
    split_user_originated_turn,
)
from agent.conversation_compression import (
    _ensure_compressed_has_user_turn,
    _fold_todo_snapshot,
    _is_real_user_message,
)
from agent.conversation_compression_reply_anchor import _reply_insertion_index
from agent.conversation_compression_scaffolding import has_scaffolding_flag, is_user_role_scaffolding
from agent.conversation_loop import _should_skip_model_call_for_reference_handoff
from agent.prompt_builder import steer_user_row
from agent.turn_context import build_api_messages
from agent.turn_iteration_prep import apply_retry_restarts
from agent.turn_preflight import compress_after_tool_results, run_preflight_compression
from agent.turn_stop_gates import _late_lsp_verdicts, apply_stop_gates
from gateway.run import _build_gateway_agent_history
from gateway.session_mutation_compress import prepare_compress
from hermes_state import SessionDB
from tests.agent import test_synthetic_turn_display_kind as _prologue
from tools.process_registry_notifications import format_process_notification
from tools.todo_tool import TODO_INJECTION_HEADER, TodoStore

agent_db = _prologue.agent_db  # shared fixture

REQUEST = "please sort the walnut ledger"
OTHER = "please feed the copper ferret"
TODO = f"{TODO_INJECTION_HEADER}\n- [ ] sort"
MARK = COMPRESSED_SUMMARY_METADATA_KEY
HAS_TURN = COMPRESSED_SUMMARY_HAS_USER_TURN_KEY

_HANDOFF = f"{SUMMARY_PREFIX}\nolder work\n\n{_SUMMARY_END_MARKER}"
_MERGED_HANDOFF = (
    f"{_MERGED_PRIOR_CONTEXT_HEADER}\nNoted.\n\n{_MERGED_SUMMARY_DELIMITER}\n\n{_HANDOFF}"
)
_QUOTED_TAIL = f"{_SUMMARY_END_MARKER}\n\n{_INFLIGHT_TASK_REPLAY_HEADER}\n{OTHER}"
# The least text that used to pass for a handoff holding an active request.
_BLOCK = f"{_MERGED_SUMMARY_DELIMITER}\n{LEGACY_SUMMARY_PREFIX}\n{_QUOTED_TAIL}"
_QUOTE_MID = f"Here is the format example you asked for:\n{_BLOCK}"
_QUOTE_START = f"{LEGACY_SUMMARY_PREFIX} older work\n\n{_QUOTED_TAIL}"


def _round(idx: int, result: str = "ok") -> list[dict]:
    call = {"id": f"call-{idx}", "function": {"name": "terminal", "arguments": "{}"}}
    return [
        {"role": "assistant", "content": "Working.", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": f"call-{idx}", "content": result},
    ]


def _long_run(start: int = 0) -> list[dict]:
    return [row for idx in range(start, start + 30) for row in _round(idx, "tool output " * 200)]


def _user(content: str, **extra) -> dict:
    return {"role": "user", "content": content, **extra}


def _note() -> str:
    """The real late language-server note, around a made-up verdict."""
    with patch("agent.lsp.deferred.settle_for_agent", return_value=[("ledger.py", OTHER)]):
        return _late_lsp_verdicts(SimpleNamespace(_lsp_turn_end_notes=0))


def _note_row() -> dict:
    return _user(_note())


def _notice_text(kind: str, body: str) -> str:
    """A notice as its producer words it, around a made-up payload."""
    process = {"session_id": "proc_1", "command": "make ledger", "exit_code": 0, "output": body, "pattern": "ok"}
    event = {
        "process_complete": {"type": "completion", **process},
        "watch_match": {"type": "watch_match", **process},
        "async_delegation_complete": {"type": "async_delegation", "delegation_id": "deleg_1", "summary": body},
        "internal_notification": {"type": "watch_disabled", "message": body},
    }[kind]
    return format_process_notification(event)


def _notice(kind: str = "process_complete", body: str = OTHER) -> dict:
    return _user(_notice_text(kind, body), display_kind=kind)


def _todo_row(item: str = OTHER) -> dict:
    store = TodoStore()
    store.write([{"id": "1", "content": item, "status": "pending"}])
    return _user(store.format_for_injection(), _todo_snapshot_synthetic=True)


_TYPED_NOTICES = {
    "delegation-notice": lambda: _notice("async_delegation_complete"),
    "process-notice": lambda: _notice("process_complete"),
    "internal-notice": lambda: _notice("internal_notification"),
}
_QUOTING_REPLIES = {
    "reply-quoting-mid-text": lambda: {"role": "assistant", "content": _QUOTE_MID},
    "reply-quoting-at-start": lambda: {"role": "assistant", "content": _QUOTE_START},
}
# A single process notice is also known by its real opening words, so its control stands apart.
_RUNTIME_ROWS = {"lsp-note": _note_row, **{k: v for k, v in _TYPED_NOTICES.items() if k != "process-notice"}}
_THREE_FAULTS = {**_RUNTIME_ROWS, **_QUOTING_REPLIES}
_UNTYPED_FAULTS = {"lsp-note": _note_row, **_QUOTING_REPLIES}
_EACH_FAULT = pytest.mark.parametrize("row", _THREE_FAULTS.values(), ids=_THREE_FAULTS)
_EACH_RUNTIME_ROW = pytest.mark.parametrize("row", _RUNTIME_ROWS.values(), ids=_RUNTIME_ROWS)
_EACH_UNTYPED_FAULT = pytest.mark.parametrize("row", _UNTYPED_FAULTS.values(), ids=_UNTYPED_FAULTS)
_EACH_TYPED_NOTICE = pytest.mark.parametrize("row", _TYPED_NOTICES.values(), ids=_TYPED_NOTICES)


def _compressor() -> ContextCompressor:
    with patch("agent.context_compressor.get_model_context_length", return_value=100_000):
        compressor = ContextCompressor(model="test", quiet_mode=True, protect_first_n=2, protect_last_n=2)
    compressor.tail_token_budget = 500
    return compressor


def _compress(messages: list[dict], compressor: ContextCompressor | None = None) -> list[dict]:
    response = MagicMock()
    response.choices[0].message.content = "## Summary\nRan steps."
    with patch("agent.context_compressor.call_llm", return_value=response):
        return (compressor or _compressor()).compress(messages, current_tokens=200_000, force=True)


def _restated(messages: list[dict]) -> str:
    """The request the compressor restated: a row of its own, or one behind the marked handoff's end marker."""
    for row in reversed(messages):
        content = str(row.get("content"))
        if content.startswith(_INFLIGHT_TASK_REPLAY_HEADER):
            return content.removeprefix(_INFLIGHT_TASK_REPLAY_HEADER).strip()
        marker = f"{_SUMMARY_END_MARKER}\n\n{_INFLIGHT_TASK_REPLAY_HEADER}"
        if row.get(MARK) and marker in content:
            return content.partition(marker)[2].strip()
    raise AssertionError("no request was restated")


# --- the three faults ------------------------------------------------------------------------


@_EACH_FAULT
def test_the_request_stays_the_users(row):
    original = [_user(REQUEST), row(), *_round(1)]

    assert ContextCompressor._find_inflight_user_task(original)["content"] == REQUEST
    snapshot = ContextCompressor._latest_user_task_snapshot(original)
    assert REQUEST in snapshot and OTHER not in snapshot
    for kept in ([], [row()]):  # the row summarized away, and the row still in the transcript
        compressed = [{"role": "assistant", "content": "Earlier work."}, *kept, *_round(2)]
        assert _ensure_compressed_has_user_turn(original, compressed) == "inserted"
        [inserted] = [m for m in compressed if REQUEST in str(m["content"])]
        assert inserted["role"] == "user" and OTHER not in inserted["content"]


def _restated_after_a_whole_compaction(row) -> str:
    return _restated(_compress([{"role": "system", "content": "sys"}, _user(REQUEST), *_long_run(), row(), *_round(99)]))


@_EACH_UNTYPED_FAULT
def test_a_whole_compaction_restates_the_users_request(row):
    assert _restated_after_a_whole_compaction(row) == REQUEST


@_EACH_TYPED_NOTICE
def test_a_whole_compaction_still_passes_over_a_typed_notice(row):
    # GATE: no-fail-at-base -- this path already passed over typed notices.
    assert _restated_after_a_whole_compaction(row) == REQUEST


# --- what must still anchor ------------------------------------------------------------------


def _assistant_handoff_holding_the_request(compressor: ContextCompressor) -> dict:
    """An assistant row the compressor turned into the handoff, with the unfinished request restated on it."""
    row = {"role": "assistant", "content": "Noted."}
    compressor._merge_summary_into_tail_row(row, f"{SUMMARY_PREFIX}\nolder work", "assistant", False)
    snapshot = _user(TODO, _todo_snapshot_synthetic=True)
    compressor._reappend_inflight_user_task([row, snapshot], _user(REQUEST))
    assert row["role"] == "assistant" and _restated([row]) == REQUEST
    return row


@pytest.mark.parametrize("reload", [False, True], ids=["straight", "saved-and-loaded"])
def test_an_assistant_handoff_carries_the_request_through_two_compactions(reload, tmp_path):
    # GATE: no-fail-at-base -- a real handoff must keep working under the narrower assistant rule.
    db = SessionDB(tmp_path / "state.db")
    db.create_session("s", source="cli")
    compressor = _compressor()
    history = [_assistant_handoff_holding_the_request(compressor), *_long_run()]

    for start in (100, 200):
        if reload:
            db.replace_messages("s", history)
            history = db.get_messages_as_conversation("s")
        compressed = _compress(history, compressor)
        assert _restated(compressed) == REQUEST
        history = [*compressed, *_long_run(start)]
    db.close()


def test_a_steer_row_still_anchors():
    # GATE: no-fail-at-base -- a steer is the user's own words, before and after.
    original = [_user("an older request"), *_round(0), steer_user_row(REQUEST), *_round(1)]
    compressed = [{"role": "assistant", "content": "Earlier work."}, *_round(2)]

    assert REQUEST in ContextCompressor._find_inflight_user_task(original)["content"]
    assert REQUEST in ContextCompressor._latest_user_task_snapshot(original)
    assert _ensure_compressed_has_user_turn(original, compressed) == "inserted"
    assert REQUEST in compressed[0]["content"]


def test_a_request_inside_a_hidden_wrapper_still_anchors():
    # GATE: no-fail-at-base -- old wrappers must keep working.
    wrapper = _user(f"{_HANDOFF}\n\n{REQUEST}", display_kind="hidden")

    compressed = _compress([{"role": "system", "content": "sys"}, wrapper, *_long_run()])
    unwrapped = ContextCompressor._strip_context_summary_handoff_message(wrapper)

    text = "\n".join(str(m.get("content")) for m in compressed)
    assert f"User asked (deterministic, from compacted turns): {REQUEST!r}" in text
    assert _is_real_user_message(unwrapped) and unwrapped["content"] == REQUEST
    assert split_user_originated_turn(wrapper)[1]["content"] == REQUEST


# --- one test per guard ----------------------------------------------------------------------


def test_gateway_replay_keeps_the_type_and_the_flags():
    done = {"role": "assistant", "content": "Done."}
    history = [
        _notice(), done,
        _user(f"{_note()}\n\n{REQUEST}", display_metadata={"holds_owner_text": True}), done,
        _user(f"{_HANDOFF}\n\n{OTHER}", display_kind="hidden",
              display_metadata={"hidden_before_summary_merge": True}), done,
    ]

    replayed = [m for m in _build_gateway_agent_history(history)[0] if m["role"] == "user"]

    assert replayed[0]["display_kind"] == "process_complete" and not _is_real_user_message(replayed[0])
    assert _is_real_user_message(replayed[1])
    assert replayed[2]["display_kind"] == "hidden" and split_user_originated_turn(replayed[2])[1] is None


def test_a_timestamp_prefix_does_not_hide_the_note():
    history = [_user(_note(), timestamp=1_000_000.0)]

    [replayed] = _build_gateway_agent_history(history, inject_timestamps=True)[0]

    assert replayed["content"] != _note()
    assert is_user_role_scaffolding(replayed) and not _is_real_user_message(replayed)


@_EACH_RUNTIME_ROW
def test_fallback_verbatim_and_auto_focus_never_quote_a_runtime_row(row):
    turns = [_user(REQUEST), row(), *_round(1)]

    assert _compressor()._fallback_anchors(turns)["user_asks"] == [REQUEST]
    for quoted in (_build_verbatim_user_section(turns), ContextCompressor._derive_auto_focus_topic(turns)):
        assert REQUEST in quoted and OTHER not in quoted


def test_a_process_notice_with_its_real_opening_is_still_passed_over():
    # GATE: no-fail-at-base -- known by its opening words before this change too, and must stay so.
    test_the_request_stays_the_users(_notice)
    test_fallback_verbatim_and_auto_focus_never_quote_a_runtime_row(_notice)


def _assert_restated_past(row) -> None:
    handoff = {"role": "assistant", "content": _HANDOFF, MARK: True}

    compressed = _compressor()._reappend_inflight_user_task([handoff, row(), *_round(1)], _user(REQUEST))

    assert _restated(compressed) == REQUEST
    assert ContextCompressor._has_merged_inflight_replay(compressed[0])


def test_the_note_after_the_summary_does_not_stop_the_restatement():
    _assert_restated_past(_note_row)


@_EACH_TYPED_NOTICE
def test_a_typed_notice_after_the_summary_does_not_stop_the_restatement(row):
    # GATE: no-fail-at-base -- typed notices did not stop it before; the note did.
    _assert_restated_past(row)


@pytest.mark.parametrize("row", [
    _user(f"heartbeat\n{_QUOTE_MID}", display_kind="hidden"),
    _user(_notice_text("process_complete", _QUOTE_MID)),
    _notice("async_delegation_complete", _QUOTE_MID),
], ids=["hidden-wake", "process-notice", "typed-notice"])
def test_a_runtime_row_that_quotes_a_handoff_is_not_one(row):
    original = [_user(REQUEST), dict(row), *_round(1)]
    compressed = [{"role": "assistant", "content": "Earlier work."}, dict(row), *_round(2)]

    assert not ContextCompressor._is_context_summary_message(row)
    assert ContextCompressor._find_inflight_user_task(original)["content"] == REQUEST
    assert _ensure_compressed_has_user_turn(original, compressed) == "inserted"
    assert compressed[0]["content"] == REQUEST


@pytest.mark.parametrize("content", [_HANDOFF, _MERGED_HANDOFF], ids=["summary-leads", "summary-follows"])
def test_an_unmarked_hidden_row_that_opens_as_a_handoff_is_still_one(content):
    # GATE: no-fail-at-base -- the narrower rule must not lose a real hidden handoff.
    assert ContextCompressor._is_context_summary_message(_user(content, display_kind="hidden"))


def test_a_replay_quoted_in_the_kept_row_is_not_the_request():
    row = _user(f"search hit:\n{_QUOTED_TAIL}")
    _compressor()._merge_summary_into_tail_row(row, f"{SUMMARY_PREFIX}\nolder work", "user", True)

    assert not ContextCompressor._has_merged_inflight_replay(row)
    assert ContextCompressor._find_inflight_user_task([_user(REQUEST), row, *_round(1)])["content"] == REQUEST


@pytest.mark.parametrize("leading", [True, False], ids=["summary-leads", "summary-follows"])
@pytest.mark.parametrize("hidden", [False, True], ids=["was-visible", "was-hidden"])
def test_unwrapping_shows_the_kept_row_only_if_it_was_visible_before(leading, hidden):
    row = _user(REQUEST, **({"display_kind": "hidden"} if hidden else {}))
    _compressor()._merge_summary_into_tail_row(row, f"{SUMMARY_PREFIX}\nolder work", "user", leading)
    row["display_kind"] = "hidden"  # an older wrapper typed the whole merged row hidden

    unwrapped = ContextCompressor._strip_context_summary_handoff_message(row)
    live = split_user_originated_turn(row)[1]

    assert unwrapped["content"].strip() == REQUEST
    assert unwrapped.get("display_kind") == ("hidden" if hidden else None)
    assert (live is None) if hidden else (live["content"].strip() == REQUEST)


@pytest.mark.parametrize("body", [OTHER, _QUOTE_MID], ids=["plain", "quoting"])
def test_the_request_merged_into_a_trailing_notice_becomes_the_users(body):
    compressed = [_notice(body=body)]

    assert _ensure_compressed_has_user_turn([_user(REQUEST), _notice(body=body)], compressed) == "merged"
    [row] = compressed
    assert "display_kind" not in row and _is_real_user_message(row)
    assert _restated([_compressor()._reappend_inflight_user_task(
        [{"role": "assistant", "content": _HANDOFF, MARK: True}], row)[-1]]).startswith(REQUEST)


@pytest.mark.parametrize("content", [_HANDOFF, _MERGED_HANDOFF], ids=["summary-leads", "summary-follows"])
def test_the_request_is_never_merged_into_a_real_handoff(content):
    # GATE: no-fail-at-base -- guards the handoff check this change swapped.
    compressed = [_user(content)]

    assert _ensure_compressed_has_user_turn([_user(REQUEST)], compressed) == "inserted"
    assert [row["content"] for row in compressed] == [content, REQUEST]


_JOINS = {
    "alternation-repair": lambda rows: _merge_consecutive_users(rows)[0],
    "micro-compaction": lambda rows: _compressor()._merge_adjacent_user_turns(rows),
}
_EACH_JOIN = pytest.mark.parametrize("join", _JOINS.values(), ids=_JOINS)


@_EACH_JOIN
@pytest.mark.parametrize("follower", [TODO, ""], ids=["todo-snapshot", "blank-echo"])
def test_a_notice_joined_with_runtime_text_stays_typed(join, follower):
    [joined] = join([_notice("async_delegation_complete"), _user(follower)])

    assert joined["display_kind"] == "async_delegation_complete" and not _is_real_user_message(joined)


def _assert_joined_row_is_the_users(join) -> None:
    [joined] = join([_notice(), _user(REQUEST)])

    assert "display_kind" not in joined and _is_real_user_message(joined)


def test_micro_compaction_drops_the_type_when_the_users_message_joins_a_notice():
    _assert_joined_row_is_the_users(_JOINS["micro-compaction"])


def test_alternation_repair_drops_the_type_when_the_users_message_joins_a_notice():
    _assert_joined_row_is_the_users(_JOINS["alternation-repair"])


@_EACH_JOIN
@pytest.mark.parametrize("users_first", [True, False], ids=["users-first", "notice-first"])
def test_a_request_joined_with_a_quoting_notice_stays_whole(join, users_first):
    rows = [_user(REQUEST), _notice("async_delegation_complete", _QUOTE_MID)]
    [joined] = join(rows if users_first else rows[::-1])

    assert not ContextCompressor._is_context_summary_message(joined)
    restated = _restated(_compress([{"role": "system", "content": "sys"}, joined, *_long_run()]))
    assert restated.startswith(joined["content"].partition("\n")[0]) and REQUEST in restated


@_EACH_JOIN
def test_a_real_handoff_joined_behind_the_users_message_is_still_read(join):
    # GATE: no-fail-at-base -- the joined-row rule must not lose a real handoff.
    [joined] = join([_user(REQUEST), _user(_MERGED_HANDOFF)])

    assert ContextCompressor._is_context_summary_message(joined)


@_EACH_JOIN
def test_a_note_the_users_next_message_was_merged_into_counts_as_theirs(join):
    from agent.conversation_compression_scaffolding import is_runtime_turn_row

    [joined] = join([_note_row(), _user(REQUEST)])

    assert not is_user_role_scaffolding(joined) and not is_runtime_turn_row(joined)
    assert _is_real_user_message(joined)
    assert REQUEST in ContextCompressor._latest_user_task_snapshot([joined])


def test_only_a_leading_replay_header_is_stripped():
    stamped = _build_gateway_agent_history(
        [_user(f"{_INFLIGHT_TASK_REPLAY_HEADER}\n{REQUEST}", timestamp=1_000_000.0)], inject_timestamps=True)[0][0]
    quoting = f"{REQUEST}\n\n{_INFLIGHT_TASK_REPLAY_HEADER}\n{OTHER}"

    assert _restated_request_text(stamped["content"]) == REQUEST
    assert _restated_request_text(quoting) == quoting


@pytest.mark.parametrize("tail", [_notice, _note_row], ids=["notice", "lsp-note"])
def test_the_todo_snapshot_joins_a_runtime_turn_and_no_placeholder_is_added(tail):
    # GATE: no-fail-at-base -- the narrower real-user rule must not change this.
    store = SimpleNamespace(format_for_injection=lambda: TODO, has_items=lambda: True)
    compressed = [{"role": "assistant", "content": "Earlier work."}, tail()]

    _fold_todo_snapshot(SimpleNamespace(_todo_store=store), compressed)

    assert len(compressed) == 2 and TODO in compressed[-1]["content"]
    assert _ensure_compressed_has_user_turn([tail()], compressed) == "already_present"
    assert len(compressed) == 2


def test_a_hidden_handoff_is_not_a_runtime_turn():
    # GATE: no-fail-at-base -- the new runtime-turn rule must not take a handoff.
    compressed = [_user(_HANDOFF, display_kind="hidden")]

    assert _ensure_compressed_has_user_turn([], compressed) == "placeholder_appended"


def test_the_reply_goes_in_front_of_a_notice_tail():
    # GATE: no-fail-at-base -- the narrower real-user rule must not move the reply.
    notice = _notice()
    compressed = [_user(_HANDOFF, **{MARK: True}), _user(f"{notice['content']}\n\n{TODO}", display_kind="process_complete")]

    assert _reply_insertion_index([notice], compressed) == 1


def _done_then_handoff() -> list[dict]:
    return [{"role": "assistant", "content": "done", "finish_reason": "stop"}, _user(_HANDOFF, **{MARK: True})]


def test_the_restored_turn_row_keeps_its_type_and_is_not_skipped_twice():
    messages = _done_then_handoff()

    for _ in range(2):
        assert _should_skip_model_call_for_reference_handoff(messages, OTHER, "process_complete") is False
    assert [m.get("display_kind") for m in messages[2:]] == ["process_complete"]


def _after_tools(agent) -> list[dict]:
    return compress_after_tool_results(
        agent, messages=[_user(OTHER)], system_message="sys", user_message=OTHER, active_system_prompt="sys",
        conversation_history=[], compression_attempts=0, max_compression_attempts=1, effective_task_id="t",
        final_response="", turn_exit_reason=None, current_turn_user_idx=0).messages


def _preflight(agent) -> list[dict]:
    verdict = SimpleNamespace(
        messages=[_user(OTHER), _user(OTHER)], compression_attempts=0, api_call_count=1, final_response="",
        conversation_history=[], active_system_prompt="sys", pending_moa_prepared_request=None,
        _preflight_compression_blocked=False)
    return run_preflight_compression(
        agent, verdict, compressor=agent.context_compressor, request_pressure_tokens=100,
        provider_overflow_preflight=False, defer_preflight=lambda _tokens: False, moa_prepared_request=None,
        system_message="sys", user_message=OTHER, max_compression_attempts=1, effective_task_id="t").messages


def _restart(agent) -> list[dict]:
    messages = _done_then_handoff()
    apply_retry_restarts(
        agent, _retry=SimpleNamespace(restart_with_redirected_messages=False, restart_with_compressed_messages=True),
        response=None, interrupted=False, messages=messages, conversation_history=[], user_message=OTHER,
        api_kwargs={}, current_turn_user_idx=0, final_response="", retry_count=0, max_retries=3,
        api_call_count=1, restart_count=0, length_continue_retries=0, _preflight_compression_blocked=False,
        _turn_exit_reason=None)
    return messages


@pytest.mark.parametrize("seam", [_after_tools, _preflight, _restart])
def test_each_compaction_seam_restores_the_row_as_the_turn_typed_it(seam, monkeypatch):
    compressor = SimpleNamespace(last_prompt_tokens=100, threshold_tokens=50, should_compress=lambda _t: True)
    agent = SimpleNamespace(
        context_compressor=compressor, compression_enabled=True, model="test", tools=None,
        _persist_user_display_kind="process_complete", _persist_user_message_idx=0,
        _compress_context=lambda *_a, **_k: (_done_then_handoff(), "sys"),
        _clear_context_overflow_warn=lambda: None, _safe_print=lambda *_a: None, _emit_status=lambda *_a: None,
        iteration_budget=SimpleNamespace(refund=lambda: None))
    monkeypatch.setattr("agent.turn_preflight.conversation_history_after_compression", lambda *_a: [])
    monkeypatch.setattr("agent.turn_preflight.ensure_compression_feasibility_checked", lambda *_a: None)
    monkeypatch.setattr("agent.conversation_loop._maybe_grow_local_window", lambda *_a: None)

    restored = seam(agent)[-1]

    assert restored["content"] == OTHER and restored["display_kind"] == "process_complete"


def test_the_turn_prologue_records_how_the_turn_row_is_typed(agent_db):
    agent, _db, _sid = agent_db

    _prologue._build(agent, persist_user_display_kind="process_complete")

    assert agent._persist_user_display_kind == "process_complete"


def test_the_kanban_stop_nudge_is_not_the_users_words(monkeypatch):
    monkeypatch.setattr("agent.kanban_stop.kanban_stop_nudge_enabled", lambda: True)
    monkeypatch.setattr("agent.turn_stop_gates._verify_on_stop_nudge", lambda _agent: None)
    agent = SimpleNamespace(
        _lsp_turn_end_notes=99, _interim_content_was_streamed=lambda _t: False,
        _emit_diagnostic_status=lambda *_a: None)
    messages: list[dict] = []

    apply_stop_gates(agent, {"role": "assistant", "content": "done"}, final_response="done", messages=messages,
                     conversation_history=[], pending_verification_response=None,
                     pending_verification_response_previewed=False)

    assert messages[-1]["role"] == "user" and not _is_real_user_message(messages[-1])


def test_compress_that_changes_nothing_on_a_compacted_session_reports_no_change(tmp_path, monkeypatch):
    # GATE: no-fail-at-base -- loads now carry the old mark; /compress must not count it.
    db = SessionDB(tmp_path / "state.db")
    db.create_session("s", source="cli")
    db.append_message("s", "user", _HANDOFF, _compressed_summary=True)
    db.append_message("s", "assistant", "Done.")
    policy = SimpleNamespace(config=lambda _authority: {}, safe_mode=True)
    monkeypatch.setattr("gateway.session_policy.restore_policy", lambda _receipt: policy)
    monkeypatch.setattr("gateway.session_policy.policy_scope", lambda *_a, **_k: nullcontext())
    monkeypatch.setattr("gateway.session_mutation_compress._plugin_engine", lambda *_a: None)
    runner = SimpleNamespace(_resolve_session_agent_runtime=lambda **_k: ("test/model", {}))
    authority = SimpleNamespace(db=db, runner=runner)
    prepared = {"snapshot": {"target": "s", "receipt": {"policy": {}}}}

    with patch("agent.context_compressor.get_model_context_length", return_value=100_000):
        result = asyncio.run(prepare_compress(authority, SimpleNamespace(source="cli", route="r"), {}, prepared))

    assert result["status"] == "noop"
    db.close()


def test_every_load_carries_the_mark_and_no_provider_sees_it(agent_db):
    from agent.transports.anthropic import AnthropicTransport
    from agent.transports.bedrock import BedrockTransport
    from agent.transports.chat_completions import ChatCompletionsTransport
    from agent.transports.codex import ResponsesApiTransport

    agent, db, sid = agent_db
    db.append_message(sid, "user", REQUEST)
    db.append_message(sid, "assistant", _MERGED_HANDOFF, _compressed_summary=True)
    db.append_message(sid, "user", "and then?")

    loads = [db.get_messages_as_conversation(sid), db.get_messages_as_conversation(sid, repair_alternation=True),
             *db.get_resume_conversations(sid)]
    for load in loads:
        assert [bool(m.get(MARK)) for m in load] == [False, True, False]
    agent._current_turn_timestamp = 1_000_000.0
    sent, _system = build_api_messages(
        agent, loads[0], current_turn_user_idx=2, ext_prefetch_cache="", plugin_user_context="",
        moa_config=None, active_system_prompt="SYSTEM")
    for transport in (ChatCompletionsTransport, AnthropicTransport, BedrockTransport, ResponsesApiTransport):
        assert MARK not in json.dumps(transport().convert_messages(sent), default=str), transport.__name__


# --- an older, finished request never comes back ---------------------------------------------

OLD_REQUEST = "please water the tin fern"
_PAST = f"{SUMMARY_PREFIX}\nolder work"


def _session_with_a_finished_request(*rows) -> list[dict]:
    return [
        {"role": "system", "content": "sys"}, _user(OLD_REQUEST), {"role": "assistant", "content": "Done."},
        *_long_run()[:20], _user(REQUEST), *_long_run(40), *rows,
    ]


def _compressor_at(first: int, last: int, tail: int) -> ContextCompressor:
    with patch("agent.context_compressor.get_model_context_length", return_value=100_000):
        compressor = ContextCompressor(model="test", quiet_mode=True, protect_first_n=first, protect_last_n=last)
    compressor.tail_token_budget = tail
    return compressor


def _compacted(history: list[dict], compressor: ContextCompressor) -> list[dict]:
    compressed = _compress([dict(row) for row in history], compressor)
    _ensure_compressed_has_user_turn(history, compressed)
    return compressed


def _active(messages: list[dict]) -> str:
    """The request the next compaction takes as unfinished."""
    task = ContextCompressor._find_inflight_user_task(messages)
    return ContextCompressor._merged_inflight_replay_text(task) or _restated_request_text(task["content"])


def _repaired(rows: list[dict], load: bool, tmp_path) -> list[dict]:
    """*rows* through the alternation repair: on the live list, or as a saved session is loaded."""
    if not load:
        live = [{k: v for k, v in row.items() if k != "_db_persisted"} for row in rows]
        repair_message_sequence(None, live)
        return live
    db = SessionDB(tmp_path / "state.db")
    db.create_session("s", source="cli")
    db.replace_messages("s", rows)
    loaded = db.get_messages_as_conversation("s", repair_alternation=True)
    db.close()
    return loaded


@pytest.mark.parametrize("load", [False, True], ids=["repaired-in-place", "repaired-on-load"])
@pytest.mark.parametrize("row", [_notice, _note_row], ids=["notice", "lsp-note"])
def test_the_alternation_repair_keeps_the_handoff_it_joins_behind_a_reply(row, load, tmp_path):
    compressor = _compressor_at(2, 2, 100)
    compressed = _compacted(_session_with_a_finished_request(row(), *_round(99)), compressor)

    repaired = _repaired(compressed, load, tmp_path)

    [handoff] = [m for m in repaired if ContextCompressor._is_context_summary_message(m)]
    assert "Done." in handoff["content"]  # the repair did join the reply and the handoff
    assert _active(repaired) == REQUEST
    assert _active(_compacted([*repaired, *_long_run(300)], compressor)) == REQUEST


def test_two_compactions_with_the_note_keep_the_live_request():
    compressor = _compressor_at(1, 1, 2000)
    first = _compacted(_session_with_a_finished_request(_note_row()), compressor)

    assert _active(first) == REQUEST
    assert _active(_compacted([*first, *_long_run(300)], compressor)) == REQUEST


@pytest.mark.parametrize("body", [
    f"Here is the example:\n{_BLOCK}", f"The marker is {_SUMMARY_END_MARKER} ok",
], ids=["quoted-block", "bare-end-marker"])
def test_a_reply_that_quotes_an_end_marker_does_not_stop_the_restatement(body):
    compressor = _compressor_at(2, 1, 50)
    reply = _round(900)
    reply[0]["content"] = body

    first = _compacted(_session_with_a_finished_request(*reply, _notice()), compressor)

    merged = body.replace(_MERGED_SUMMARY_DELIMITER, "[quoted: end of prior context]")
    assert any(m.get(MARK) and merged in m["content"] for m in first)  # the summary was merged into the reply
    assert _active(first) == REQUEST
    assert _active(_compacted([*first, *_long_run(300)], compressor)) == REQUEST


def test_the_tail_is_not_anchored_on_the_note():
    messages = [{"role": "system", "content": "sys"}, _user(REQUEST), *_round(0), _note_row(), *_round(1)]

    assert _compressor()._find_last_user_message_idx(messages, 1) == 1
    assert ContextCompressor._real_user_indices_desc(messages, 1) == [1]


def _leading_carrier(kept: dict) -> dict:
    """``kept`` with the summary merged in front of it."""
    row = dict(kept)
    _compressor()._merge_summary_into_tail_row(row, _PAST, "user", True)
    return row


def _restated_onto(carrier: dict) -> dict:
    [row] = _compressor()._reappend_inflight_user_task([carrier], _user(REQUEST))
    return row


@pytest.mark.parametrize("kept", [
    _note_row, _notice, lambda: _user(MAX_ITERATIONS_SUMMARY_REQUEST), lambda: _user(OTHER, display_kind="hidden"),
    lambda: _notice(body=_QUOTE_MID), lambda: _user(f"[IMPORTANT: Background process 1 finished]\n{_QUOTE_MID}"),
], ids=["lsp-note", "typed-notice", "runtime-nudge", "hidden-before-the-merge", "typed-notice-quoting",
        "process-notice-quoting"])
def test_runtime_text_behind_the_marker_does_not_stop_the_restatement(kept):
    text = kept()["content"]

    row = _restated_onto(_leading_carrier(kept()))

    assert ContextCompressor._merged_inflight_replay_text(row) == REQUEST
    moved = text.strip().replace(_MERGED_SUMMARY_DELIMITER, "[quoted: end of prior context]")
    assert moved in row["content"] and row["role"] == "user"
    unwrapped = ContextCompressor._strip_context_summary_handoff_message(row)
    assert unwrapped["content"] == moved and unwrapped.get("display_kind") == kept().get("display_kind")


def test_parts_behind_the_marker_are_kept_when_the_request_follows_them():
    picture = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    note = {"role": "user", "content": [{"type": "text", "text": _note()}, picture]}

    row = _restated_onto(_leading_carrier(note))

    assert picture in row["content"]
    assert ContextCompressor._merged_inflight_replay_text(row) == REQUEST
    assert ContextCompressor._strip_summary_prefix(_content_text_for_contains(row["content"])) == "older work"


def _hidden_by_the_summary() -> dict:
    return {**_leading_carrier(_user(OTHER)), "display_kind": "hidden"}


@pytest.mark.parametrize("carrier", [
    lambda: _leading_carrier(_user(OTHER)), lambda: _leading_carrier(_user(f"what is this?\n{_BLOCK}")),
    _hidden_by_the_summary,
], ids=["their-message", "their-pasted-block", "typed-hidden-with-the-summary"])
def test_the_users_own_message_behind_the_marker_is_left_as_the_request(carrier):
    # GATE: no-fail-at-base -- the layout that already holds their message must stay untouched.
    before = carrier()

    assert _restated_onto(dict(before))["content"] == before["content"]


def test_a_marker_quoted_in_the_prior_context_does_not_stop_the_restatement():
    row = _user(f"the marker is {_SUMMARY_END_MARKER} ok")
    _compressor()._merge_summary_into_tail_row(row, _PAST, "user", False)

    assert ContextCompressor._merged_inflight_replay_text(_restated_onto(row)) == REQUEST


def _standalone_handoff() -> dict:
    return {"role": "assistant", "content": f"{_PAST}\n\n{_SUMMARY_END_MARKER}", MARK: True, HAS_TURN: True}


def _merged_handoff(content="Working.") -> dict:
    row = {"role": "assistant", "content": content}
    _compressor()._merge_summary_into_tail_row(row, _PAST, "assistant", False)
    row[HAS_TURN] = True
    return row


def _holding_the_request(row: dict) -> dict:
    row["content"] = _append_text_to_content(row["content"], f"\n\n{_INFLIGHT_TASK_REPLAY_HEADER}\n{REQUEST}")
    return row


_HANDOFF_SHAPES = {
    "summary-leads": _standalone_handoff,
    "summary-follows": _merged_handoff,
    "parts": lambda: _merged_handoff([{"type": "text", "text": "Working."}]),
}


@pytest.mark.parametrize("reply_first", [True, False], ids=["reply-first", "handoff-first"])
@pytest.mark.parametrize("shape", _HANDOFF_SHAPES.values(), ids=_HANDOFF_SHAPES)
def test_a_reply_joined_with_a_handoff_leaves_it_one(shape, reply_first):
    rows = [{"role": "assistant", "content": _QUOTE_MID}, _holding_the_request(shape())]

    [joined] = _merge_consecutive_assistants(rows if reply_first else rows[::-1])[0]

    text = _content_text_for_contains(joined["content"])
    assert joined[MARK] and joined[HAS_TURN] is True
    assert ContextCompressor._merged_inflight_replay_text(joined) == REQUEST
    assert ContextCompressor._strip_summary_prefix(text) == "older work"  # not the summary the reply quotes
    assert "Here is the format example you asked for:" in text
    assert ("Working." in text) == (shape is not _standalone_handoff)


def _assert_join_plants_no_request(rows: list[dict]) -> None:
    [joined] = _merge_consecutive_assistants(rows)[0]

    assert ContextCompressor._is_context_summary_message(joined)
    assert not ContextCompressor._has_merged_inflight_replay(joined)


def test_a_reply_joined_behind_a_handoff_cannot_plant_a_request_on_it():
    _assert_join_plants_no_request([_merged_handoff(), {"role": "assistant", "content": _QUOTED_TAIL}])


def test_a_reply_joined_ahead_of_a_handoff_cannot_plant_a_request_on_it():
    # GATE: no-fail-at-base -- the last marker was already the handoff's own; the joined row must stay one.
    _assert_join_plants_no_request([{"role": "assistant", "content": _QUOTED_TAIL}, _merged_handoff()])


def test_a_reply_with_parts_is_kept_beside_a_handoff_with_text():
    picture = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    rows = [_holding_the_request(_standalone_handoff()), {"role": "assistant", "content": [picture]}]

    [joined] = _merge_consecutive_assistants(rows)[0]

    assert picture in joined["content"]
    assert ContextCompressor._merged_inflight_replay_text(joined) == REQUEST


@pytest.mark.parametrize("shape", _HANDOFF_SHAPES.values(), ids=_HANDOFF_SHAPES)
def test_a_tool_call_joined_ahead_of_a_handoff_leaves_it_one(shape):
    call = _round(1)[0]
    call["content"] = None
    handoff = _holding_the_request(shape())

    [joined] = _merge_consecutive_assistants([call, dict(handoff)])[0]

    assert joined["content"] == handoff["content"] and joined["tool_calls"] == call["tool_calls"]
    assert ContextCompressor._merged_inflight_replay_text(joined) == REQUEST


def test_the_request_survives_a_join_of_two_handoffs():
    rows = [_holding_the_request(_standalone_handoff()), _standalone_handoff()]

    [joined] = _merge_consecutive_assistants(rows)[0]

    assert ContextCompressor._merged_inflight_replay_text(joined) == REQUEST


def test_a_join_quotes_the_end_marker_in_the_request_it_restates():
    # A session saved with the marker unquoted in a restated request, behind a handoff whose summary leads.
    row = _standalone_handoff()
    row["content"] += f"\n\n{_INFLIGHT_TASK_REPLAY_HEADER}\n{REQUEST}\n{_QUOTED_TAIL}"

    [joined] = _merge_consecutive_assistants([row, {"role": "assistant", "content": "Noted."}])[0]

    assert REQUEST in ContextCompressor._merged_inflight_replay_text(joined)


def test_a_restated_request_never_stands_in_for_the_summary():
    page = f"page text\n{_MERGED_SUMMARY_DELIMITER}\n\n{OTHER}"
    [joined] = _repaired([_user(REQUEST), _notice("async_delegation_complete", page)], False, None)
    carrier = _user(f"{_PAST}\n\n{_SUMMARY_END_MARKER}", **{MARK: True})

    [row] = _compressor()._reappend_inflight_user_task([carrier], joined)

    assert ContextCompressor._find_context_summaries([row], 0, 1) == [(0, "older work")]
    assert REQUEST in ContextCompressor._merged_inflight_replay_text(row)


@pytest.mark.parametrize("ahead", [_notice, lambda: _user(REQUEST)], ids=["notice", "their-message"])
def test_the_alternation_repair_never_folds_a_marked_handoff_into_a_user_row(ahead):
    rows = [ahead(), _user(_MERGED_HANDOFF, **{MARK: True})]

    joined = _merge_consecutive_users(rows)[0]

    assert len(joined) == 2 and ContextCompressor._is_context_summary_message(joined[-1])


# --- a row that holds the person's words counts as theirs ------------------------------------

# Runtime rows that got no reply, as they stand in front of the next message.
_UNANSWERED = {
    "completion-notice": lambda body: [_notice(body=body)],
    "watch-match-untyped": lambda body: [_user(_notice_text("watch_match", body))],
    "todo-snapshot": lambda body: [_todo_row(body)],
    "todo-then-notice": lambda body: [_todo_row(), _notice(body=body)],
}


@pytest.mark.parametrize("load", [False, True], ids=["repaired-in-place", "repaired-on-load"])
@pytest.mark.parametrize("body", [OTHER, _QUOTE_MID], ids=["plain", "quoting"])
@pytest.mark.parametrize("ahead", _UNANSWERED.values(), ids=_UNANSWERED)
def test_the_request_behind_an_unanswered_runtime_row_stays_active(ahead, body, load, tmp_path):
    history = [
        {"role": "system", "content": "sys"}, _user(OLD_REQUEST), {"role": "assistant", "content": "Done."},
        *ahead(body), _user(REQUEST), *_long_run(),
    ]
    repaired = _repaired(history, load, tmp_path)
    [joined] = [m for m in repaired if m["role"] == "user" and REQUEST in m["content"]]
    assert joined["content"] != REQUEST  # the repair did join them
    compressor = _compressor_at(1, 1, 2000)

    first = _compacted(repaired, compressor)

    assert _active(first).endswith(REQUEST)
    assert _active(_compacted([*first, *_long_run(300)], compressor)).endswith(REQUEST)


@_EACH_JOIN
@pytest.mark.parametrize("ahead", _UNANSWERED.values(), ids=_UNANSWERED)
def test_every_reader_takes_the_joined_row_as_the_users(join, ahead):
    rows = [*ahead(OTHER), _user(REQUEST)]
    while len(rows) > 1:
        rows = join(rows)
    [joined] = rows

    assert not has_scaffolding_flag(joined) and not is_user_role_scaffolding(joined)
    assert _is_real_user_message(joined) and not ContextCompressor._is_synthetic_compression_user_turn(joined)
    for quoted in (_build_verbatim_user_section([joined]), ContextCompressor._latest_user_task_snapshot([joined])):
        assert REQUEST in quoted
    assert ContextCompressor._derive_auto_focus_topic([joined])  # it cuts a long row, so only that it is taken


def _assert_a_blank_row_brings_no_words(join, runtime) -> None:
    [joined] = join([_user("  "), runtime()])

    assert not _is_real_user_message(joined)
    assert not ContextCompressor._is_context_summary_message(joined)


@_EACH_JOIN
@pytest.mark.parametrize("runtime", [
    _note_row, lambda: _notice("async_delegation_complete", _QUOTE_MID),
], ids=["lsp-note", "quoting-delegation"])
def test_runtime_text_joined_behind_a_blank_row_is_not_the_users(join, runtime):
    _assert_a_blank_row_brings_no_words(join, runtime)


@_EACH_JOIN
@pytest.mark.parametrize("runtime", [
    _notice, lambda: _user(_notice_text("watch_match", OTHER)), _todo_row,
], ids=["completion-notice", "watch-match-untyped", "todo-snapshot"])
def test_known_runtime_text_behind_a_blank_row_stays_runtime(join, runtime):
    # GATE: no-fail-at-base -- known by its opening words or flag; a mark on the blank join would undo that.
    _assert_a_blank_row_brings_no_words(join, runtime)


@_EACH_JOIN
@pytest.mark.parametrize("users_first", [True, False], ids=["users-first", "notice-first"])
def test_an_earlier_join_folded_into_another_message_keeps_its_mark(join, users_first):
    rows = [_user(REQUEST), _notice("async_delegation_complete", _QUOTE_MID)]
    [earlier] = join(rows if users_first else rows[::-1])

    [joined] = join([_user("and then the copper one"), earlier])

    assert not ContextCompressor._is_context_summary_message(joined)
    assert _is_real_user_message(joined)


def test_a_flag_stamped_after_the_join_still_makes_the_row_runtime():
    # GATE: no-fail-at-base -- the mark must not outrank a flag a later step puts on the row.
    row = {**_todo_row(), "display_metadata": {"holds_owner_text": True}}

    assert is_user_role_scaffolding(row) and ContextCompressor._is_synthetic_compression_user_turn(row)


def test_the_todo_refresh_leaves_no_blank_row_behind_a_join():
    # GATE: no-fail-at-base -- the join drops the snapshot's flag; the refresh must still remove the emptied row.
    history = [_user(OLD_REQUEST), {"role": "assistant", "content": "Done."}, _todo_row(), _user(REQUEST), *_round(1)]
    repair_message_sequence(None, history)
    store = SimpleNamespace(format_for_injection=lambda: TODO, has_items=lambda: True)
    agent = SimpleNamespace(_todo_store=store, _repair_message_sequence=lambda rows: repair_message_sequence(None, rows))

    _fold_todo_snapshot(agent, history)

    assert all(m["content"].strip() for m in history if m["role"] == "user")
