"""A poll's (``clarify``) answers survive every pass that rewrites an old tool row. Answers are made up."""

import json

import pytest

from agent.compression_marker import _COMPRESSION_MARKER_PREFIX, ELISION_MARKER_MAX_LEN
from agent.context_compressor import ContextCompressor, salvage_grown_transcript
from agent.context_compressor_tail import demote_stale_tail_tools

_PREFIX = "[clarify] user responded: "
# Three questions, the third a multi-select of three picks: 388 characters once joined.
_FIRST = "Move the nightly export to early morning so it never overlaps the backup, and keep the old file name (Recommended by me)"
_SECOND = "Yes, but only for the two teams that asked. Everyone else stays on the weekly digest until we have seen a full month of the totals"
_PICKS = ["Send a test message first", "Write the change in the log", "Tell me if anything fails, straight away"]
_MEASURED = [_FIRST, _SECOND, *_PICKS]


@pytest.fixture()
def compressor():
    return ContextCompressor(model="test/model", config_context_length=100000, quiet_mode=True)


def _poll(*answers, question="Which one?") -> str:
    responses = [{"question": question, "status": "answered", "user_response": answer} for answer in answers]
    return json.dumps({"responses": responses, "outcome": "submitted"})


def _summary(answers) -> str:
    return _PREFIX + json.dumps(answers)


def _history(*calls):
    """A transcript holding one tool round per ``(tool_name, result)`` pair, then a recent exchange."""
    messages = [{"role": "user", "content": "start"}]
    for number, (tool, result) in enumerate(calls):
        call = {"id": f"call-{number}", "type": "function", "function": {"name": tool, "arguments": "{}"}}
        messages += [{"role": "assistant", "content": "", "tool_calls": [call]},
                     {"role": "tool", "tool_call_id": call["id"], "content": result}]
    return messages + [{"role": "user", "content": "recent request"}, {"role": "assistant", "content": "recent reply"}]


def _rows(messages):
    return [message["content"] for message in messages if message.get("role") == "tool"]


def _prune(compressor, messages):
    return compressor._prune_old_tool_results(messages, protect_tail_count=2)[0]


def _heads(row):
    return [answer.split(_COMPRESSION_MARKER_PREFIX)[0] for answer in json.loads(row[len(_PREFIX):])]


def test_measured_poll_is_whole_after_two_prune_passes(compressor):
    assert len(_summary(_MEASURED)) == 388
    once = _prune(compressor, _history(("clarify", _poll(_FIRST, _SECOND, _PICKS))))
    twice = _prune(compressor, once)
    assert _rows(once) == _rows(twice) == [_summary(_MEASURED)]


def test_two_thousand_answer_characters_are_still_whole(compressor):
    answers = ["a" * 1999, "b"]
    once = _prune(compressor, _history(("clarify", _poll(*answers))))
    assert _rows(_prune(compressor, once)) == [_summary(answers)]


def test_over_the_limit_every_answer_appears_in_order_with_an_equal_share(compressor):
    answers = [f"answer {n} begins here " + str(n) * 1500 for n in range(5)]
    once = _prune(compressor, _history(("clarify", _poll(answers[0], answers[1], answers[2:]))))
    assert _rows(_prune(compressor, once)) == _rows(once)
    heads = _heads(_rows(once)[0])
    assert [answer.startswith(head) for answer, head in zip(answers, heads, strict=True)] == [True] * 5
    share = 2000 // 5
    assert len({len(head) for head in heads}) == 1
    assert share <= len(heads[0]) <= share + ELISION_MARKER_MAX_LEN


def test_no_answer_is_dropped_when_the_share_is_smaller_than_the_cut_marker(compressor):
    picks = [[f"pick {q}-{n} starts here " + "x" * 300 for n in range(4)] for q in range(5)]
    row = _rows(_prune(compressor, _history(("clarify", _poll(*picks)))))[0]
    heads = _heads(row)
    assert [head.startswith(f"pick {n // 4}-{n % 4} starts here ") for n, head in enumerate(heads)] == [True] * 20


def test_two_polls_with_the_same_answers_are_not_folded_into_one_on_a_later_pass(compressor):
    calls = [("clarify", _poll(*_MEASURED, question=q)) for q in ("First time?", "Second time?")]
    once = _prune(compressor, _history(*calls))
    assert _rows(_prune(compressor, once)) == [_summary(_MEASURED)] * 2


@pytest.mark.parametrize("already_summarised", [False, True])
def test_stale_tail_demotion_keeps_the_answers(already_summarised):
    answers = [f"choice {n} " + "y" * 450 for n in range(4)]
    result = _summary(answers) if already_summarised else _poll(*answers)
    messages = _history(("clarify", result), ("terminal", "z" * 2000), *[("terminal", "ok")] * 6)
    demoted, count = demote_stale_tail_tools(messages, 0, "session-1")
    assert _rows(demoted)[0] == _summary(answers)
    assert _rows(demoted)[1].startswith("[tool output demoted at compaction")
    assert count == (1 if already_summarised else 2)


def test_grown_transcript_salvage_keeps_the_answers():
    other = [f"other answer {n} " + "w" * 100 for n in range(3)]
    messages = _history(("clarify", _summary(_MEASURED)), ("clarify", _poll(*other)), ("terminal", "z" * 2000),
                        ("terminal", "ok"), ("terminal", "ok"))
    salvaged = salvage_grown_transcript(messages, messages, budget=10**9)
    assert _rows(salvaged) == [
        _summary(_MEASURED), _summary(other), "[Old tool output cleared to save context space]", "ok", "ok"]


@pytest.mark.parametrize("already_summarised", [False, True])
def test_fallback_summary_lists_the_answers(compressor, already_summarised):
    """The handoff written when the summariser call fails. Later rounds push the poll out of its "Last Dropped
    Turns", so only the "Completed Actions" line can carry it."""
    result = _summary(_MEASURED) if already_summarised else _poll(_FIRST, _SECOND, _PICKS, question="q" * 700)
    handoff = compressor._build_static_fallback_summary(_history(("clarify", result), *[("terminal", "ok")] * 9))
    assert _summary(_MEASURED) in handoff


def _made_up_key(lines: int) -> str:
    """A made-up private key block. BEGIN and END are built from pieces so secret scanners stay quiet."""
    label, dashes = "PRIVATE " + "KEY", "-" * 5
    body = [f"MadeUpKeyLine{n:03d}" + "Qz" * 24 for n in range(lines)]
    return "\n".join([f"{dashes}BEGIN {label}{dashes}", *body, f"{dashes}END {label}{dashes}"])


@pytest.mark.parametrize("answers", [
    pytest.param([_made_up_key(40)], id="one-answer-over-the-limit"),
    pytest.param([_made_up_key(20), "o" * 1500], id="shorter-key-cut-to-its-share"),
])
def test_a_private_key_in_an_answer_is_redacted_before_it_is_cut(compressor, answers):
    """The redactor knows a key by its BEGIN and END lines, so a cut made first would leave the rest readable."""
    assert sum(map(len, answers)) > 2000
    raw = _history(("clarify", _poll(*answers)), ("terminal", "z" * 2000), *[("terminal", "ok")] * 8)
    pruned = _prune(compressor, raw)
    outputs = {
        "pruned row": _rows(pruned)[0],
        "salvaged row": _rows(salvage_grown_transcript(raw, raw, budget=10**9))[0],
        "demoted row": _rows(demote_stale_tail_tools(raw, 0, "session-1")[0])[0],
        "fallback summary of the raw row": compressor._build_static_fallback_summary(raw),
        "fallback summary of the pruned row": compressor._build_static_fallback_summary(pruned),
        "summariser input": compressor._serialize_for_summary(pruned),
    }
    assert [name for name, text in outputs.items() if "MadeUpKeyLine" in text] == []
    assert [name for name, text in outputs.items() if "REDACTED PRIVATE KEY" not in text] == []


def test_another_tool_whose_output_starts_like_a_summary_is_still_cut(compressor):
    """GATE: no-fail-at-base -- deliberate control: another tool's output is cut as before."""
    forged = _PREFIX + "v" * 3000
    messages = _history(("terminal", forged), ("terminal", "ok"), ("terminal", "ok"))
    assert _rows(_prune(compressor, messages))[0].startswith("[terminal] ran")
    cleared = salvage_grown_transcript(messages, messages, budget=10**9)
    assert _rows(cleared)[0] == "[Old tool output cleared to save context space]"
