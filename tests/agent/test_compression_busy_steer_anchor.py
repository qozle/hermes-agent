"""Regression coverage for busy-steer preservation across compaction (#100053).

A mid-turn follow-up is its own ``role=user`` row right after the newest tool
result (``steer_user_row``). ``_ensure_compressed_has_user_turn`` must treat it
as live user intent — and must pick whichever real user row is LAST in the
original transcript, so an older steer never outranks a newer request.
"""

from agent.context_compressor import (
    COMPRESSION_CONTINUATION_USER_CONTENT,
    SUMMARY_PREFIX,
)
from agent.conversation_compression import _ensure_compressed_has_user_turn
from agent.prompt_builder import steer_user_row
import itertools

REQUEST_A = "Historical request A: audit the auth module."
STEER_B = "Steer B: stop, switch to fixing the login bug instead."
REQUEST_C = "Newer real user request C: now write the release notes."


def _tool_turns(start: int, count: int, *, steer_at: int | None = None) -> list[dict]:
    turns: list[dict] = []
    for idx in range(start, start + count):
        turns.append(
            {
                "role": "assistant",
                "content": "Working.",
                "tool_calls": [
                    {
                        "id": f"call-{idx}",
                        "function": {"name": "terminal", "arguments": "{}"},
                    }
                ],
            }
        )
        turns.append({"role": "tool", "tool_call_id": f"call-{idx}", "content": f"tool output {idx}"})
        if steer_at == idx:
            turns.append(steer_user_row(STEER_B))
    return turns


def _summary_row() -> dict:
    return {"role": "user", "content": f"{SUMMARY_PREFIX}\n\nEarlier work summarized."}


def _assert_alternation(messages: list[dict]) -> None:
    roles = [m.get("role") for m in messages]
    for left, right in itertools.pairwise(roles):
        assert not (left == right == "user"), f"user/user adjacency in {roles}"
        assert not (left == right == "assistant"), f"assistant/assistant adjacency in {roles}"


def _user_rows(messages: list[dict]) -> list[str]:
    return [str(m.get("content")) for m in messages if m.get("role") == "user"]


def _holding(rows: list[str], text: str) -> int:
    return sum(row.count(text) for row in rows)


def test_s1_steer_summarized_away_becomes_anchor_not_historical_request():
    """S1: compaction dropped the steer row; the older request A is already
    consumed. The steer must be restored as the anchor, and A not replayed."""
    original = [{"role": "user", "content": REQUEST_A}] + _tool_turns(0, 6, steer_at=2)
    compressed = [_summary_row(), *_tool_turns(5, 1)]

    outcome = _ensure_compressed_has_user_turn(original, compressed)

    assert outcome == "inserted"
    _assert_alternation(compressed)
    users = _user_rows(compressed)
    assert _holding(users, STEER_B) == 1, users
    assert REQUEST_A not in users, "historical request replayed as new input"
    assert COMPRESSION_CONTINUATION_USER_CONTENT not in users


def test_s2_steer_surviving_in_tail_counts_as_present():
    """S2: the steer row survived into the tail. No anchor may be inserted
    (the intent is already there) and A must not be cloned."""
    original = [{"role": "user", "content": REQUEST_A}] + _tool_turns(0, 6, steer_at=5)
    compressed = [_summary_row(), *_tool_turns(5, 1, steer_at=5)]
    before = [dict(m) for m in compressed]

    outcome = _ensure_compressed_has_user_turn(original, compressed)

    assert outcome == "already_present"
    assert compressed == before, "transcript mutated despite live steer present"
    assert REQUEST_A not in _user_rows(compressed)
    assert _holding(_user_rows(compressed), STEER_B) == 1


def test_s3_newer_real_user_turn_outranks_older_steer():
    """S3: ``[user A, steer B, ..., user C]`` — C is the newest intent.
    A steer-first scan would anchor the consumed steer B and replay it."""
    original = (
        [{"role": "user", "content": REQUEST_A}]
        + _tool_turns(0, 3, steer_at=1)
        + [{"role": "user", "content": REQUEST_C}]
        + _tool_turns(3, 4)
    )
    compressed = [_summary_row(), *_tool_turns(6, 1)]

    outcome = _ensure_compressed_has_user_turn(original, compressed)

    assert outcome == "inserted"
    _assert_alternation(compressed)
    users = _user_rows(compressed)
    assert REQUEST_C in users, users
    assert _holding(users, STEER_B) == 0, "older consumed steer replayed over newer user turn"
    assert REQUEST_A not in users


def test_newer_steer_outranks_older_real_user_turn():
    """Mirror of S3: ``[user A, ..., steer B]`` — the steer is newest."""
    original = [{"role": "user", "content": REQUEST_A}] + _tool_turns(0, 4, steer_at=3)
    compressed = [_summary_row(), *_tool_turns(4, 1)]

    outcome = _ensure_compressed_has_user_turn(original, compressed)

    assert outcome == "inserted"
    _assert_alternation(compressed)
    users = _user_rows(compressed)
    assert _holding(users, STEER_B) == 1
    assert REQUEST_A not in users
