"""`ContextCompressor._dedupe_tool_results`: the dedup key must not be an aimable truncated
digest (security). Tool output is attacker-reachable (a fetched page, an MCP reply, a
command's stdout) and this key decides whether a result is silently dropped from the
model's context — see agent/context_compressor.py's fix of a truncated-MD5 dedup key."""

import hashlib

from agent.context_compressor import ContextCompressor, _PRUNE_MIN_CHARS


def _tool_msg(content: str, call_id: str) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def test_identical_content_is_still_deduped():
    """Existing behaviour must survive: a verbatim repeat of a more recent result is pruned."""
    content = "y" * (_PRUNE_MIN_CHARS + 50)
    messages = [_tool_msg(content, "call_1"), _tool_msg(content, "call_2")]
    pruned = ContextCompressor._dedupe_tool_results(messages)
    assert pruned == 1
    assert messages[0]["content"] == "[Duplicate tool output — same content as a more recent call]"
    assert messages[1]["content"] == content


def test_different_content_is_never_deduped():
    a = "a" * (_PRUNE_MIN_CHARS + 50)
    b = "b" * (_PRUNE_MIN_CHARS + 50)
    messages = [_tool_msg(a, "call_1"), _tool_msg(b, "call_2")]
    pruned = ContextCompressor._dedupe_tool_results(messages)
    assert pruned == 0
    assert messages[0]["content"] == a
    assert messages[1]["content"] == b


# A genuine, brute-forced 48-bit MD5 collision — not a stub: two distinct 200-char strings
# whose hashlib.md5(...).hexdigest()[:12] is identical (found by a birthday-bound search over
# ~45M candidates with numpy, offline), while their SHA-256 digests differ completely. Verified
# fresh below so a future edit to either literal cannot silently invalidate the proof.
_MD5_12_COLLISION_A = ("TOOLRESULTCONTENT-00000000000009208817-" + "X" * 200)[:200]
_MD5_12_COLLISION_B = ("TOOLRESULTCONTENT-00000000000020055247-" + "X" * 200)[:200]


def test_collision_pair_is_genuine():
    a, b = _MD5_12_COLLISION_A, _MD5_12_COLLISION_B
    assert a != b
    assert len(a) == len(b) == 200 >= _PRUNE_MIN_CHARS
    assert hashlib.md5(a.encode()).hexdigest()[:12] == hashlib.md5(b.encode()).hexdigest()[:12]
    assert hashlib.sha256(a.encode()).hexdigest() != hashlib.sha256(b.encode()).hexdigest()


def test_a_crafted_48bit_md5_collision_is_not_treated_as_a_duplicate():
    """The security regression test. Two DIFFERENT tool results that collide under
    ``md5(...).hexdigest()[:12]`` must both survive dedup. Verified red against the pre-fix
    line (``h = hashlib.md5(content...).hexdigest()[:12]``) — the older call is silently
    replaced with the duplicate marker there — and green on the fix (full SHA-256, no
    truncation): reverting the one line and rerunning this test reproduces both colors."""
    a, b = _MD5_12_COLLISION_A, _MD5_12_COLLISION_B
    messages = [_tool_msg(a, "call_1"), _tool_msg(b, "call_2")]
    pruned = ContextCompressor._dedupe_tool_results(messages)
    assert pruned == 0
    assert messages[0]["content"] == a
    assert messages[1]["content"] == b
