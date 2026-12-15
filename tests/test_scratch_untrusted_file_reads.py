"""F1460/F1461: every untrusted-input file this module's prune pass reads out of the scratch
tree it is walking — the downtime ledger, the stuck-entry state file, and a ``.git``
worktree-pointer file found inside an entry — must never block on a FIFO and must never read
past a declared byte cap to find out the file is too big. See hermes_constants_scratch.py's
module comment above ``DOWNTIME_LEDGER_NAME`` for the threat model: anything that can write an
entry into the pruned tree can plant any of these.
"""
from __future__ import annotations

import json
import logging
import os
import stat
import sys
import threading
import time

import pytest

import agent.sentinel_io as sio
import hermes_constants_scratch as rules
import hermes_constants_scratch_stuck as stuck
from hermes_constants import get_scratch_dir

# Byte caps both readers enforce since this PR. A baseline run against the pre-fix commit
# (which lacks these two module attributes) must still reach the code under test and fail on
# its actual behaviour, never on a missing attribute -- so any test that needs "a cap-sized
# payload" to build its fixture uses these literals (equal to the real constants) instead of
# referencing ``rules._DOWNTIME_LEDGER_MAX_BYTES`` / ``stuck._STUCK_STATE_MAX_BYTES`` directly.
_LEDGER_CAP = getattr(rules, "_DOWNTIME_LEDGER_MAX_BYTES", 512 * 1024)
_STUCK_CAP = getattr(stuck, "_STUCK_STATE_MAX_BYTES", 512 * 1024)


def _run_with_deadline(fn, *, timeout=5.0):
    """Run *fn* on a background thread with a hard join deadline; returns (finished, result,
    error). A regression that blocks fails the assertion fast instead of hanging the test."""
    outcome: dict = {}

    def _call():
        try:
            outcome["result"] = fn()
        except BaseException as exc:  # noqa: BLE001 - surfaced to the assertion, not swallowed
            outcome["error"] = exc

    thread = threading.Thread(target=_call, daemon=True)
    thread.start()
    thread.join(timeout=timeout)
    return (not thread.is_alive()), outcome.get("result"), outcome.get("error")


def _idle_entry(scratch, name):
    entry = scratch / name
    entry.mkdir(parents=True)
    (entry / "f").write_text("x", encoding="utf-8")
    ancient = time.time() - 30 * 3600
    for p in (entry / "f", entry):
        os.utime(p, (ancient, ancient))
    return entry


# ── downtime ledger ─────────────────────────────────────────────────────────────────────────


@pytest.mark.platforms("posix")
def test_downtime_ledger_fifo_does_not_block(tmp_path):
    """F1460: a FIFO at the ledger path must never hang ``_read_downtime_ledger`` — measured
    still blocked at a 10 s outer alarm on the pre-fix code, on both the merged head and dev."""
    os.mkfifo(tmp_path / rules.DOWNTIME_LEDGER_NAME)
    finished, data, error = _run_with_deadline(lambda: rules._read_downtime_ledger(tmp_path))
    assert finished, "_read_downtime_ledger blocked on a FIFO instead of returning"
    assert error is None
    assert data == {}


def test_downtime_ledger_over_the_byte_cap_reads_empty_and_logs_once(tmp_path, monkeypatch, caplog):
    """F1461: a ledger file far over the byte cap must not be buffered whole just to measure
    it. Wrap ``os.read`` to add up every chunk this call ever receives (the same technique
    ``tests/agent/test_sentinel_io.py`` uses) — a read-whole-then-measure mutant would report
    the oversized file's full length here and fail the assertion even though the behavior
    (returning {}) looks identical from the outside."""
    path = tmp_path / rules.DOWNTIME_LEDGER_NAME
    huge = json.dumps({"last_alive": time.time(), "gaps": [], "junk": "x" * (_LEDGER_CAP * 4)})
    path.write_text(huge, encoding="utf-8")

    real_read = sio.os.read
    totals: list = []

    def _counting_read(fd, n):
        chunk = real_read(fd, n)
        totals.append(len(chunk))
        return chunk

    monkeypatch.setattr(sio.os, "read", _counting_read)
    with caplog.at_level(logging.WARNING, logger="hermes_constants_scratch"):
        data = rules._read_downtime_ledger(tmp_path)
    assert data == {}
    assert sum(totals) <= _LEDGER_CAP + 1, (
        f"read {sum(totals)} bytes off a ledger over the {_LEDGER_CAP}-byte "
        "cap; the read must stop at the cap, never load the whole oversized file"
    )
    assert any("downtime ledger" in r.message for r in caplog.records)


def test_downtime_ledger_many_entries_under_cap_still_bounded_to_500(tmp_path, caplog):
    """A ledger with far more than 500 entries but comfortably under the byte cap: at most
    ``_DOWNTIME_MAX_GAPS`` are kept, exactly as before this change (the byte cap guards
    something else — how large the file may grow — not how many legitimate entries a small
    ledger may hold)."""
    now = 1_000_000_000.0
    raw = [[now - 20 - i, now - 10 - i] for i in range(2000)]
    path = tmp_path / rules.DOWNTIME_LEDGER_NAME
    path.write_text(json.dumps({"last_alive": now - 60, "gaps": raw}), encoding="utf-8")
    assert path.stat().st_size < _LEDGER_CAP
    with caplog.at_level(logging.WARNING, logger="hermes_constants_scratch"):
        data = rules._read_downtime_ledger(tmp_path)
        kept = rules._valid_gaps(data.get("gaps"), now)
    assert len(kept) == rules._DOWNTIME_MAX_GAPS
    assert max(g[1] for g in kept) == now - 10


def test_downtime_ledger_deeply_nested_json_does_not_raise(tmp_path, caplog):
    """A document whose JSON nesting exceeds what the parser can recurse through is well
    within the byte cap (shallow depth isn't bytes) but must not raise ``RecursionError`` out
    of ``_read_downtime_ledger`` — it is a tampered ledger, treated the same as any other."""
    depth = 150_000
    nested = ("[" * depth) + ("]" * depth)
    assert len(nested) < _LEDGER_CAP
    (tmp_path / rules.DOWNTIME_LEDGER_NAME).write_text(nested, encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="hermes_constants_scratch"):
        data = rules._read_downtime_ledger(tmp_path)
    assert data == {}
    assert any("could not be parsed" in r.message for r in caplog.records)


def test_downtime_ledger_memory_error_during_parse_does_not_raise(tmp_path, monkeypatch, caplog):
    """A document whose parse happens to exhaust memory — simulated here, since actually
    exhausting process memory in a test is neither reliable nor safe — must take the same
    empty-result fail-safe path as any other parse failure, not escape as a bare MemoryError."""
    (tmp_path / rules.DOWNTIME_LEDGER_NAME).write_text('{"gaps": []}', encoding="utf-8")

    def _raise(*_a, **_k):
        raise MemoryError("simulated exhaustion")

    monkeypatch.setattr(rules.json, "loads", _raise)
    with caplog.at_level(logging.WARNING, logger="hermes_constants_scratch"):
        data = rules._read_downtime_ledger(tmp_path)
    assert data == {}
    assert any("could not be parsed" in r.message for r in caplog.records)


def test_downtime_ledger_invalid_utf8_does_not_raise(tmp_path):
    """A torn write that cuts a multi-byte UTF-8 character leaves bytes that cannot decode as
    UTF-8 -- ``UnicodeDecodeError`` is a ``ValueError``, not an ``OSError``, and needs no
    attacker to produce. Must take the same empty-result path as any other unreadable or
    unparseable ledger, not raise out of ``_read_downtime_ledger``."""
    (tmp_path / rules.DOWNTIME_LEDGER_NAME).write_bytes(b'{"gaps": [], "x": "\xff"}')
    assert rules._read_downtime_ledger(tmp_path) == {}


def test_downtime_ledger_ordinary_ledger_unaffected(tmp_path):
    """A small, well-formed ledger round-trips exactly as before: same gaps, same
    ``last_alive``, read through the new bounded path."""
    now = 1_000_000_000.0
    payload = {"last_alive": now - 60, "gaps": [[now - 3600, now - 1800]]}
    (tmp_path / rules.DOWNTIME_LEDGER_NAME).write_text(json.dumps(payload), encoding="utf-8")
    assert rules._read_downtime_ledger(tmp_path) == payload


@pytest.mark.platforms("posix")
def test_prune_survives_a_fifo_downtime_ledger_and_still_deletes(tmp_path):
    """The whole prune pass must not hang when the ledger itself is a FIFO: it proceeds as if
    the ledger were empty (plain wall clock) and still deletes an idle entry."""
    scratch = get_scratch_dir(tmp_path, prune=False)
    idle = _idle_entry(scratch, "idle")
    os.mkfifo(scratch / rules.DOWNTIME_LEDGER_NAME)
    finished, removed, error = _run_with_deadline(
        lambda: rules.prune_idle_entries(scratch, 24, frozenset()), timeout=10.0,
    )
    assert finished, "prune_idle_entries blocked on a FIFO downtime ledger"
    assert error is None
    assert removed == 1
    assert not idle.exists()


def test_prune_survives_a_deeply_nested_downtime_ledger_and_still_deletes(tmp_path):
    scratch = get_scratch_dir(tmp_path, prune=False)
    idle = _idle_entry(scratch, "idle")
    depth = 150_000
    (scratch / rules.DOWNTIME_LEDGER_NAME).write_text(("[" * depth) + ("]" * depth), encoding="utf-8")
    assert rules.prune_idle_entries(scratch, 24, frozenset()) == 1
    assert not idle.exists()


def test_prune_survives_a_memory_error_parsing_the_downtime_ledger_and_still_deletes(tmp_path, monkeypatch):
    scratch = get_scratch_dir(tmp_path, prune=False)
    idle = _idle_entry(scratch, "idle")
    (scratch / rules.DOWNTIME_LEDGER_NAME).write_text('{"gaps": []}', encoding="utf-8")
    real_loads = rules.json.loads
    calls = {"n": 0}

    def _flaky(text, *a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise MemoryError("simulated exhaustion")
        return real_loads(text, *a, **k)

    monkeypatch.setattr(rules.json, "loads", _flaky)
    assert rules.prune_idle_entries(scratch, 24, frozenset()) == 1
    assert not idle.exists()


def test_prune_survives_an_invalid_utf8_downtime_ledger_and_still_deletes(tmp_path):
    """Same torn-write defect, exercised through the public entry point: one bad byte in the
    ledger must not stop the whole prune pass from deleting an idle entry."""
    scratch = get_scratch_dir(tmp_path, prune=False)
    idle = _idle_entry(scratch, "idle")
    (scratch / rules.DOWNTIME_LEDGER_NAME).write_bytes(b'{"gaps": [], "x": "\xff"}')
    assert rules.prune_idle_entries(scratch, 24, frozenset()) == 1
    assert not idle.exists()


# ── downtime ledger write (temp file) ───────────────────────────────────────────────────────


@pytest.mark.platforms("posix")
def test_downtime_ledger_write_fifo_at_old_fixed_temp_path_does_not_block(tmp_path):
    """A FIFO planted at the write's temp-file path must never hang ``_write_downtime_ledger``:
    on the pre-fix code the temp name was the fixed ``DOWNTIME_LEDGER_NAME + ".tmp"``, so any
    local process could plant a FIFO there ahead of time and ``Path.write_text``'s plain
    ``open()`` blocked in the kernel forever waiting for a reader that never came (measured
    still blocked at a 10 s outer alarm on the pre-fix code). The fix writes through a fresh
    ``tempfile.mkstemp`` name every call, so a FIFO sitting at the OLD fixed name is just an
    ordinary, untouched file in the directory -- nothing in the write path ever opens it."""
    old_fixed_tmp = tmp_path / (rules.DOWNTIME_LEDGER_NAME + ".tmp")
    os.mkfifo(old_fixed_tmp)
    finished, _, error = _run_with_deadline(
        lambda: rules._write_downtime_ledger(tmp_path, {"last_alive": 1.0, "gaps": []}),
    )
    assert finished, "_write_downtime_ledger blocked on a FIFO at the old fixed temp path"
    assert error is None
    # the FIFO at the old fixed name is untouched -- nothing in the write path opens it
    assert stat.S_ISFIFO(os.lstat(old_fixed_tmp).st_mode)
    written = json.loads((tmp_path / rules.DOWNTIME_LEDGER_NAME).read_text(encoding="utf-8"))
    assert written == {"last_alive": 1.0, "gaps": []}


def test_downtime_ledger_write_ordinary_write_unaffected(tmp_path):
    """Control: an ordinary write still produces the ledger with the same contents -- the new
    unpredictable temp name is not a behavior change, and no stray temp file is left behind."""
    payload = {"last_alive": 123.0, "gaps": [[1.0, 2.0]]}
    rules._write_downtime_ledger(tmp_path, payload)
    written = json.loads((tmp_path / rules.DOWNTIME_LEDGER_NAME).read_text(encoding="utf-8"))
    assert written == payload
    # no stray ".tmp" file left behind (the per-test isolation fixture puts its own
    # "hermes_test" tree in tmp_path too, so the check targets temp files specifically)
    leftover_tmps = [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert leftover_tmps == []


def test_downtime_ledger_stale_fixed_temp_name_no_longer_protected_from_prune(tmp_path):
    """The old fixed ``.tmp`` name must no longer sit in the prune's skip set: a planted or
    orphaned leftover at that path is cleaned up like any other idle top-level entry instead of
    being skipped forever."""
    scratch = get_scratch_dir(tmp_path, prune=False)
    idle = _idle_entry(scratch, "idle")
    stale_tmp = scratch / (rules.DOWNTIME_LEDGER_NAME + ".tmp")
    stale_tmp.write_text("leftover", encoding="utf-8")
    ancient = time.time() - 30 * 3600
    os.utime(stale_tmp, (ancient, ancient))
    removed = rules.prune_idle_entries(scratch, 24, frozenset())
    assert not idle.exists()
    assert not stale_tmp.exists()
    assert removed == 2


def test_downtime_ledger_write_cleans_up_temp_file_when_replace_fails(tmp_path):
    """``os.replace`` failing (a non-empty directory sitting at the ledger name, so the
    replace raises ``IsADirectoryError``) must still remove the temp file: deleting the
    ``os.unlink(tmp)`` call in the except branch leaves every other test in this module green,
    so this is the one that must go red for that regression."""
    ledger_path = tmp_path / rules.DOWNTIME_LEDGER_NAME
    ledger_path.mkdir()
    (ledger_path / "blocker").write_text("x", encoding="utf-8")  # non-empty: os.replace onto it fails
    rules._write_downtime_ledger(tmp_path, {"last_alive": 1.0, "gaps": []})
    leftover_tmps = [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert leftover_tmps == [], f"temp file(s) left behind after a failed write: {leftover_tmps}"
    assert ledger_path.is_dir()  # the pre-existing directory at the ledger name is untouched


def test_downtime_ledger_write_cleans_up_and_reraises_on_non_os_error(tmp_path, monkeypatch):
    """A non-``OSError`` raised after ``mkstemp`` (an unserialisable payload) must not be
    swallowed as if it were an ordinary write failure, and the temp file must still be removed:
    the fix catches ``BaseException`` for the cleanup, then re-raises anything that is not an
    ``OSError``."""

    def _raise(*_a, **_k):
        raise TypeError("simulated: not JSON serialisable")

    monkeypatch.setattr(rules.json, "dumps", _raise)
    with pytest.raises(TypeError):
        rules._write_downtime_ledger(tmp_path, {"bad": object()})
    leftover_tmps = [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert leftover_tmps == [], f"temp file(s) left behind after a failed write: {leftover_tmps}"


# ── stuck-entry state file ──────────────────────────────────────────────────────────────────


@pytest.mark.platforms("posix")
def test_stuck_state_fifo_does_not_block(tmp_path):
    os.mkfifo(tmp_path / stuck.STUCK_STATE_NAME)
    finished, data, error = _run_with_deadline(lambda: stuck._read(tmp_path))
    assert finished, "stuck._read blocked on a FIFO instead of returning"
    assert error is None
    assert data == {}


def test_stuck_state_over_the_byte_cap_reads_empty_and_logs_once(tmp_path, monkeypatch, caplog):
    path = tmp_path / stuck.STUCK_STATE_NAME
    huge = json.dumps({"x": {"junk": "y" * (_STUCK_CAP * 4)}})
    path.write_text(huge, encoding="utf-8")

    real_read = sio.os.read
    totals: list = []

    def _counting_read(fd, n):
        chunk = real_read(fd, n)
        totals.append(len(chunk))
        return chunk

    monkeypatch.setattr(sio.os, "read", _counting_read)
    with caplog.at_level(logging.WARNING, logger="hermes_constants_scratch_stuck"):
        data = stuck._read(tmp_path)
    assert data == {}
    assert sum(totals) <= _STUCK_CAP + 1
    assert any("stuck-entry state" in r.message for r in caplog.records)


def test_stuck_state_malformed_json_does_not_raise(tmp_path, monkeypatch, caplog):
    """Both a RecursionError (deeply nested, small-byte document) and a MemoryError
    (simulated, during parse) must take the same empty-result path as any other decode
    failure — neither is an OSError or a ValueError."""
    depth = 150_000
    (tmp_path / stuck.STUCK_STATE_NAME).write_text(("[" * depth) + ("]" * depth), encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="hermes_constants_scratch_stuck"):
        assert stuck._read(tmp_path) == {}
    assert any("could not be parsed" in r.message for r in caplog.records)
    caplog.clear()

    (tmp_path / stuck.STUCK_STATE_NAME).write_text("{}", encoding="utf-8")

    def _raise(*_a, **_k):
        raise MemoryError("simulated exhaustion")

    monkeypatch.setattr(stuck.json, "loads", _raise)
    with caplog.at_level(logging.WARNING, logger="hermes_constants_scratch_stuck"):
        assert stuck._read(tmp_path) == {}
    assert any("could not be parsed" in r.message for r in caplog.records)


def test_stuck_state_invalid_utf8_does_not_raise(tmp_path):
    """Same defect, the stuck-entry state file: a decode failure out of
    ``read_bounded_regular_file`` is a ``ValueError`` (``UnicodeDecodeError``), not an
    ``OSError`` -- must take the same empty-result path as any other unreadable file."""
    (tmp_path / stuck.STUCK_STATE_NAME).write_bytes(b'{"x": "\xff"}')
    assert stuck._read(tmp_path) == {}


def test_stuck_state_ordinary_file_unaffected(tmp_path):
    payload = {"lane": {"fp": [1, 2.0, 3.0], "since": 1.0, "uid": 0, "blockers": ["/a"]}}
    (tmp_path / stuck.STUCK_STATE_NAME).write_text(json.dumps(payload), encoding="utf-8")
    assert stuck._read(tmp_path) == payload


def test_prune_survives_an_invalid_utf8_stuck_state_file_and_still_deletes(tmp_path):
    """Same torn-write defect, exercised through the public entry point: one bad byte in the
    stuck-entry state file must not stop the whole prune pass from deleting an idle entry."""
    scratch = get_scratch_dir(tmp_path, prune=False)
    idle = _idle_entry(scratch, "idle")
    (scratch / stuck.STUCK_STATE_NAME).write_bytes(b'{"x": "\xff"}')
    assert rules.prune_idle_entries(scratch, 24, frozenset()) == 1
    assert not idle.exists()


@pytest.mark.platforms("posix")
def test_prune_survives_another_holder_of_the_stuck_lock_flock(tmp_path):
    """A same-user process holding ``LOCK_EX`` on the stuck-lock file (planted on purpose, or
    just another pruner that never lets go) must not stall ``prune_idle_entries`` indefinitely --
    reproduced at 92892f4 with ``load_skips``'s unbounded ``fcntl.flock(fd, fcntl.LOCK_EX)``.
    ``_locked`` must take the lock non-blocking with a bounded retry and give up (an ``OSError``
    both callers already treat as "no skips"), the same fix shape as the downtime-ledger temp
    file above for the FIFO it could never see otherwise."""
    import fcntl

    scratch = get_scratch_dir(tmp_path, prune=False)
    idle = _idle_entry(scratch, "idle")
    # load_skips only takes the lock once the stuck-state file exists.
    (scratch / stuck.STUCK_STATE_NAME).write_text("{}", encoding="utf-8")
    # A second open file description holding the flock -- same shape as a second process.
    holder_fd = os.open(scratch / stuck.STUCK_LOCK_NAME, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(holder_fd, fcntl.LOCK_EX)
    try:
        finished, removed, error = _run_with_deadline(
            lambda: rules.prune_idle_entries(scratch, 24, frozenset()), timeout=10.0,
        )
        assert finished, "prune_idle_entries blocked on a held stuck-lock flock"
        assert error is None
        assert removed == 1
        assert not idle.exists()
    finally:
        os.close(holder_fd)


# ── .git worktree-pointer file found inside a pruned entry ─────────────────────────────────


@pytest.mark.platforms("posix")
def test_linked_worktree_git_file_fifo_does_not_block(tmp_path):
    entry = tmp_path / "doomed-clone"
    entry.mkdir()
    os.mkfifo(entry / ".git")
    finished, repos, error = _run_with_deadline(lambda: rules._linked_worktree_repos(entry))
    assert finished, "_linked_worktree_repos blocked on a FIFO .git file instead of returning"
    assert error is None
    assert repos == set()


def test_linked_worktree_git_file_ordinary_pointer_unaffected(tmp_path):
    repo = tmp_path / "a-repo"
    entry = tmp_path / "clone"
    entry.mkdir()
    (entry / ".git").write_text(f"gitdir: {repo}/.git/worktrees/wt-1\n", encoding="utf-8")
    assert rules._linked_worktree_repos(entry) == {str(repo)}
