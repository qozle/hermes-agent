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
import sys
import threading
import time

import pytest

import agent.sentinel_io as sio
import hermes_constants_scratch as rules
import hermes_constants_scratch_stuck as stuck
from hermes_constants import get_scratch_dir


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
    huge = json.dumps({"last_alive": time.time(), "gaps": [], "junk": "x" * (rules._DOWNTIME_LEDGER_MAX_BYTES * 4)})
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
    assert sum(totals) <= rules._DOWNTIME_LEDGER_MAX_BYTES + 1, (
        f"read {sum(totals)} bytes off a ledger over the {rules._DOWNTIME_LEDGER_MAX_BYTES}-byte "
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
    assert path.stat().st_size < rules._DOWNTIME_LEDGER_MAX_BYTES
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
    assert len(nested) < rules._DOWNTIME_LEDGER_MAX_BYTES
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
    huge = json.dumps({"x": {"junk": "y" * (stuck._STUCK_STATE_MAX_BYTES * 4)}})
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
    assert sum(totals) <= stuck._STUCK_STATE_MAX_BYTES + 1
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


def test_stuck_state_ordinary_file_unaffected(tmp_path):
    payload = {"lane": {"fp": [1, 2.0, 3.0], "since": 1.0, "uid": 0, "blockers": ["/a"]}}
    (tmp_path / stuck.STUCK_STATE_NAME).write_text(json.dumps(payload), encoding="utf-8")
    assert stuck._read(tmp_path) == payload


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


# ── mutant check: the bare, unbounded read must fail tests 1 and 2 ─────────────────────────


def test_mutant_bare_read_text_reintroduces_the_fifo_hang(tmp_path, monkeypatch):
    """Restoring the pre-fix shape (plain ``read_text`` instead of the bounded reader) must
    make the FIFO case hang -- proves test_downtime_ledger_fifo_does_not_block actually
    exercises the fix rather than passing for an unrelated reason."""
    def _bare_read_text(path, *, max_bytes, encoding="utf-8", errors="strict"):
        import pathlib
        return pathlib.Path(path).read_text(encoding=encoding, errors=errors)

    monkeypatch.setattr(rules, "read_bounded_regular_file", _bare_read_text)
    os.mkfifo(tmp_path / rules.DOWNTIME_LEDGER_NAME)
    finished, _data, _error = _run_with_deadline(lambda: rules._read_downtime_ledger(tmp_path), timeout=2.0)
    assert not finished, "mutant (bare read_text) unexpectedly did not block on the FIFO"


def test_mutant_bare_read_text_reintroduces_the_unbounded_read(tmp_path, monkeypatch):
    """Same mutant, for the oversize case: with no byte cap enforced, the whole oversized file
    is read in one shot -- proves the byte-count assertion in
    test_downtime_ledger_over_the_byte_cap_reads_empty_and_logs_once would catch a regression.
    (``pathlib.Path.read_text`` goes through the C ``io`` module, not the Python-level
    ``os.read`` the sentinel_io helper calls, so this mutant measures what it reads directly
    rather than reusing the ``os.read``-wrapping trick above.)"""
    lengths: list = []

    def _bare_read_text(path, *, max_bytes, encoding="utf-8", errors="strict"):
        import pathlib
        text = pathlib.Path(path).read_text(encoding=encoding, errors=errors)
        lengths.append(len(text))
        return text

    monkeypatch.setattr(rules, "read_bounded_regular_file", _bare_read_text)
    path = tmp_path / rules.DOWNTIME_LEDGER_NAME
    huge_text = "x" * (rules._DOWNTIME_LEDGER_MAX_BYTES * 4)
    path.write_text(huge_text, encoding="utf-8")

    rules._read_downtime_ledger(tmp_path)
    assert lengths and lengths[0] > rules._DOWNTIME_LEDGER_MAX_BYTES + 1, (
        "mutant (bare read_text) unexpectedly stayed within the byte cap"
    )
