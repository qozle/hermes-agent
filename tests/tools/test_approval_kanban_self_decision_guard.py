"""A worker must not be able to answer its own approval request.

``post_request`` records the asking run's identity (its run id and the claim
lock it heartbeats). ``post_decision`` refuses to write a decision carrying
that same identity, and ``read_decision`` ignores a decided event with that
identity even when it reaches the board by a direct write that skips
``post_decision`` entirely.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from tools import approval_kanban as ak


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _cfg(monkeypatch, **approvals):
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: {"approvals": approvals})


def _claimed_card(conn):
    tid = kb.create_task(conn, title="sudo rm -rf /etc/hermes", assignee="sonnet-high")
    claimed = kb.claim_task(conn, tid)
    assert claimed is not None
    return tid, claimed


def _set_asking_env(monkeypatch, tid, claimed):
    """Set this process's own kanban env to the identity of the run that
    just claimed ``tid`` — exactly what a dispatched worker's environment
    looks like for its own card."""
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(claimed.current_run_id))
    monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", claimed.claim_lock)


def _clear_asking_env(monkeypatch):
    """What the coordinator's own session looks like: no kanban env at all."""
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_RUN_ID", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_CLAIM_LOCK", raising=False)


def test_decision_written_with_the_asking_runs_identity_is_refused_and_times_out(
    kanban_home, monkeypatch,
):
    _cfg(monkeypatch, kanban_mode="coordinator", timeout=60)
    with kbc.connect() as conn:
        tid, claimed = _claimed_card(conn)
        _set_asking_env(monkeypatch, tid, claimed)
        token = ak.post_request(
            conn, tid, command="sudo rm -rf /etc/hermes", description="cleanup",
            pattern_key="recursive delete", profile="sonnet-high",
        )
        # The same run that asked tries to answer its own request directly,
        # the way a worker could by calling post_decision instead of (or in
        # addition to unsetting its env before) the CLI command.
        assert not ak.post_decision(
            conn, tid, token, decision="approve", note="self-approved", author="sonnet-high",
        )
        assert ak.read_decision(conn, tid, token) is None

        clock = [0.0]

        def mono():
            clock[0] += 50.0
            return clock[0]

        assert ak.wait_for_decision(
            conn, tid, token, timeout_s=100, sleep=lambda s: None, clock=mono,
        ) == ("timeout", "")


def test_decision_written_without_the_asking_runs_identity_is_accepted(kanban_home, monkeypatch):
    _cfg(monkeypatch, kanban_mode="coordinator", timeout=60)
    with kbc.connect() as conn:
        tid, claimed = _claimed_card(conn)
        _set_asking_env(monkeypatch, tid, claimed)
        token = ak.post_request(
            conn, tid, command="sudo rm -rf /etc/hermes", description="cleanup",
            pattern_key="recursive delete", profile="sonnet-high",
        )
        # The coordinator answers from its own session — no kanban env.
        _clear_asking_env(monkeypatch)
        assert ak.post_decision(
            conn, tid, token, decision="approve", note="go", author="default",
        )
        assert ak.read_decision(conn, tid, token)["decision"] == "approve"

        clock = [0.0]

        def mono():
            clock[0] += 1.0
            return clock[0]

        assert ak.wait_for_decision(
            conn, tid, token, timeout_s=100, sleep=lambda s: None, clock=mono,
        ) == ("approve", "go")


def test_decided_event_written_directly_with_the_asking_identity_is_ignored(
    kanban_home, monkeypatch,
):
    """Skipping post_decision entirely (a raw board write) and stamping the
    asking run's own identity on the row still must not close the gate."""
    _cfg(monkeypatch, kanban_mode="coordinator", timeout=60)
    with kbc.connect() as conn:
        tid, claimed = _claimed_card(conn)
        _set_asking_env(monkeypatch, tid, claimed)
        token = ak.post_request(
            conn, tid, command="sudo rm -rf /etc/hermes", description="cleanup",
            pattern_key="recursive delete", profile="sonnet-high",
        )
        with kb.write_txn(conn):
            kb._append_event(conn, tid, ak.APPROVAL_DECIDED, {
                "token": token, "decision": "approve", "note": "", "by": "sonnet-high",
                "run_id": claimed.current_run_id, "claim_lock": claimed.claim_lock,
            })
        assert ak.read_decision(conn, tid, token) is None

        clock = [0.0]

        def mono():
            clock[0] += 50.0
            return clock[0]

        assert ak.wait_for_decision(
            conn, tid, token, timeout_s=100, sleep=lambda s: None, clock=mono,
        ) == ("timeout", "")


def test_decided_event_written_directly_without_the_asking_identity_is_read(
    kanban_home, monkeypatch,
):
    """A direct write that carries no identity (or a different one) is read
    normally — the guard only rejects the asking run's own identity, not
    every direct write."""
    _cfg(monkeypatch, kanban_mode="coordinator", timeout=60)
    with kbc.connect() as conn:
        tid, claimed = _claimed_card(conn)
        _set_asking_env(monkeypatch, tid, claimed)
        token = ak.post_request(
            conn, tid, command="sudo rm -rf /etc/hermes", description="cleanup",
            pattern_key="recursive delete", profile="sonnet-high",
        )
        with kb.write_txn(conn):
            kb._append_event(conn, tid, ak.APPROVAL_DECIDED, {
                "token": token, "decision": "deny", "note": "no", "by": "default",
            })
        assert ak.read_decision(conn, tid, token)["decision"] == "deny"
