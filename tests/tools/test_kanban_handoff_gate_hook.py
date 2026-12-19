"""The kanban_request_review hook: tools.kanban_tools._apply_handoff_gate
(card t_31caf1fc). hermes_cli.kanban_handoff_gate's own module is tested
in tests/hermes_cli/test_kanban_handoff_gate.py; this file only checks the
wiring -- that a red report raises _Reject, a green one merges gate_results
into metadata, an uncovered/no-PR-reference hand-off passes through
untouched, and (card t_39fdbc2d, findings 1-2) WHEN the gate runs at all:
skipped on a kanban_request_review claimed from the review lane (a reviewer
handing the same card on), and also run on a Round-N fixes card's
kanban_complete. The gate itself is monkeypatched: no git/gh/network here.
"""
from __future__ import annotations

import json

import pytest

from hermes_cli import kanban_handoff_gate as gate
from tools import kanban_tools


def _green_report():
    c1 = gate.Check1Result(mode="tests", tested_files=["tests/test_x.py"], passed_at_base=[],
                            ok=True, detail="every new/changed test (not marked a control) fails at base")
    c2 = gate.Check2Result(ok=True, passed=2, failed=0, skipped=0, errors=0,
                            ran_files=["tests/test_x.py"], detail="2 passed, 0 failed, 0 skipped, 0 errors")
    return gate.GateReport(covered=True, ok=True, repo="qozle/hermes-agent", pr_number=45,
                            head_sha="deadbeef", pr_url="https://github.com/qozle/hermes-agent/pull/45",
                            check1=c1, check2=c2)


def _red_report():
    c1 = gate.Check1Result(mode="tests", tested_files=["tests/test_x.py"],
                            passed_at_base=["tests/test_x.py::t::test_vacuous (passed at base)"],
                            ok=False, detail="1 test(s) do not fail at base (prove nothing): "
                                              "tests/test_x.py::t::test_vacuous (passed at base)")
    c2 = gate.Check2Result(ok=True, passed=1, failed=0, skipped=0, errors=0,
                            ran_files=["tests/test_x.py"], detail="1 passed, 0 failed, 0 skipped, 0 errors")
    return gate.GateReport(covered=True, ok=False, repo="qozle/hermes-agent", pr_number=45,
                            head_sha="deadbeef", pr_url="https://github.com/qozle/hermes-agent/pull/45",
                            check1=c1, check2=c2)


def test_apply_handoff_gate_passes_through_with_no_pr_reference():
    out = kanban_tools._apply_handoff_gate("implemented the thing, no PR mentioned", None)
    assert out is None


def test_apply_handoff_gate_passes_through_for_an_uncovered_repo(monkeypatch):
    monkeypatch.setattr(gate, "run_gate", lambda repo, number: gate.GateReport(
        covered=False, ok=True, repo=repo, pr_number=number, skip_reason="not configured"))
    out = kanban_tools._apply_handoff_gate("PR #3 (some-owner/not-configured)", {"k": "v"})
    assert out == {"k": "v"}


def test_apply_handoff_gate_refuses_a_red_report(monkeypatch):
    monkeypatch.setattr(gate, "run_gate", lambda repo, number: _red_report())
    published = []
    monkeypatch.setattr(gate, "publish_results", lambda repo, number, report: published.append(report))
    with pytest.raises(kanban_tools._Reject) as excinfo:
        kanban_tools._apply_handoff_gate("PR #45 (qozle/hermes-agent)", None)
    payload = json.loads(excinfo.value.args[0])
    assert "test_vacuous" in payload["error"]
    assert published == [], "a red report must never be published to the PR"


def test_apply_handoff_gate_publishes_and_merges_metadata_on_green(monkeypatch):
    monkeypatch.setattr(gate, "run_gate", lambda repo, number: _green_report())
    published = []
    monkeypatch.setattr(gate, "publish_results",
                         lambda repo, number, report: published.append((repo, number, report)))
    out = kanban_tools._apply_handoff_gate("PR #45 (qozle/hermes-agent)", {"existing": True})
    assert len(published) == 1
    assert published[0][0] == "qozle/hermes-agent"
    assert published[0][1] == 45
    assert out is not None
    assert out["existing"] is True
    assert out["gate_results"]["ok"] is True
    assert out["gate_results"]["repo"] == "qozle/hermes-agent"


def test_apply_handoff_gate_refuses_when_publish_fails(monkeypatch):
    monkeypatch.setattr(gate, "run_gate", lambda repo, number: _green_report())

    def _boom(repo, number, report):
        raise gate.GateInfraError("PR not found")

    monkeypatch.setattr(gate, "publish_results", _boom)
    with pytest.raises(kanban_tools._Reject) as excinfo:
        kanban_tools._apply_handoff_gate("PR #45 (qozle/hermes-agent)", None)
    payload = json.loads(excinfo.value.args[0])
    assert "could not write the results block" in payload["error"]


# ---------------------------------------------------------------------------
# Findings 1 and 2 (card t_39fdbc2d): WHEN the gate is applied at all --
# registry-level, real board, _apply_handoff_gate itself monkeypatched to a
# spy so these tests are about wiring, not the gate's own PR logic.

def _init_board(tmp_path, monkeypatch, profile="sonnet-x"):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_PROFILE", profile)
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    from pathlib import Path as _Path
    monkeypatch.setattr(_Path, "home", lambda: tmp_path)

    from hermes_cli import kanban_db as kb
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()


def _gate_spy(monkeypatch):
    calls = []
    monkeypatch.setattr(
        kanban_tools, "_apply_handoff_gate",
        lambda summary, metadata: calls.append((summary, metadata)) or metadata)
    return calls


def test_request_review_claimed_from_ready_runs_the_gate(monkeypatch, tmp_path):
    """Finding 1: an ordinary builder hand-off (current run claimed from
    ready, never the review lane) still runs the gate."""
    _init_board(tmp_path, monkeypatch)
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="builder card", assignee="sonnet-x")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None
        run_id = claimed.current_run_id

    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))

    from tools.registry import registry
    calls = _gate_spy(monkeypatch)
    out = json.loads(registry.dispatch("kanban_request_review", {"summary": "done, PR #1"}))
    assert "error" not in out, out
    assert len(calls) == 1


def test_request_review_claimed_from_review_skips_the_gate(monkeypatch, tmp_path):
    """Finding 1: the gate is for a BUILDER's hand-off. A reviewer handing
    the same card on to the next review phase -- current run claimed from
    the review lane, e.g. the code review handing off to the security
    review -- must skip it; that run did not touch the PR."""
    _init_board(tmp_path, monkeypatch, profile="opus55-max")
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="builder card", assignee="sonnet-x")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None
        assert kb.request_review(
            conn, tid, summary="implemented", reviewer="opus55-max",
            expected_run_id=claimed.current_run_id)
        review = kb.claim_review_task(conn, tid)
        assert review is not None
        run_id = review.current_run_id

    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))

    from tools.registry import registry
    calls = _gate_spy(monkeypatch)
    out = json.loads(registry.dispatch(
        "kanban_request_review", {"summary": "handing to security review, PR #1"}))
    assert "error" not in out, out
    assert calls == []


def test_complete_runs_the_gate_for_a_review_loop_fix_card(monkeypatch, tmp_path):
    """Finding 2: a Round-N fixes card (created_by="review-loop", see
    _open_review_fix_card) ends with kanban_complete, never
    kanban_request_review -- the gate must still run there."""
    _init_board(tmp_path, monkeypatch)
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect() as conn:
        tid = kb.create_task(
            conn, title="Round 1 fixes: x", assignee="sonnet-x", created_by="review-loop")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None
        run_id = claimed.current_run_id

    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))

    from tools.registry import registry
    calls = _gate_spy(monkeypatch)
    out = json.loads(registry.dispatch("kanban_complete", {"summary": "pushed, PR #1"}))
    assert "error" not in out, out
    assert len(calls) == 1


def test_complete_skips_the_gate_for_an_ordinary_card(monkeypatch, tmp_path):
    """Finding 2 sibling: an ordinary card (created_by != "review-loop")
    completing must not run the gate -- it is only wired to
    kanban_request_review for that case."""
    _init_board(tmp_path, monkeypatch)
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="ordinary card", assignee="sonnet-x")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None
        run_id = claimed.current_run_id

    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))

    from tools.registry import registry
    calls = _gate_spy(monkeypatch)
    out = json.loads(registry.dispatch("kanban_complete", {"summary": "done, PR #1"}))
    assert "error" not in out, out
    assert calls == []
