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


# ---------------------------------------------------------------------------
# Finding 3 (card t_207a13df): a split continuation of a review-loop fix card
# is an ordinary worker-created card whose sole parent is the review-loop
# card -- kanban_tools._completing_task_is_review_loop_work walks that chain.

def test_complete_runs_the_gate_for_a_continuation_of_a_review_loop_card(monkeypatch, tmp_path):
    """A continuation card (created_by != "review-loop") whose SOLE parent IS
    a review-loop card must still be gated on kanban_complete -- the exact
    shape observed on card t_39fdbc2d (parent t_fd92767d), which was NOT
    gated before this fix."""
    _init_board(tmp_path, monkeypatch)
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect() as conn:
        fix_card = kb.create_task(
            conn, title="Round 1 fixes: x", assignee="sonnet-x", created_by="review-loop")
        # The real sequence: the fix card itself completes (handing its own
        # run off) before the continuation it spawned is ever claimed for a
        # NEW run -- kanban_complete refuses a child whose parent is not yet
        # done/archived (unsatisfied_parents), so the fix card must be done
        # here too, not just linked.
        assert kb.complete_task(conn, fix_card, summary="done, see continuation") is True
        continuation = kb.create_task(
            conn, title="Round 1 fixes continuation: x", assignee="sonnet-x")
        claimed = kb.claim_task(conn, continuation)
        assert claimed is not None
        run_id = claimed.current_run_id
        # Attached AFTER the child is already claimed/running, same as a real
        # split hand-off -- link_tasks refuses a running child unless the
        # caller supplies its own current run id.
        kb.link_tasks(conn, parent_id=fix_card, child_id=continuation,
                       expected_child_run_id=run_id)

    monkeypatch.setenv("HERMES_KANBAN_TASK", continuation)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))

    from tools.registry import registry
    calls = _gate_spy(monkeypatch)
    out = json.loads(registry.dispatch("kanban_complete", {"summary": "pushed, PR #1"}))
    assert "error" not in out, out
    assert len(calls) == 1


def test_complete_runs_the_gate_two_levels_up_the_continuation_chain(monkeypatch, tmp_path):
    """A continuation of a continuation still finds the review-loop ancestor
    at depth 2."""
    _init_board(tmp_path, monkeypatch)
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect() as conn:
        fix_card = kb.create_task(
            conn, title="Round 1 fixes: x", assignee="sonnet-x", created_by="review-loop")
        assert kb.complete_task(conn, fix_card, summary="done, see continuation") is True
        continuation_1 = kb.create_task(
            conn, title="Round 1 fixes continuation (part 2/3): x", assignee="sonnet-x")
        claimed_1 = kb.claim_task(conn, continuation_1)
        assert claimed_1 is not None
        kb.link_tasks(conn, parent_id=fix_card, child_id=continuation_1,
                       expected_child_run_id=claimed_1.current_run_id)
        # continuation_1 itself splits again: it must finish (its own parent,
        # fix_card, is already done) before continuation_2 can be completed.
        assert kb.complete_task(conn, continuation_1, summary="split again, see continuation",
                                 expected_run_id=claimed_1.current_run_id) is True
        continuation_2 = kb.create_task(
            conn, title="Round 1 fixes continuation (part 3/3): x", assignee="sonnet-x")
        claimed_2 = kb.claim_task(conn, continuation_2)
        assert claimed_2 is not None
        run_id = claimed_2.current_run_id
        kb.link_tasks(conn, parent_id=continuation_1, child_id=continuation_2,
                       expected_child_run_id=run_id)

    monkeypatch.setenv("HERMES_KANBAN_TASK", continuation_2)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))

    from tools.registry import registry
    calls = _gate_spy(monkeypatch)
    out = json.loads(registry.dispatch("kanban_complete", {"summary": "pushed, PR #1"}))
    assert "error" not in out, out
    assert len(calls) == 1


def test_complete_skips_the_gate_for_an_ordinary_card_with_an_ordinary_parent(monkeypatch, tmp_path):
    """The walk does not just gate \"has any parent\": an ordinary card
    (created_by != "review-loop") whose sole parent is ALSO an ordinary card
    must not be gated."""
    _init_board(tmp_path, monkeypatch)
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect() as conn:
        ordinary_parent = kb.create_task(conn, title="an earlier ordinary card", assignee="sonnet-x")
        kb.complete_task(conn, ordinary_parent, summary="done")
        child = kb.create_task(conn, title="ordinary continuation-shaped card",
                                assignee="sonnet-x", parents=[ordinary_parent])
        claimed = kb.claim_task(conn, child)
        assert claimed is not None
        run_id = claimed.current_run_id

    monkeypatch.setenv("HERMES_KANBAN_TASK", child)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))

    from tools.registry import registry
    calls = _gate_spy(monkeypatch)
    out = json.loads(registry.dispatch("kanban_complete", {"summary": "done, PR #1"}))
    assert "error" not in out, out
    assert calls == []


# ---------------------------------------------------------------------------
# Round 3 finding 1 (card t_2132b5f5): the security reviewer's OWN
# kanban_complete (approving a review card whose only parent is its Round-1
# fixes card) must not run the gate either -- that run is claimed from the
# review lane, and the PR is already merged by the time it fires, so
# run_gate would refuse it as "not open" and the approval could never
# complete.

def test_complete_skips_the_gate_when_claimed_from_the_review_lane(monkeypatch, tmp_path):
    """The reviewer's approval -- current run claimed from review, on a
    card whose SOLE parent is its own Round-1 fixes card (so the review-loop
    walk reads True) -- must still skip the gate: that run did not touch the
    PR, it is closing it out."""
    _init_board(tmp_path, monkeypatch, profile="sec-review")
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    monkeypatch.setattr(kb, "_review_fix_cards_config", lambda: (True, 10, "sonnet-x"))
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="builder card", assignee="sonnet-x")
        c = kb.claim_task(conn, tid)
        assert kb.request_review(conn, tid, summary="built PR #1", reviewer="opus55-max",
                                  expected_run_id=c.current_run_id)
        r = kb.claim_review_task(conn, tid)
        ok, fix = kb.request_changes(conn, tid, reason="fix x", expected_run_id=r.current_run_id)
        assert ok, fix
        assert kb.claim_task(conn, fix) is not None
        assert kb.complete_task(conn, fix, summary="fixed")
        kb.recompute_ready(conn)
        r2 = kb.claim_review_task(conn, tid)
        assert r2 is not None
        run_id = r2.current_run_id
        # The shape this card exists to gate on: tid's sole parent is now
        # the fix card (created_by="review-loop"), so the chain walk alone
        # would read True.
        assert kanban_tools._completing_task_is_review_loop_work(kb, conn, tid) is True

    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))

    from tools.registry import registry
    calls = _gate_spy(monkeypatch)
    out = json.loads(registry.dispatch(
        "kanban_complete", {"summary": "Security review approved; squash-merged PR #1"}))
    assert "error" not in out, out
    assert calls == [], "the reviewer's approval ran the builder gate"


def test_completing_task_is_review_loop_work_unit(monkeypatch, tmp_path):
    """Direct unit coverage of the walk itself (card t_207a13df finding 3),
    independent of the registry wiring above: the review-loop card itself
    (depth 0), a continuation (depth 1), a continuation of a continuation
    (depth 2), an unrelated card with no parent, and a fork to two parents
    (not this shape -- stops rather than guessing)."""
    _init_board(tmp_path, monkeypatch)
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect() as conn:
        fix_card = kb.create_task(
            conn, title="Round 1 fixes: x", assignee="sonnet-x", created_by="review-loop")
        assert kanban_tools._completing_task_is_review_loop_work(kb, conn, fix_card) is True

        continuation_1 = kb.create_task(conn, title="cont 1", assignee="sonnet-x")
        c1_claimed = kb.claim_task(conn, continuation_1)
        kb.link_tasks(conn, parent_id=fix_card, child_id=continuation_1,
                       expected_child_run_id=c1_claimed.current_run_id)
        assert kanban_tools._completing_task_is_review_loop_work(kb, conn, continuation_1) is True

        assert kb.complete_task(conn, fix_card, summary="done") is True
        assert kb.complete_task(conn, continuation_1, summary="split",
                                 expected_run_id=c1_claimed.current_run_id) is True
        continuation_2 = kb.create_task(conn, title="cont 2", assignee="sonnet-x")
        c2_claimed = kb.claim_task(conn, continuation_2)
        kb.link_tasks(conn, parent_id=continuation_1, child_id=continuation_2,
                       expected_child_run_id=c2_claimed.current_run_id)
        assert kanban_tools._completing_task_is_review_loop_work(kb, conn, continuation_2) is True

        no_parent = kb.create_task(conn, title="unrelated", assignee="sonnet-x")
        assert kanban_tools._completing_task_is_review_loop_work(kb, conn, no_parent) is False

        parent_a = kb.create_task(conn, title="parent a", assignee="sonnet-x")
        kb.complete_task(conn, parent_a, summary="done")
        parent_b = kb.create_task(
            conn, title="parent b", assignee="sonnet-x", created_by="review-loop")
        kb.complete_task(conn, parent_b, summary="done")
        forked = kb.create_task(conn, title="forked", assignee="sonnet-x",
                                 parents=[parent_a, parent_b])
        assert kanban_tools._completing_task_is_review_loop_work(kb, conn, forked) is False

        # Round 3 finding 3 (card t_2132b5f5): kb.parent_ids returns parents
        # ORDER BY parent_id (random hex, not creation order), so which of
        # parent_a/parent_b comes back first above is luck-of-the-id, not
        # something this test controls -- a mutant that takes parents[0]
        # instead of refusing len(parents) != 1 only gets caught when the
        # review-loop parent happens to sort first, and the real run that
        # exposed this read the ordinary one first and missed it. Pin BOTH
        # orders directly so the mutant is caught regardless of id luck.
        real_parent_ids = kb.parent_ids

        def _fixed_order(order):
            def _parent_ids(conn, task_id):
                return order if task_id == forked else real_parent_ids(conn, task_id)
            return _parent_ids

        monkeypatch.setattr(kb, "parent_ids", _fixed_order([parent_a, parent_b]))
        assert kanban_tools._completing_task_is_review_loop_work(kb, conn, forked) is False
        monkeypatch.setattr(kb, "parent_ids", _fixed_order([parent_b, parent_a]))
        assert kanban_tools._completing_task_is_review_loop_work(kb, conn, forked) is False
        monkeypatch.setattr(kb, "parent_ids", real_parent_ids)
