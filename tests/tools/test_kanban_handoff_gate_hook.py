"""The kanban_request_review hook: tools.kanban_tools._apply_handoff_gate
(card t_31caf1fc). hermes_cli.kanban_handoff_gate's own module is tested
in tests/hermes_cli/test_kanban_handoff_gate.py; this file only checks the
wiring -- that a red report raises _Reject, a green one merges gate_results
into metadata, and an uncovered/no-PR-reference hand-off passes through
untouched. The gate itself is monkeypatched: no git/gh/network here.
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
