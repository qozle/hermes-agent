"""Hand-off gate (hermes_cli/kanban_handoff_gate.py, kanban_request_review hook).

Card t_31caf1fc: no real GitHub PR is ever touched here -- ``_check1``/``_check2``
run against a throwaway LOCAL git repo built by each test (pure git, no network,
no ``gh``); ``run_gate`` end to end and ``publish_results`` monkeypatch the
``gh``-calling seams (``fetch_pr_info``, ``_clone``, ``_fetch_pr_refs``,
``_gh_json``, ``_run``) so the whole flow is exercised with zero network I/O.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_handoff_gate as gate
from hermes_cli.kanban_handoff_gate_repos import (
    RepoGateConfig, _bun_test_file, _is_py_test, _py_new_test_names, _ts_new_test_names)

pytestmark = pytest.mark.platforms("linux", "macos")


# --------------------------------------------------------------------------
# A tiny local repo: a "base" commit (a bug) and a "head" commit (the fix +
# whatever test content ``head_test`` supplies). Every commit uses a fixed
# identity so the suite needs no git config lookup.

def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "fixture-repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "test")
    return repo


def _write(repo: Path, relpath: str, content: str) -> None:
    path = repo / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD").stdout.strip()


PY_CFG = RepoGateConfig(
    repo="fixture/py", language="python", is_test_file=_is_py_test,
    build_cmd=lambda ctx, relpath, junit_path: [
        sys.executable, "-m", "pytest", "-p", "no:cacheprovider", relpath,
        f"--junitxml={junit_path}"],
    extract_new_test_names=_py_new_test_names,
)


@pytest.fixture
def scratch(tmp_path):
    out = tmp_path / "scratch"
    out.mkdir()
    return out


# --------------------------------------------------------------------------
# Check 1: a new test must fail without the change

def test_check1_refuses_a_new_test_that_passes_at_base(tmp_path, scratch):
    repo = _init_repo(tmp_path)
    _write(repo, "calc.py", "def mul(a, b):\n    return a * b\n")
    _write(repo, "tests/test_calc.py", "def test_placeholder():\n    assert True\n")
    base = _commit(repo, "base")
    _write(repo, "tests/test_calc.py",
           "from calc import mul\n\n"
           "def test_placeholder():\n    assert True\n\n"
           "def test_mul_vacuous():\n    assert True\n")  # does not call mul(), proves nothing
    head = _commit(repo, "add vacuous test")

    diff = gate._diff_name_status(repo, base, head)
    test_files = sorted({p for s, p in diff if s != "D" and PY_CFG.is_test_file(p)})
    result = gate._check1(PY_CFG, repo, scratch, sys.executable, base, head, test_files)

    assert result.ok is False
    assert "test_mul_vacuous" in result.detail
    assert "test_placeholder" not in result.detail, "an untouched pre-existing test must not be named"


def test_check1_passes_once_the_same_test_is_made_to_fail_at_base(tmp_path, scratch):
    """The same new test, this time actually calling the fixed code: it must
    fail at base (the bug is present there) and the gate goes green."""
    repo = _init_repo(tmp_path)
    _write(repo, "calc.py", "def add(a, b):\n    return a + b - 1\n")  # off-by-one bug
    _write(repo, "tests/test_calc.py", "def test_placeholder():\n    assert True\n")
    base = _commit(repo, "base")
    _write(repo, "calc.py", "def add(a, b):\n    return a + b\n")  # fixed
    _write(repo, "tests/test_calc.py",
           "from calc import add\n\n"
           "def test_placeholder():\n    assert True\n\n"
           "def test_add_is_exact():\n    assert add(2, 2) == 4\n")
    head = _commit(repo, "fix add() and prove it")

    diff = gate._diff_name_status(repo, base, head)
    test_files = sorted({p for s, p in diff if s != "D" and PY_CFG.is_test_file(p)})
    result = gate._check1(PY_CFG, repo, scratch, sys.executable, base, head, test_files)

    assert result.ok is True, result.detail
    assert result.passed_at_base == []


def test_check1_exempts_a_test_marked_control(tmp_path, scratch):
    """Found against a real open PR during this card's build
    (qozle/kanban-view #90): a new CONTROL test proving the fix costs
    nothing on the ordinary path legitimately passes at base too. The
    ``GATE: no-fail-at-base`` marker exempts it; the regression test beside
    it is still required to fail at base."""
    repo = _init_repo(tmp_path)
    _write(repo, "calc.py", "def safe_div(a, b):\n    return a / b\n")  # no zero guard
    _write(repo, "tests/test_calc.py", "def test_placeholder():\n    assert True\n")
    base = _commit(repo, "base")
    _write(repo, "calc.py",
           "def safe_div(a, b):\n    if b == 0:\n        return None\n    return a / b\n")
    _write(repo, "tests/test_calc.py",
           "from calc import safe_div\n\n"
           "def test_placeholder():\n    assert True\n\n"
           "def test_safe_div_guards_zero():\n    assert safe_div(4, 0) is None\n\n"
           "def test_safe_div_ordinary_path_still_works():\n"
           "    \"\"\"GATE: no-fail-at-base -- control: the guard must cost nothing\n"
           "    on the ordinary division path.\"\"\"\n"
           "    assert safe_div(10, 2) == 5\n")
    head = _commit(repo, "add zero guard")

    diff = gate._diff_name_status(repo, base, head)
    test_files = sorted({p for s, p in diff if s != "D" and PY_CFG.is_test_file(p)})
    result = gate._check1(PY_CFG, repo, scratch, sys.executable, base, head, test_files)

    assert result.ok is True, result.detail


def test_check1_without_the_marker_the_same_control_would_be_flagged(tmp_path, scratch):
    """Mutation of the test above: remove the marker and the SAME control
    test is rightly flagged -- proving the marker, not the test's content,
    is what exempted it."""
    repo = _init_repo(tmp_path)
    _write(repo, "calc.py", "def safe_div(a, b):\n    return a / b\n")
    _write(repo, "tests/test_calc.py", "def test_placeholder():\n    assert True\n")
    base = _commit(repo, "base")
    _write(repo, "calc.py",
           "def safe_div(a, b):\n    if b == 0:\n        return None\n    return a / b\n")
    _write(repo, "tests/test_calc.py",
           "from calc import safe_div\n\n"
           "def test_placeholder():\n    assert True\n\n"
           "def test_safe_div_guards_zero():\n    assert safe_div(4, 0) is None\n\n"
           "def test_safe_div_ordinary_path_still_works():\n"
           "    assert safe_div(10, 2) == 5\n")  # no marker this time
    head = _commit(repo, "add zero guard, no marker")

    diff = gate._diff_name_status(repo, base, head)
    test_files = sorted({p for s, p in diff if s != "D" and PY_CFG.is_test_file(p)})
    result = gate._check1(PY_CFG, repo, scratch, sys.executable, base, head, test_files)

    assert result.ok is False
    assert "test_safe_div_ordinary_path_still_works" in result.detail


# --------------------------------------------------------------------------
# Check 2: real counts at head

def test_check2_counts_real_passes_and_failures_at_head(tmp_path, scratch):
    repo = _init_repo(tmp_path)
    _write(repo, "calc.py", "def add(a, b):\n    return a + b - 1\n")
    _write(repo, "tests/test_calc.py", "def test_placeholder():\n    assert True\n")
    base = _commit(repo, "base")
    _write(repo, "calc.py", "def add(a, b):\n    return a + b\n")
    _write(repo, "tests/test_calc.py",
           "from calc import add\n\n"
           "def test_placeholder():\n    assert True\n\n"
           "def test_add_is_exact():\n    assert add(2, 2) == 4\n")
    head = _commit(repo, "fix")

    diff = gate._diff_name_status(repo, base, head)
    test_files = sorted({p for s, p in diff if s != "D" and PY_CFG.is_test_file(p)})
    result = gate._check2(PY_CFG, repo, scratch, sys.executable, head, test_files)

    assert result.ok is True
    assert (result.passed, result.failed, result.skipped, result.errors) == (2, 0, 0, 0)


def test_check2_is_red_when_the_named_tests_fail_at_head(tmp_path, scratch):
    repo = _init_repo(tmp_path)
    _write(repo, "calc.py", "def add(a, b):\n    return a + b\n")
    _write(repo, "tests/test_calc.py", "def test_placeholder():\n    assert True\n")
    base = _commit(repo, "base")
    _write(repo, "tests/test_calc.py",
           "from calc import add\n\n"
           "def test_placeholder():\n    assert True\n\n"
           "def test_add_is_still_broken():\n    assert add(2, 2) == 5\n")  # wrong on purpose
    head = _commit(repo, "a test that is simply wrong")

    diff = gate._diff_name_status(repo, base, head)
    test_files = sorted({p for s, p in diff if s != "D" and PY_CFG.is_test_file(p)})
    result = gate._check2(PY_CFG, repo, scratch, sys.executable, head, test_files)

    assert result.ok is False
    assert result.failed == 1


def test_check2_with_no_test_files_in_scope_records_nothing_run(tmp_path, scratch):
    result = gate._check2(PY_CFG, Path("/nonexistent"), scratch, sys.executable, "deadbeef", [])
    assert result.ok is True
    assert (result.passed, result.failed, result.ran_files) == (0, 0, [])


# --------------------------------------------------------------------------
# Card t_0fd69f45 finding 2: the child that runs a PR's own test-file
# content must never see provider/tool credentials, whatever the host
# process has -- the gate's whole point is that the party under test does
# not control the outcome.

def test_run_test_file_strips_provider_credentials_from_the_child_env(tmp_path, scratch, monkeypatch):
    import tools.environments.local as env_mod
    real_hermes_subprocess_env = env_mod.hermes_subprocess_env
    captured: dict = {}

    def _spy(*, inherit_credentials=False, base_env=None):
        captured["inherit_credentials"] = inherit_credentials
        return real_hermes_subprocess_env(inherit_credentials=inherit_credentials, base_env=base_env)

    monkeypatch.setattr(env_mod, "hermes_subprocess_env", _spy)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-reach-the-child")

    repo = _init_repo(tmp_path)
    _write(repo, "tests/test_calc.py", "import os\n"
           "def test_no_anthropic_key_in_child():\n"
           "    assert 'ANTHROPIC_API_KEY' not in os.environ\n")
    _commit(repo, "base")

    ctx = gate.GateRunContext(worktree=repo, scratch=scratch, python_exe=sys.executable)
    run = gate._run_test_file(PY_CFG, ctx, "tests/test_calc.py", scratch / "junit")

    assert captured["inherit_credentials"] is False
    assert run.cases, run.tail
    assert all(c.status == "passed" for c in run.cases), (run.tail, [c.message for c in run.cases])


# --------------------------------------------------------------------------
# no-test: marker

def test_find_no_test_marker():
    assert gate.find_no_test_marker("body\nno-test: wording only change\nmore") == "wording only change"
    assert gate.find_no_test_marker("NO-TEST: caps variant too") == "caps variant too"
    assert gate.find_no_test_marker("nothing here") is None
    assert gate.find_no_test_marker("") is None


# --------------------------------------------------------------------------
# PR reference extraction (no network, pure text)

def test_extract_pr_reference_prose_and_url_forms():
    assert gate.extract_pr_reference("PR #45 (qozle/hermes-agent) landed", None) == ("qozle/hermes-agent", 45)
    assert gate.extract_pr_reference(
        "see https://github.com/qozle/maxflanagan.com/pull/108", None) == ("qozle/maxflanagan.com", 108)
    assert gate.extract_pr_reference(
        "x", {"pr_url": "https://github.com/qozle/kanban-view/pull/90"}) == ("qozle/kanban-view", 90)


def test_extract_pr_reference_none_when_absent_or_ambiguous():
    assert gate.extract_pr_reference("no pr named here", None) is None
    assert gate.extract_pr_reference("PR #1 (a/b) and also PR #2 (c/d)", None) is None


# --------------------------------------------------------------------------
# JUnit parsing (shared by every language)

def test_parse_junit_reads_pass_fail_skip_error(tmp_path):
    xml = tmp_path / "r.xml"
    xml.write_text(
        '<?xml version="1.0"?><testsuites><testsuite>'
        '<testcase classname="t" name="a"/>'
        '<testcase classname="t" name="b"><failure message="boom"/></testcase>'
        '<testcase classname="t" name="c"><skipped/></testcase>'
        '<testcase classname="t" name="d"><error message="oops"/></testcase>'
        '</testsuite></testsuites>')
    cases = {c.name: c.status for c in gate.parse_junit(xml)}
    assert cases == {"a": "passed", "b": "failed", "c": "skipped", "d": "error"}


def test_parse_junit_missing_file_is_empty_not_an_error(tmp_path):
    assert gate.parse_junit(tmp_path / "missing.xml") == []


# --------------------------------------------------------------------------
# PR body: the results block is written by the gate, rewritten on every run

def _report(ok=True, head_sha="abc123"):
    failed = 0 if ok else 1
    c1 = gate.Check1Result(mode="tests", tested_files=["tests/test_x.py"], passed_at_base=[],
                            ok=ok, detail="every new/changed test (not marked a control) fails at base")
    c2 = gate.Check2Result(ok=ok, passed=3, failed=failed, skipped=0, errors=0,
                            ran_files=["tests/test_x.py"],
                            detail=f"3 passed, {failed} failed, 0 skipped, 0 errors")
    return gate.GateReport(covered=True, ok=ok, repo="qozle/hermes-agent", pr_number=1,
                            head_sha=head_sha, pr_url="https://github.com/qozle/hermes-agent/pull/1",
                            check1=c1, check2=c2)


def test_rewrite_body_appends_when_no_block_present():
    body = "What changed and why.\n"
    out = gate._rewrite_body(body, gate.render_results_block(_report()))
    assert out.count(gate._BLOCK_START) == 1
    assert "What changed and why." in out


def test_rewrite_body_replaces_a_stale_block_rewritten_after_a_new_push():
    old_block = gate.render_results_block(_report(head_sha="oldsha"))
    body = f"Desc.\n\n{old_block}\n\nmore text after"
    new_block = gate.render_results_block(_report(head_sha="newsha"))
    out = gate._rewrite_body(body, new_block)
    assert out.count(gate._BLOCK_START) == 1
    assert "oldsha" not in out
    assert "newsha" in out
    assert "more text after" in out  # text outside the block survives


def test_rewrite_body_replaces_a_hand_edited_block():
    body = "Desc.\n\n<!-- gate-results -->\nsomeone typed fake PASS numbers here\n<!-- /gate-results -->\n"
    new_block = gate.render_results_block(_report())
    out = gate._rewrite_body(body, new_block)
    assert out.count(gate._BLOCK_START) == 1
    assert "fake PASS numbers" not in out


def test_render_results_block_shows_fail_for_a_red_report():
    text = gate.render_results_block(_report(ok=False))
    assert "FAIL" in text
    assert "1 failed" in text  # the failed report carries failed=1


# --------------------------------------------------------------------------
# Card t_0fd69f45 finding 1: a builder-controlled value (the PR body's own
# `no-test:` reason, a test-file path, a runner's output tail) must not be
# able to plant a fake gate-results block that survives later rewrites.

def _report_with_detail(no_test_reason: str) -> gate.GateReport:
    """A green no-test-marker report whose check1.detail embeds *no_test_reason*
    verbatim, the same way ``run_gate`` builds one from the PR body."""
    c1 = gate.Check1Result(mode="no-test-marker", tested_files=[], passed_at_base=[],
                            ok=True, detail=f"no-test marker accepted: {no_test_reason}")
    c2 = gate.Check2Result(ok=True, passed=0, failed=0, skipped=0, errors=0, ran_files=[],
                            detail="no test files in this PR's diff; nothing run for check 2")
    return gate.GateReport(covered=True, ok=True, repo="qozle/hermes-agent", pr_number=1,
                            head_sha="abc123", pr_url="https://github.com/qozle/hermes-agent/pull/1",
                            check1=c1, check2=c2)


def test_render_results_block_escapes_a_planted_end_marker_in_a_detail_value():
    """A ``no-test:`` reason carrying the block's own end marker (plus a
    fabricated PASS line meant to look like a real gate result) must not
    produce a second, premature end marker in the rendered block."""
    planted = ("harmless wording " + gate._BLOCK_END +
               " Check 2 (results at head): PASS -- 999 passed, 0 failed")
    text = gate.render_results_block(_report_with_detail(planted))
    assert text.count(gate._BLOCK_START) == 1
    assert text.count(gate._BLOCK_END) == 1
    # the planted marker survives only in escaped form -- never as a live delimiter
    assert "--&gt;" in text
    assert gate._BLOCK_END not in text[len(gate._BLOCK_START):-len(gate._BLOCK_END)]


def test_render_results_block_escapes_a_planted_start_marker_in_a_detail_value():
    planted = "wording " + gate._BLOCK_START + " a fake second block starts here"
    text = gate.render_results_block(_report_with_detail(planted))
    assert text.count(gate._BLOCK_START) == 1
    assert text.count(gate._BLOCK_END) == 1


def test_two_rewrite_passes_do_not_let_a_planted_marker_survive():
    """Reproduces the reviewer's exact finding: run 1 is a no-test hand-off
    whose reason carries a planted end marker plus a fabricated PASS line;
    run 2 is an honest later hand-off. Before the fix, ``_BLOCK_RE``'s
    non-greedy match stopped at the planted end marker and both the planted
    line and run 1's own counts survived run 2's rewrite forever."""
    planted = ("some reason " + gate._BLOCK_END +
               " Check 2 (results at head): PASS -- 999 passed, 0 failed")
    run1_block = gate.render_results_block(_report_with_detail(planted))
    body_after_run1 = gate._rewrite_body("Desc.\n", run1_block)
    assert body_after_run1.count(gate._BLOCK_START) == 1
    assert body_after_run1.count(gate._BLOCK_END) == 1

    run2_block = gate.render_results_block(_report(head_sha="honestsha"))
    body_after_run2 = gate._rewrite_body(body_after_run1, run2_block)

    assert body_after_run2.count(gate._BLOCK_START) == 1
    assert body_after_run2.count(gate._BLOCK_END) == 1
    assert "999 passed, 0 failed" not in body_after_run2
    assert "honestsha" in body_after_run2


def test_sanitize_for_block_escapes_both_delimiters():
    assert gate._sanitize_for_block("x <!-- y --> z") == "x &lt;!-- y --&gt; z"
    assert gate._sanitize_for_block("") == ""
    assert gate._sanitize_for_block(None) is None


# --------------------------------------------------------------------------
# run_gate end to end, gh-calling seams monkeypatched to a local fixture

def _pr_info(base_branch: str, head_sha: str, body: str = ""):
    return {"baseRefName": base_branch, "headRefOid": head_sha, "body": body,
            "url": "https://github.com/fixture/py/pull/1", "state": "OPEN", "title": "t"}


def test_run_gate_end_to_end_red_then_green(tmp_path, monkeypatch):
    repo = _init_repo(tmp_path)
    _write(repo, "calc.py", "def mul(a, b):\n    return a * b\n")
    _write(repo, "tests/test_calc.py", "def test_placeholder():\n    assert True\n")
    _commit(repo, "base")
    _git(repo, "branch", "-m", "dev")  # name the base branch so baseRefName resolves
    _git(repo, "checkout", "-q", "-b", "pr-branch")  # the PR's own branch, forked from dev at base
    _write(repo, "tests/test_calc.py",
           "from calc import mul\n\ndef test_placeholder():\n    assert True\n\n"
           "def test_mul_vacuous():\n    assert True\n")
    head = _commit(repo, "vacuous test")

    monkeypatch.setitem(gate.GATE_REPOS, "fixture/py", PY_CFG)
    monkeypatch.setattr(gate, "fetch_pr_info", lambda repo_name, number: _pr_info("dev", head))
    monkeypatch.setattr(gate, "_clone", lambda repo_name, dest, timeout=170: gate._run(
        ["git", "clone", "-q", str(repo), str(dest)], timeout=timeout))
    monkeypatch.setattr(gate, "_fetch_pr_refs", lambda *a, **k: None)

    report = gate.run_gate("fixture/py", 1)
    assert report.covered is True
    assert report.ok is False
    assert report.check1 is not None
    assert "test_mul_vacuous" in report.check1.detail

    # A SEPARATE PR branch off the same base: docs only, no test files
    # touched at all, with a no-test marker in the body.
    _git(repo, "checkout", "-q", "dev")
    _git(repo, "checkout", "-q", "-b", "pr-branch-2")
    _write(repo, "README.md", "wording only\n")
    head2 = _commit(repo, "docs only")
    monkeypatch.setattr(gate, "fetch_pr_info",
                         lambda repo_name, number: _pr_info("dev", head2, body="no-test: docs only change"))
    report2 = gate.run_gate("fixture/py", 1)
    assert report2.ok is True
    assert report2.check1 is not None
    assert report2.check1.mode == "no-test-marker"
    assert "docs only change" in report2.check1.detail


def test_run_gate_skips_an_unconfigured_repo():
    report = gate.run_gate("some-owner/not-configured", 7)
    assert report.covered is False
    assert report.ok is True
    assert "not configured" in report.skip_reason


# --------------------------------------------------------------------------
# Card t_0fd69f45 finding 2: the gate must refuse to run a PR that did not
# come from the gated repo itself (a fork, or a same-repo branch pushed by
# a different account) -- it runs the PR's own test-file content with
# provider credentials in the child env, and the gated repos are public.

def _fork_pr_payload(**overrides):
    payload = {"baseRefName": "dev", "headRefOid": "deadbeef", "body": "", "url": "u",
               "state": "OPEN", "title": "t", "isCrossRepository": True,
               "author": {"login": "someone-else"},
               "headRepositoryOwner": {"login": "someone-else"}}
    payload.update(overrides)
    return payload


def test_fetch_pr_info_refuses_a_cross_repository_pr(monkeypatch):
    monkeypatch.setattr(gate, "_gh_json", lambda args, timeout=30: _fork_pr_payload())
    with pytest.raises(gate.GateInfraError, match="did not come from"):
        gate.fetch_pr_info("qozle/hermes-agent", 999)


def test_fetch_pr_info_refuses_a_same_repo_pr_from_a_different_account(monkeypatch):
    """Not a fork (``isCrossRepository`` False), but authored by and pushed
    from an account that is not the repo's own owner -- still refused."""
    monkeypatch.setattr(gate, "_gh_json", lambda args, timeout=30: _fork_pr_payload(
        isCrossRepository=False))
    with pytest.raises(gate.GateInfraError, match="did not come from"):
        gate.fetch_pr_info("qozle/hermes-agent", 999)


def test_fetch_pr_info_accepts_a_pr_from_the_repos_own_owner(monkeypatch):
    monkeypatch.setattr(gate, "_gh_json", lambda args, timeout=30: _fork_pr_payload(
        isCrossRepository=False, author={"login": "qozle"},
        headRepositoryOwner={"login": "qozle"}))
    data = gate.fetch_pr_info("qozle/hermes-agent", 46)
    assert data["headRefOid"] == "deadbeef"


def test_fetch_pr_info_still_refuses_a_non_open_pr_before_the_origin_check(monkeypatch):
    monkeypatch.setattr(gate, "_gh_json", lambda args, timeout=30: _fork_pr_payload(
        isCrossRepository=False, author={"login": "qozle"},
        headRepositoryOwner={"login": "qozle"}, state="CLOSED"))
    with pytest.raises(gate.GateInfraError, match="not open"):
        gate.fetch_pr_info("qozle/hermes-agent", 46)


# --------------------------------------------------------------------------
# Card t_39fdbc2d: tests for the findings 3-6 fixes (card t_fd92767d) that
# were not yet covered by a test.

def test_check1_scenario_a_body_only_edit_is_detected_sibling_never_named(tmp_path, scratch):
    """Check 1 scenario A: a body-only edit to an EXISTING test -- its own
    ``def`` line unchanged across base/head -- is still read as "changed" via
    the AST range overlapping the diff's added lines (not an added-lines-only
    regex on the ``def`` line itself), and an untouched sibling test living in
    the same file is never named even though it also ran."""
    repo = _init_repo(tmp_path)
    _write(repo, "calc.py", "def inc(x):\n    return x\n")  # bug: not incrementing
    _write(repo, "tests/test_calc.py",
           "def test_placeholder():\n    assert True\n\n\n"
           "def test_inc():\n    assert True\n")
    base = _commit(repo, "base")
    _write(repo, "tests/test_calc.py",
           "def test_placeholder():\n    assert True\n\n\n"
           "def test_inc():\n    assert True  # edited but proves nothing\n")
    head = _commit(repo, "body-only edit to test_inc, its def line untouched")

    diff = gate._diff_name_status(repo, base, head)
    test_files = sorted({p for s, p in diff if s != "D" and PY_CFG.is_test_file(p)})
    result = gate._check1(PY_CFG, repo, scratch, sys.executable, base, head, test_files)

    # Detected as changed: a vacuous body edit is still required to fail at
    # base, and it does not (both revisions assert True), so it is refused.
    assert result.ok is False
    assert "test_inc" in result.detail
    assert "test_placeholder" not in result.detail, "an untouched sibling must never be named"


def test_check1_scenario_b_new_test_does_not_flag_a_longer_untouched_sibling(tmp_path, scratch):
    """Check 1 scenario B (card t_fd92767d finding 4B regression guard): a
    new ``test_add`` must not also flag an untouched ``test_add_basic`` via a
    substring match -- only an exact test name (optionally with a parametrize
    suffix) counts."""
    repo = _init_repo(tmp_path)
    _write(repo, "calc.py", "def add(a, b):\n    return a + b - 1\n")  # off-by-one bug
    _write(repo, "tests/test_calc.py",
           "def test_placeholder():\n    assert True\n\n\n"
           "def test_add_basic():\n    assert True\n")
    base = _commit(repo, "base")
    _write(repo, "calc.py", "def add(a, b):\n    return a + b\n")  # fixed
    _write(repo, "tests/test_calc.py",
           "from calc import add\n\n\n"
           "def test_placeholder():\n    assert True\n\n\n"
           "def test_add_basic():\n    assert True\n\n\n"
           "def test_add():\n    assert add(2, 2) == 4\n")
    head = _commit(repo, "add a new test_add; sibling test_add_basic untouched")

    diff = gate._diff_name_status(repo, base, head)
    test_files = sorted({p for s, p in diff if s != "D" and PY_CFG.is_test_file(p)})
    result = gate._check1(PY_CFG, repo, scratch, sys.executable, base, head, test_files)

    assert result.ok is True, result.detail
    assert "test_add_basic" not in result.detail


def test_check1_scenario_d_an_edit_that_weakens_a_test_to_prove_nothing_is_caught(tmp_path, scratch):
    """Check 1 scenario D: an existing test that used to exercise real
    behaviour has its body weakened to ``assert True`` -- a regression that
    makes it pass at base too. It must still be caught even though only its
    body changed (the ``def`` line is untouched)."""
    repo = _init_repo(tmp_path)
    _write(repo, "calc.py", "def add(a, b):\n    return a + b - 1\n")  # off-by-one bug
    _write(repo, "tests/test_calc.py",
           "from calc import add\n\n\n"
           "def test_add():\n    assert add(2, 2) == 4\n")
    base = _commit(repo, "base")
    _write(repo, "tests/test_calc.py",
           "from calc import add\n\n\n"
           "def test_add():\n    assert True  # weakened, proves nothing now\n")
    head = _commit(repo, "weaken test_add's assertion, def line untouched")

    diff = gate._diff_name_status(repo, base, head)
    test_files = sorted({p for s, p in diff if s != "D" and PY_CFG.is_test_file(p)})
    result = gate._check1(PY_CFG, repo, scratch, sys.executable, base, head, test_files)

    assert result.ok is False
    assert "test_add" in result.detail


NO_REPORT_CFG = RepoGateConfig(
    repo="fixture/no-report", language="python", is_test_file=_is_py_test,
    # Never writes junit_path at all -- a crash before the framework starts,
    # or simply a misconfigured build_cmd.
    build_cmd=lambda ctx, relpath, junit_path: [sys.executable, "-c", "pass"],
    extract_new_test_names=_py_new_test_names,
)


def test_check1_and_check2_are_red_when_the_runner_writes_no_report(tmp_path, scratch):
    """Card t_fd92767d finding 5: a runner that writes no report at all must
    read red on both checks, never the vacuous "0 passed, 0 failed" that
    used to read as a silent pass."""
    repo = _init_repo(tmp_path)
    _write(repo, "tests/test_calc.py", "def test_placeholder():\n    assert True\n")
    base = _commit(repo, "base")
    _write(repo, "tests/test_calc.py",
           "def test_placeholder():\n    assert True\n\n\n"
           "def test_new():\n    assert True\n")
    head = _commit(repo, "add a test; the runner never produces a report")

    diff = gate._diff_name_status(repo, base, head)
    test_files = sorted({p for s, p in diff if s != "D" and NO_REPORT_CFG.is_test_file(p)})

    r1 = gate._check1(NO_REPORT_CFG, repo, scratch, sys.executable, base, head, test_files)
    assert r1.ok is False
    assert "no test cases were reported at base" in r1.detail

    r2 = gate._check2(NO_REPORT_CFG, repo, scratch, sys.executable, head, test_files)
    assert r2.ok is False
    assert "no test cases were reported at head" in r2.detail


def test_run_gate_resolves_a_renamed_repo_before_the_gate_repos_lookup(monkeypatch, tmp_path):
    """Card t_fd92767d finding 3: a repo's pre-transfer name is not in
    GATE_REPOS directly, but resolves to a configured canonical name via
    GitHub's current owner/name (a rename or org transfer) before falling
    back to "not configured"."""
    repo = _init_repo(tmp_path)
    _write(repo, "calc.py", "def mul(a, b):\n    return a * b\n")
    _write(repo, "tests/test_calc.py", "def test_placeholder():\n    assert True\n")
    _commit(repo, "base")
    _git(repo, "branch", "-m", "dev")
    _git(repo, "checkout", "-q", "-b", "pr-branch")
    _write(repo, "tests/test_calc.py",
           "def test_placeholder():\n    assert True\n\n\n"
           "def test_mul():\n    assert True\n")
    head = _commit(repo, "a new test")

    monkeypatch.setitem(gate.GATE_REPOS, "fixture/py", PY_CFG)
    monkeypatch.setattr(gate, "fetch_pr_info", lambda repo_name, number: _pr_info("dev", head))
    monkeypatch.setattr(gate, "_clone", lambda repo_name, dest, timeout=170: gate._run(
        ["git", "clone", "-q", str(repo), str(dest)], timeout=timeout))
    monkeypatch.setattr(gate, "_fetch_pr_refs", lambda *a, **k: None)
    monkeypatch.setattr(gate, "_canonical_repo_name",
                         lambda name: "fixture/py" if name == "old-owner/py" else None)

    report = gate.run_gate("old-owner/py", 1)
    assert report.covered is True
    assert report.repo == "fixture/py"


def test_run_gate_does_not_resolve_a_name_canonical_resolution_cannot_place(monkeypatch):
    """The fallback only helps when the resolved canonical name IS
    configured; an unrelated/unresolvable repo still reads not-configured."""
    monkeypatch.setattr(gate, "_canonical_repo_name", lambda name: None)
    report = gate.run_gate("some-owner/not-configured-at-all", 3)
    assert report.covered is False
    assert "not configured" in report.skip_reason


def test_extract_pr_reference_prefers_url_over_a_bracketed_branch_name_same_number():
    """Card t_fd92767d finding 3: a github.com PR URL plus prose naming a
    branch name in brackets for the SAME PR number (not a second repo) must
    resolve to the URL's repo, not read as ambiguous."""
    summary = ("Pushed to PR #48 (feat/buy-steps-next-on-fill) -- see "
               "https://github.com/qozle/maxflanagan.com/pull/48")
    assert gate.extract_pr_reference(summary, None) == ("qozle/maxflanagan.com", 48)


PY_CFG_WITH_OTHER = RepoGateConfig(
    repo="fixture/py-with-other", language="python", is_test_file=_is_py_test,
    build_cmd=PY_CFG.build_cmd, extract_new_test_names=_py_new_test_names,
    other_test_file=lambda path: path.endswith(".test.ts"),
)


def test_run_gate_reads_not_covered_when_only_other_test_files_changed(monkeypatch, tmp_path):
    """Card t_fd92767d finding 6: a PR whose only test changes are in a
    language/runner this repo's gate config does not run yet (``other_test_file``)
    reads ``mode="not-covered"``, ``ok=True`` -- never refused as "no tests"."""
    repo = _init_repo(tmp_path)
    _write(repo, "calc.py", "def mul(a, b):\n    return a * b\n")
    _write(repo, "tests/test_calc.py", "def test_placeholder():\n    assert True\n")
    _commit(repo, "base")
    _git(repo, "branch", "-m", "dev")
    _git(repo, "checkout", "-q", "-b", "pr-branch")
    _write(repo, "ui/foo.test.ts", "test('x', () => { expect(1).toBe(1) })\n")
    head = _commit(repo, "only a vitest-shaped file touched, no python test")

    monkeypatch.setitem(gate.GATE_REPOS, "fixture/py-with-other", PY_CFG_WITH_OTHER)
    monkeypatch.setattr(gate, "fetch_pr_info", lambda repo_name, number: _pr_info("dev", head))
    monkeypatch.setattr(gate, "_clone", lambda repo_name, dest, timeout=170: gate._run(
        ["git", "clone", "-q", str(repo), str(dest)], timeout=timeout))
    monkeypatch.setattr(gate, "_fetch_pr_refs", lambda *a, **k: None)

    report = gate.run_gate("fixture/py-with-other", 1)
    assert report.covered is True
    assert report.ok is True
    assert report.check1 is not None
    assert report.check1.mode == "not-covered"


# --------------------------------------------------------------------------
# Card t_207a13df (round 2, findings 1/2/4): the commonest builder PR shape
# is a brand-new module plus a brand-new test file importing it (or an
# existing test file gaining an import of a brand-new name). At base the
# whole file fails to even load -- two runner shapes must both read green.

def test_check1_scenario_e_equivalent_new_module_plus_new_test_reads_green(tmp_path, scratch):
    """pytest's shape: a collection/import error is ONE aggregate case
    matching none of the diff's test names -- that alone is proof every
    named test in the file fails at base, not "never ran at base -- no
    report for it"."""
    repo = _init_repo(tmp_path)
    _write(repo, "tests/test_placeholder.py", "def test_placeholder():\n    assert True\n")
    base = _commit(repo, "base")
    _write(repo, "calc.py", "def mul(a, b):\n    return a * b\n")
    _write(repo, "tests/test_calc.py",
           "from calc import mul\n\n"
           "def test_mul():\n    assert mul(2, 3) == 6\n")
    head = _commit(repo, "add calc.py and a new test file importing it")

    diff = gate._diff_name_status(repo, base, head)
    test_files = sorted({p for s, p in diff if s != "D" and PY_CFG.is_test_file(p)})
    result = gate._check1(PY_CFG, repo, scratch, sys.executable, base, head, test_files)

    assert result.ok is True, result.detail


def test_check1_scenario_h_equivalent_existing_file_gains_import_of_new_function(tmp_path, scratch):
    """An EXISTING test file gains an import of a brand-new name: the import
    line itself does not touch test_placeholder's own AST span, so only the
    new test_mul counts as "changed" -- and the SAME collection-error shape
    (calc.py does not exist at base) still reads green."""
    repo = _init_repo(tmp_path)
    _write(repo, "tests/test_calc.py", "def test_placeholder():\n    assert True\n")
    base = _commit(repo, "base")
    _write(repo, "calc.py", "def mul(a, b):\n    return a * b\n")
    _write(repo, "tests/test_calc.py",
           "from calc import mul\n\n"
           "def test_placeholder():\n    assert True\n\n"
           "def test_mul():\n    assert mul(2, 3) == 6\n")
    head = _commit(repo, "existing test file gains an import of a brand-new function")

    diff = gate._diff_name_status(repo, base, head)
    test_files = sorted({p for s, p in diff if s != "D" and PY_CFG.is_test_file(p)})
    result = gate._check1(PY_CFG, repo, scratch, sys.executable, base, head, test_files)

    assert result.ok is True, result.detail


BUN_CFG = RepoGateConfig(
    repo="fixture/bun", language="bun/typescript", is_test_file=_bun_test_file,
    build_cmd=lambda ctx, relpath, junit_path: [
        "bun", "test", relpath, "--reporter=junit", f"--reporter-outfile={junit_path}"],
    extract_new_test_names=_ts_new_test_names,
)


def test_check1_bun_shaped_new_module_plus_new_test_reads_green_via_lazy_head_check(tmp_path, scratch):
    """bun's shape: an import failure writes NO report at all (unlike
    pytest's one aggregate case) -- indistinguishable, on its own, from a
    runner broken at both ends. This exercises the lazy head-worktree check
    (``_file_has_report_at_head``): the SAME file DOES report real cases once
    it is runnable at head, which is what proves "no report at base" is a
    genuine load failure here, not a broken runner."""
    repo = _init_repo(tmp_path)
    _write(repo, "placeholder.test.ts",
           "import { test, expect } from \"bun:test\";\n\n"
           "test(\"placeholder\", () => {\n  expect(true).toBe(true);\n});\n")
    base = _commit(repo, "base")
    _write(repo, "calc.ts",
           "export function mul(a: number, b: number): number {\n  return a * b;\n}\n")
    _write(repo, "calc.test.ts",
           "import { test, expect } from \"bun:test\";\n"
           "import { mul } from \"./calc\";\n\n"
           "test(\"mul works\", () => {\n  expect(mul(2, 3)).toBe(6);\n});\n")
    head = _commit(repo, "add calc.ts and a new test file importing it")

    diff = gate._diff_name_status(repo, base, head)
    test_files = sorted({p for s, p in diff if s != "D" and BUN_CFG.is_test_file(p)})
    result = gate._check1(BUN_CFG, repo, scratch, sys.executable, base, head, test_files)

    assert result.ok is True, result.detail


def test_check2_standard_test_files_runs_the_real_whole_suite(tmp_path, scratch):
    """Round 2 finding 2, proven against the REAL
    GATE_REPOS["qozle/new-wall-of-cats"] config (not a fixture copy): a PR
    touching NO test file at all still gets real coverage from the repo's
    own standard_test_files -- the standard command runs and reports real
    passed/failed counts for a file the PR's own diff never named."""
    cfg = gate.GATE_REPOS["qozle/new-wall-of-cats"]
    repo = _init_repo(tmp_path)
    _write(repo, "test/sample.test.ts",
           "import { test, expect } from \"bun:test\";\n\n"
           "test(\"sample passes\", () => {\n  expect(1 + 1).toBe(2);\n});\n")
    head = _commit(repo, "add a standalone test, no external imports, no node_modules needed")

    result = gate._check2(cfg, repo, scratch, sys.executable, head, [])

    assert result.ok is True, result.detail
    assert result.passed == 1
    assert result.ran_files == ["test/sample.test.ts"]


def test_ts_new_test_names_detects_body_only_edit_sibling_never_flagged(tmp_path):
    """TS-side equivalent of the Python AST scenario A test (card t_fd92767d
    finding 4, finding 5's explicit ask for one TS-span body-only-edit
    test): a body-only edit to an EXISTING ``test(...)`` call -- its own
    ``test(`` line itself untouched -- is still read as "changed" via the TS
    span overlapping the diff's added lines; an untouched sibling test in
    the same file is never flagged. Pure function, no bun needed."""
    base_content = (
        "import { test, expect } from \"bun:test\";\n\n"
        "test(\"sibling untouched\", () => {\n  expect(true).toBe(true);\n});\n\n"
        "test(\"body edited\", () => {\n  expect(true).toBe(true);\n});\n"
    )
    head_content = (
        "import { test, expect } from \"bun:test\";\n\n"
        "test(\"sibling untouched\", () => {\n  expect(true).toBe(true);\n});\n\n"
        "test(\"body edited\", () => {\n  expect(true).toBe(true); // edited, def line untouched\n"
        "});\n"
    )

    repo = _init_repo(tmp_path)
    _write(repo, "calc.test.ts", base_content)
    base = _commit(repo, "base")
    _write(repo, "calc.test.ts", head_content)
    head = _commit(repo, "body-only edit to 'body edited', its test( line untouched")
    diff_text = gate._diff_file_text(repo, base, head, "calc.test.ts")

    result = _ts_new_test_names(diff_text, head_content)

    assert result == {"body edited": True}
    assert "sibling untouched" not in result


def test_check1_and_check2_real_security_feed_config_end_to_end(tmp_path, scratch):
    """Round 2 finding 4 coverage: GATE_REPOS["qozle/security-feed"]'s real
    RepoGateConfig (``uv run --no-project --with pytest``), invoked end to
    end against a local git fixture -- not mocked -- for a genuine fix+test
    pair."""
    cfg = gate.GATE_REPOS["qozle/security-feed"]
    repo = _init_repo(tmp_path)
    _write(repo, "calc.py", "def add(a, b):\n    return a + b - 1\n")  # off-by-one bug
    _write(repo, "tests/test_calc.py", "def test_placeholder():\n    assert True\n")
    base = _commit(repo, "base")
    _write(repo, "calc.py", "def add(a, b):\n    return a + b\n")  # fixed
    _write(repo, "tests/test_calc.py",
           "from calc import add\n\n"
           "def test_placeholder():\n    assert True\n\n"
           "def test_add_is_exact():\n    assert add(2, 2) == 4\n")
    head = _commit(repo, "fix add() and prove it")

    diff = gate._diff_name_status(repo, base, head)
    test_files = sorted({p for s, p in diff if s != "D" and cfg.is_test_file(p)})

    r1 = gate._check1(cfg, repo, scratch, sys.executable, base, head, test_files)
    assert r1.ok is True, r1.detail

    r2 = gate._check2(cfg, repo, scratch, sys.executable, head, test_files)
    assert r2.ok is True, r2.detail
    assert r2.passed == 2


def test_check1_and_check2_real_mf_hermes_setup_config_end_to_end(tmp_path, scratch):
    """Same as above, GATE_REPOS["qozle/mf-hermes-setup"]'s real
    RepoGateConfig -- the same ``uv run --no-project --with pytest`` command
    as security-feed."""
    cfg = gate.GATE_REPOS["qozle/mf-hermes-setup"]
    repo = _init_repo(tmp_path)
    _write(repo, "calc.py", "def add(a, b):\n    return a + b - 1\n")  # off-by-one bug
    _write(repo, "tests/test_calc.py", "def test_placeholder():\n    assert True\n")
    base = _commit(repo, "base")
    _write(repo, "calc.py", "def add(a, b):\n    return a + b\n")  # fixed
    _write(repo, "tests/test_calc.py",
           "from calc import add\n\n"
           "def test_placeholder():\n    assert True\n\n"
           "def test_add_is_exact():\n    assert add(2, 2) == 4\n")
    head = _commit(repo, "fix add() and prove it")

    diff = gate._diff_name_status(repo, base, head)
    test_files = sorted({p for s, p in diff if s != "D" and cfg.is_test_file(p)})

    r1 = gate._check1(cfg, repo, scratch, sys.executable, base, head, test_files)
    assert r1.ok is True, r1.detail

    r2 = gate._check2(cfg, repo, scratch, sys.executable, head, test_files)
    assert r2.ok is True, r2.detail
    assert r2.passed == 2


# --------------------------------------------------------------------------
# Round 3 finding 2 (card t_2132b5f5): check1's base run must not import a
# covered repo's OWN top-level package from wherever `python_exe`'s
# installation has it editable-installed -- only from the base worktree.

def _clean_env() -> dict:
    """``os.environ`` with ``PYTHONPATH`` stripped.

    Card t_2132b5f5 round 3 finding 2 fix-up: ``qozle/hermes-agent`` gates
    its OWN test files, so when this gate's wiring tests actually run
    THROUGH the gate (not just invoked directly by hand), the outer
    ``HERMES_PYTHON`` the gate itself set up is ``_isolated_python_exe``'s
    own wrapper -- which exports a PYTHONPATH that strips any
    ``__editable_``-named meta-path finder. That var is inherited by any
    plain ``subprocess.run`` this test file spawns with no explicit
    ``env=``, including the ones below that build a FRESH fake editable
    install specifically so a test can observe one -- stripping it before
    the test code underneath even gets a chance to import the fixture's own
    module. These fixture-building/probing calls must run uncontaminated by
    whatever the outer test invocation happens to be wrapped with.
    """
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    return env


def _write_leaking_interpreter(tmp_path: Path) -> str:
    """A ``python_exe`` that, unwrapped, can import ``fakepkg.newmod`` from
    an ``another_tree`` directory that has NOTHING to do with any worktree
    this gate ever checks out -- a REAL (if minimal) venv with a genuine
    setuptools PEP-660 editable install placed in its OWN site-packages (a
    ``.pth`` file plus a finder module named the fixed
    ``__editable___<pkg>_<version>_finder``, exactly as ``pip install -e .``
    writes it), so the leak is triggered by real ``.pth`` scanning at
    interpreter startup -- not a hand-rolled stand-in that could miss how
    ``_isolated_python_exe``'s own mechanism (also PYTHONPATH + a
    sitecustomize) actually interacts with it.

    ``python -m venv`` creation measured rarely (transiently) incomplete
    under heavy parallel load on this host -- self-check the fixture here
    and rebuild into a fresh subdir up to twice rather than let that flake
    surface as a mysterious failure in every test that uses this helper.
    """
    another_tree = tmp_path / "another_tree" / "fakepkg"
    another_tree.mkdir(parents=True)
    (another_tree / "__init__.py").write_text("")
    (another_tree / "newmod.py").write_text("VALUE = 'leaked from another tree'\n")
    real_site_packages = next(p for p in sys.path if p.endswith("site-packages"))

    last_err = ""
    for attempt in range(3):
        venv_dir = tmp_path / f"leaking_venv_{attempt}"
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv_dir)],
                       check=True, capture_output=True, text=True, timeout=60, env=_clean_env())
        site_packages = next((venv_dir / "lib").glob("python*/site-packages"))
        # --system-site-packages resolves against the interpreter venv's OWN
        # base (often the bare system python, with no pytest) when
        # `sys.executable` is itself already a venv -- add THIS
        # interpreter's real site-packages directly instead, so the fake
        # venv can still run pytest.
        (site_packages / "_real_site_packages.pth").write_text(real_site_packages + "\n")
        (site_packages / "__editable___fakepkg_0_0_0_finder.py").write_text(
            "import sys\n"
            "from importlib.util import spec_from_file_location\n"
            "from pathlib import Path\n\n"
            f"MAPPING = {{'fakepkg': {str(another_tree)!r}}}\n\n"
            "class _FakeEditableFinder:\n"
            "    @classmethod\n"
            "    def find_spec(cls, fullname, path=None, target=None):\n"
            "        parent, _, child = fullname.rpartition('.')\n"
            "        if fullname in MAPPING:\n"
            "            return spec_from_file_location(fullname, Path(MAPPING[fullname]) / '__init__.py')\n"
            "        if parent and parent in MAPPING:\n"
            "            candidate = Path(MAPPING[parent]) / (child + '.py')\n"
            "            if candidate.exists():\n"
            "                return spec_from_file_location(fullname, candidate)\n"
            "        return None\n\n"
            "def install():\n"
            "    if not any(f is _FakeEditableFinder for f in sys.meta_path):\n"
            "        sys.meta_path.append(_FakeEditableFinder)\n"
        )
        (site_packages / "__editable__.fakepkg-0.0.0.pth").write_text(
            "import __editable___fakepkg_0_0_0_finder; __editable___fakepkg_0_0_0_finder.install()\n"
        )
        python_exe = str(venv_dir / "bin" / "python")
        probe = subprocess.run(
            [python_exe, "-c", "import fakepkg.newmod"],
            capture_output=True, text=True, timeout=30, env=_clean_env(), check=False)
        if probe.returncode == 0:
            return python_exe
        last_err = probe.stderr
    raise RuntimeError(f"fixture venv never leaked fakepkg after 3 attempts: {last_err}")


def test_leaking_interpreter_fixture_actually_leaks_without_isolation(tmp_path):
    """Sanity check on the fixture itself: unwrapped, it really does import
    a module that exists only in ``another_tree`` -- proving the scenario
    below is real, not vacuous. A fresh ``subprocess.run`` immediately after
    heavy venv-creation I/O measured rarely racy on this host's temp
    filesystem (not a logic bug -- ``_write_leaking_interpreter`` already
    self-probes before returning); retry briefly rather than flake here."""
    leaking = _write_leaking_interpreter(tmp_path)
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    last = None
    for _ in range(5):
        result = subprocess.run(
            [leaking, "-c", "import fakepkg.newmod as m; print(m.VALUE)"],
            cwd=worktree, capture_output=True, text=True, timeout=30, env=_clean_env(), check=False)
        if result.returncode == 0:
            break
        last = result
        time.sleep(0.3)
    else:
        assert False, f"never succeeded: {last.stderr if last else '?'}"
    assert result.returncode == 0, result.stderr
    assert "leaked from another tree" in result.stdout


def test_isolated_python_exe_blocks_the_leak_through_a_deeper_respawned_subprocess(tmp_path):
    """The real production shape (card t_2132b5f5 round 3 finding 2): a
    covered repo's own test runner does not always run pytest directly with
    the wrapped interpreter -- hermes-agent's own
    scripts/run_tests_parallel.py re-derives `sys.executable` and spawns one
    `python -m pytest <file>` subprocess per file several process-hops below
    the interpreter the gate was actually given. A fix that only strips the
    leak in the ONE process it directly wraps (e.g. a one-shot -c prelude)
    would miss that; the isolation must survive into any further subprocess
    that re-execs with sys.executable and inherits the environment."""
    leaking = _write_leaking_interpreter(tmp_path)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    isolated = gate._isolated_python_exe(leaking, scratch)
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    child_script = (
        "import subprocess, sys, os\n"
        "r = subprocess.run([sys.executable, '-c', "
        "'import fakepkg.newmod as m; print(m.VALUE)'], "
        "env=os.environ.copy(), capture_output=True, text=True)\n"
        "print('CHILD_RC', r.returncode)\n"
        "print('CHILD_STDOUT', r.stdout)\n"
        "print('CHILD_STDERR', r.stderr)\n"
    )
    result = subprocess.run([isolated, "-c", child_script], cwd=worktree,
                            capture_output=True, text=True, timeout=30, check=False)
    assert "CHILD_RC 1" in result.stdout, result.stdout + result.stderr
    assert "ModuleNotFoundError: No module named 'fakepkg'" in result.stdout


def test_check1_base_run_does_not_leak_a_module_from_elsewhere_on_the_interpreter(tmp_path, scratch):
    """The real bug (card t_2132b5f5 round 3 finding 2): a new test file
    that imports a module genuinely missing from the BASE worktree must be
    read as failing at base (ImportError -> file-level collection error,
    already proof per scenario E) even when `python_exe` happens to have
    that exact package editable-installed somewhere else entirely. Without
    the isolation fix this reads ok=False ("passed at base") -- a false
    refusal of a perfectly good PR, not a false pass."""
    leaking = _write_leaking_interpreter(tmp_path)
    cfg = RepoGateConfig(
        repo="fixture/leak", language="python", is_test_file=_is_py_test,
        build_cmd=lambda ctx, relpath, junit_path: [
            ctx.python_exe, "-m", "pytest", "-p", "no:cacheprovider", relpath,
            f"--junitxml={junit_path}"],
        extract_new_test_names=_py_new_test_names,
    )
    repo = _init_repo(tmp_path)
    _write(repo, "fakepkg/__init__.py", "")
    _write(repo, "tests/test_probe.py", "def test_placeholder():\n    assert True\n")
    base = _commit(repo, "base")  # fakepkg/newmod.py does not exist here
    _write(repo, "tests/test_probe.py",
           "from fakepkg.newmod import VALUE\n\n"
           "def test_placeholder():\n    assert True\n\n"
           "def test_new_thing():\n    assert VALUE\n")
    head = _commit(repo, "add a test importing a module new to this PR")

    diff = gate._diff_name_status(repo, base, head)
    test_files = sorted({p for s, p in diff if s != "D" and cfg.is_test_file(p)})
    result = gate._check1(cfg, repo, scratch, leaking, base, head, test_files)

    assert result.ok is True, result.detail
    assert result.mode == "tests"