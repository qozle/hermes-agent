"""Hand-off gate: runs at ``kanban_request_review`` time, on the card's PR.

Max, 2026-12-19 (via the coordinator, after the two most common review
findings): "a mini self-review before the main check ... then we don't need
to open up another card and session just to do a fix for something we can
catch in like the first session." Two checks, both run here, no model calls:

1. **A new test must fail without the change.** Every test file the PR adds
   or changes is run, with its PR-head content, against the PR's BASE commit
   (the rest of the tree unchanged). Any such test that does not fail there
   proves nothing about the fix -- see ``_check1``. A test that is
   DELIBERATELY meant to stay green at both base and head -- a control
   proving the fix costs nothing on the ordinary path, the normal TDD pair
   to a red-at-base regression test -- is exempt when its own docstring or
   a comment inside its body contains the literal ``GATE: no-fail-at-base``
   (case-insensitive). This was found necessary against a REAL open PR
   during this card's build (qozle/kanban-view #90), which paired exactly
   such a control test next to its regression test; see the hand-off for
   that run's output.
2. **The PR's results section is written by the gate, not the builder.** The
   named test files are run again at the PR's head and the real counts are
   written into a ``<!-- gate-results -->`` block in the PR body -- see
   ``publish_results``. A head that moved, or a block a human edited by hand,
   is simply overwritten the next time the gate runs (every hand-off re-runs
   it from scratch; nothing here reads the previous block).

Repo coverage: only the repos listed in
``hermes_cli.kanban_handoff_gate_repos.GATE_REPOS`` are enforced
(``qozle/hermes-agent``, ``qozle/kanban-view`` backend, ``qozle/maxflanagan.com``).
Every other repo's hand-offs pass through unenforced (``GateReport.covered
is False``) -- add a ``RepoGateConfig`` entry to bring one under the gate;
no code change is needed in this module. Likewise, a hand-off whose summary
and metadata name no PR (a review-only card, a non-code card) is not gated
at all: see ``extract_pr_reference``.

The gate also only fires when the hand-off names the PR the way every
observed builder summary already does ("PR #45 (qozle/hermes-agent)" or a
full ``https://github.com/<repo>/pull/<n>`` URL) -- a builder that omits
either form from its summary and metadata slips through ungated. Hardening
that (a required structured ``metadata.pr_url``) is a follow-up, noted in
this card's hand-off, not built here -- it would need a schema change to
``kanban_request_review`` itself, which every in-flight worker session's
prompt already describes without it.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Optional

from hermes_cli.kanban_handoff_gate_repos import GATE_REPOS, GateRunContext, RepoGateConfig

_PR_URL_RE = re.compile(r"https://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/pull/(\d+)")
_PR_PROSE_RE = re.compile(r"PR\s*#(\d+)\s*\(\s*([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)")
_NO_TEST_RE = re.compile(r"(?mi)^\s*no-test:\s*(.+?)\s*$")

_BLOCK_START = "<!-- gate-results -->"
_BLOCK_END = "<!-- /gate-results -->"
_BLOCK_RE = re.compile(re.escape(_BLOCK_START) + r".*?" + re.escape(_BLOCK_END), re.DOTALL)


class GateInfraError(RuntimeError):
    """The gate itself could not finish (clone/fetch/gh/test-runner failure).

    Treated as red, same as a found defect: the point of the gate is that its
    own output is what the hand-off relies on, so an inability to produce
    that output is not a pass.
    """


# --------------------------------------------------------------------------
# PR reference / marker extraction (plain text, no model calls)

def extract_pr_reference(summary: Optional[str], metadata: Optional[dict]) -> Optional[tuple]:
    """``(owner/repo, number)`` found in ``summary`` or ``metadata``, or
    ``None`` when zero or more-than-one distinct PR is named (ambiguous is
    treated the same as absent: the gate does not guess)."""
    texts = [summary or ""]
    if metadata:
        try:
            texts.append(json.dumps(metadata, default=str))
        except (TypeError, ValueError):
            texts.append(str(metadata))
    url_found: set = set()
    prose_found: set = set()
    for text in texts:
        for m in _PR_URL_RE.finditer(text):
            url_found.add((m.group(1), int(m.group(2))))
        for m in _PR_PROSE_RE.finditer(text):
            prose_found.add((m.group(2), int(m.group(1))))
    # A github.com PR URL is structurally unambiguous (it can only name a
    # real owner/repo/pull/number); for any PR number that ALSO has a URL
    # match, a prose match naming something else for the SAME number is not
    # a second PR -- it is prose sitting next to the link, often a branch
    # name in brackets ("PR #48 (feat/buy-steps-next-on-fill)" beside the
    # real URL for #48) that a bare prose regex cannot tell from a repo
    # name. Drop it rather than calling the whole hand-off ambiguous
    # (card t_fd92767d finding 3).
    url_numbers = {number for _, number in url_found}
    prose_found = {(repo, number) for repo, number in prose_found if number not in url_numbers}
    found = url_found | prose_found
    if len(found) == 1:
        return next(iter(found))
    return None


def find_no_test_marker(body: str) -> Optional[str]:
    m = _NO_TEST_RE.search(body or "")
    return m.group(1).strip() if m else None


# --------------------------------------------------------------------------
# JUnit XML (shared by every repo config, whatever runner produced it)

@dataclass
class TestCase:
    classname: str
    name: str
    status: str  # passed | failed | error | skipped
    message: str = ""

    @property
    def id(self) -> str:
        return f"{self.classname}::{self.name}" if self.classname else self.name


def parse_junit(path: Path) -> list:
    if not path.exists():
        return []
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return []
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    cases = []
    for suite in suites:
        for tc in suite.findall("testcase"):
            status, msg = "passed", ""
            for child_tag, st in (("failure", "failed"), ("error", "error"), ("skipped", "skipped")):
                child = tc.find(child_tag)
                if child is not None:
                    status = st
                    msg = child.get("message", "") or (child.text or "")
                    break
            cases.append(TestCase(classname=tc.get("classname", ""), name=tc.get("name", ""),
                                   status=status, message=msg))
    return cases


# --------------------------------------------------------------------------
# Git / gh plumbing

def _run(argv: list, *, cwd=None, env=None, timeout=170, check=True) -> subprocess.CompletedProcess:
    try:
        result = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True,
                                 timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise GateInfraError(f"`{' '.join(str(a) for a in argv[:4])} ...` timed out after "
                              f"{timeout}s") from exc
    except OSError as exc:
        raise GateInfraError(f"`{' '.join(str(a) for a in argv[:4])} ...` could not start: {exc}") from exc
    if check and result.returncode != 0:
        tail = (result.stderr or result.stdout or "")[-2000:]
        raise GateInfraError(f"`{' '.join(str(a) for a in argv[:4])} ...` failed "
                              f"(exit {result.returncode}): {tail}")
    return result


def _gh_json(args: list, timeout=30):
    result = _run(["gh", *args], timeout=timeout)
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise GateInfraError(f"gh returned unparseable JSON for {args}: {exc}") from exc


def _pr_is_from_inside(repo: str, pr: dict) -> bool:
    """Whether *pr* (a ``gh pr view`` answer) was opened from ``repo`` itself.

    Finding 2 (card t_0fd69f45): the gate runs a PR's own test files as the
    gateway's own account, home directory intact, provider credentials in
    the child env. ``repo`` is public, so anyone can open a PR on it;
    nothing upstream of this checked where a PR actually came from. A fork
    PR trips ``isCrossRepository``; a same-repo branch pushed by a
    different account (no fork needed to open a PR that way) is caught by
    the author/head-owner login not matching the repo's own owner.
    """
    if pr.get("isCrossRepository"):
        return False
    owner = repo.split("/", 1)[0].lower()
    author_login = ((pr.get("author") or {}).get("login") or "").lower()
    head_owner_login = ((pr.get("headRepositoryOwner") or {}).get("login") or "").lower()
    if author_login and author_login != owner:
        return False
    if head_owner_login and head_owner_login != owner:
        return False
    return True


def fetch_pr_info(repo: str, number: int) -> dict:
    data = _gh_json(["pr", "view", str(number), "-R", repo,
                      "--json", "baseRefName,headRefOid,body,url,state,title,"
                                "isCrossRepository,author,headRepositoryOwner"])
    if data.get("state") != "OPEN":
        raise GateInfraError(f"PR #{number} on {repo} is not open (state={data.get('state')})")
    if not _pr_is_from_inside(repo, data):
        raise GateInfraError(
            f"PR #{number} on {repo} did not come from {repo} itself (cross-repository, or its "
            "author/head owner is not the repo's own owner) -- the gate refuses to run an "
            "outside PR's code")
    return data


def _clone(repo: str, dest: Path, timeout=170) -> None:
    _run(["git", "clone", "-q", "--filter=blob:none", "--no-tags",
          f"https://github.com/{repo}.git", str(dest)], timeout=timeout)


def _fetch_pr_refs(dest: Path, base_branch: str, head_sha: str, number: int, timeout=120) -> None:
    _run(["git", "fetch", "-q", "origin", base_branch,
          f"pull/{number}/head:refs/gate/pr-{number}"], cwd=dest, timeout=timeout)
    # The PR ref above already carries head_sha in the usual case; this is a
    # fallback for a head that moved between fetching the PR's metadata and
    # fetching its ref (a push landing mid-gate-run), so merge-base/diff
    # below always have the exact commit gh just reported.
    _run(["git", "fetch", "-q", "origin", head_sha], cwd=dest, timeout=timeout, check=False)


def _merge_base(dest: Path, base_branch: str, head_sha: str) -> str:
    result = _run(["git", "merge-base", f"origin/{base_branch}", head_sha], cwd=dest, timeout=30)
    return result.stdout.strip()


def _diff_name_status(dest: Path, base: str, head: str) -> list:
    result = _run(["git", "diff", "--name-status", "--no-renames", f"{base}...{head}"],
                   cwd=dest, timeout=60)
    out = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        status, _, path = line.partition("\t")
        out.append((status[0], path))
    return out


def _diff_file_text(dest: Path, base: str, head: str, path: str) -> str:
    result = _run(["git", "diff", "-U0", "--no-renames", f"{base}...{head}", "--", path],
                   cwd=dest, timeout=30)
    return result.stdout


def _show_file(dest: Path, ref: str, path: str) -> bytes:
    result = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=dest, capture_output=True,
                             timeout=30, check=False)
    if result.returncode != 0:
        raise GateInfraError(f"git show {ref}:{path} failed: "
                              f"{result.stderr.decode(errors='replace')[:500]}")
    return result.stdout


def _worktree_add(dest: Path, path: Path, commit: str, timeout=60) -> None:
    _run(["git", "worktree", "add", "--detach", "-q", str(path), commit], cwd=dest, timeout=timeout)


def _worktree_remove(dest: Path, path: Path) -> None:
    subprocess.run(["git", "worktree", "remove", "--force", str(path)], cwd=dest,
                    capture_output=True, timeout=60, check=False)


# --------------------------------------------------------------------------
# The two checks

@dataclass
class Check1Result:
    mode: str  # tests | no-test-marker | no-tests
    tested_files: list
    passed_at_base: list  # offending testcase ids that did not fail at base
    ok: bool
    detail: str


@dataclass
class Check2Result:
    ok: bool
    passed: int
    failed: int
    skipped: int
    errors: int
    ran_files: list
    detail: str


@dataclass
class _FileRun:
    """One test file's subprocess result: the parsed cases (possibly empty),
    plus the runner's own exit code and output tail -- carried so a "no
    report" line can say WHY, not just that it happened (card t_31caf1fc
    round 2 finding 1: a bare "no report" line gave a builder nothing to
    act on when the real cause was a refused pytest.ini)."""

    cases: list
    returncode: int
    tail: str


def _tail_of(text: str, limit: int = 500) -> str:
    """The last `limit` characters of `text`, collapsed to one line (a PR
    body / tool_error string is not a terminal, so a multi-line traceback
    reads better folded than wrapped)."""
    if not text:
        return "(no output)"
    flat = " ".join(text.strip().split())
    return flat[-limit:]


_ISOLATE_SITECUSTOMIZE = '''"""Card t_2132b5f5 round 3 finding 2: strip any setuptools PEP-660
editable-install meta-path finder (a class whose defining module is the
fixed `pip install -e .` name `__editable___<pkg>_<version>_finder`) at
EVERY interpreter startup this PYTHONPATH entry reaches -- see
_isolated_python_exe for why this has to be a real sitecustomize (found
and auto-imported by every subsequent `python`/`python -m pytest`, not
just the one process our own wrapper directly execs).
"""
import sys
sys.meta_path[:] = [
    f for f in sys.meta_path
    if not str(getattr(f, "__module__", "")).startswith("__editable_")
]
'''

_ISOLATE_WRAPPER = """#!/bin/sh
# Card t_2132b5f5: re-adds PYTHONPATH (and so the sitecustomize above) onto
# a real interpreter invocation that a covered repo's own test runner may
# have stripped via `env -i` (hermes-agent's scripts/run_tests.sh) -- see
# _isolated_python_exe. Exported here, not passed as a separate env entry,
# so it SURVIVES every further subprocess that runner spawns with
# `sys.executable` directly (env dict inheritance, not this script being
# re-invoked) -- the leak this fixes happens several process-hops deep.
export PYTHONPATH="{isolate_dir}${{PYTHONPATH:+:$PYTHONPATH}}"
exec "{python_exe}" "$@"
"""


def _isolated_python_exe(python_exe: str, scratch: Path) -> str:
    """Wrap ``python_exe`` so every test-file subprocess run with it --
    and every FURTHER subprocess IT spawns with ``sys.executable`` directly
    (a covered repo's own test runner routinely re-execs itself that way,
    e.g. hermes-agent's ``scripts/run_tests_parallel.py`` forking one
    ``python -m pytest <file>`` per file) -- imports a covered repo's OWN
    top-level packages (``hermes_cli``, ``tools``, ...) only from the
    worktree it is actually running in, never from wherever ``python_exe``'s
    own installation has them editable-installed.

    Card t_2132b5f5 round 3 finding 2: the gate's own interpreter (whatever
    ``run_gate`` is called with, normally the live installation's venv) is
    itself an editable install of hermes-agent's packages. A test file at
    BASE that imports a brand-new submodule (one the PR adds) should fail to
    import there -- but setuptools' PEP 660 editable finder ignores the
    parent package's real ``__path__`` (the base worktree) on a miss and
    retries its own fixed install-time mapping, finding the submodule at
    wherever that install points instead, in production the live
    installation, which can carry local commits ahead of dev. The import
    then succeeds and the test runs normally instead of hitting the
    file-level collection error check1 already treats as proof-of-base-
    failure -- most such tests exercise stable behaviour of the real module
    and simply pass, which check1 reads as "passed at base" (offending) on
    EVERY one of them: a false refusal of an otherwise-good PR, not a false
    pass. Measured reproduction and fix proof: this card's hand-off.

    A PYTHONPATH env var alone does not survive every covered repo's own
    test runner (hermes-agent's ``scripts/run_tests.sh`` re-execs under
    ``env -i``, dropping anything not on its own allowlist) -- so this
    wrapper re-adds it itself, inside the already-hermetic environment,
    right before exec'ing the real interpreter. From there it travels
    exactly like any other env var: every further subprocess that
    interpreter (or anything it spawns) starts inherits it via normal
    ``env=os.environ.copy()``-style propagation, which is what reaches the
    actual per-file pytest subprocess a multi-hop runner forks several
    levels down -- a one-shot ``-c`` prelude applied only to the directly
    wrapped process does not reach that deep, confirmed against the real
    chain before settling on this shape (see this card's hand-off).
    """
    isolate_dir = scratch / "isolate"
    isolate_dir.mkdir(parents=True, exist_ok=True)
    (isolate_dir / "sitecustomize.py").write_text(_ISOLATE_SITECUSTOMIZE)
    wrapper = isolate_dir / "python_wrapper.sh"
    wrapper.write_text(_ISOLATE_WRAPPER.format(isolate_dir=isolate_dir, python_exe=python_exe))
    mode = wrapper.stat().st_mode
    wrapper.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(wrapper)


def _run_test_file(cfg: RepoGateConfig, ctx: GateRunContext, relpath: str, junit_dir: Path) -> _FileRun:
    junit_path = junit_dir / (relpath.replace("/", "__") + ".junit.xml")
    junit_path.parent.mkdir(parents=True, exist_ok=True)
    # Every test-file subprocess goes through this one choke point, whatever
    # repo config it belongs to and whichever check called it -- wrap once
    # here rather than in each of check1/check2/the lazy head probe.
    ctx = replace(ctx, python_exe=_isolated_python_exe(ctx.python_exe, ctx.scratch))
    argv = cfg.build_cmd(ctx, relpath, junit_path)
    cwd = ctx.worktree / cfg.cwd_subdir
    from tools.environments.local import hermes_subprocess_env

    # Finding 2 (card t_0fd69f45): this runs a PR's own test-file content --
    # the gate's whole point is that the party under test does not control
    # the outcome, so the child gets no provider/tool credentials. None of
    # GATE_REPOS's covered suites (plain pytest/bun runs against local
    # fixtures -- see each repo's own notes in kanban_handoff_gate_repos.py)
    # calls a live provider API; fetch_pr_info's inside-repo check above is
    # the first line of defence, this is the second.
    env = hermes_subprocess_env(inherit_credentials=False)
    # A value of None means "unset this key" (e.g. a repo whose own test
    # command must run with no inherited PYTHONPATH) -- env.update() cannot
    # express a deletion, so each override is applied individually.
    for key, value in cfg.env_overrides(ctx).items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    result = _run(argv, cwd=cwd, env=env, timeout=cfg.max_seconds_per_file, check=False)
    tail = _tail_of((result.stderr or "") + (("\n" + result.stdout) if result.stdout else ""))
    return _FileRun(cases=parse_junit(junit_path), returncode=result.returncode, tail=tail)


def _check1(cfg: RepoGateConfig, clone_dir: Path, scratch: Path, python_exe: str,
            merge_base: str, head_sha: str, test_files: list) -> Check1Result:
    """For each new/changed test file, overlay its HEAD content onto a BASE
    worktree and run it there. A test the diff shows as new/changed must
    fail (the default): finding it PASSED or SKIPPED at base proves the test
    guards nothing. A test explicitly marked a control (``GATE:
    no-fail-at-base`` in its own docstring/comment -- see this module's
    docstring) is exempt from that requirement; a test the diff did not
    touch at all (a pre-existing test living in a file the PR also changed)
    is not evaluated here either way.

    Round 2 (card t_31caf1fc, finding 1): the commonest builder PR shape is
    a brand-new module plus a brand-new test file importing it (or an
    existing test file gaining an import of a brand-new name) -- at BASE
    the module/name does not exist at all, so the whole file fails to even
    load there. Two runner shapes both prove the same thing and must both
    read green, never "never ran at base -- no report for it":

    - pytest writes ONE aggregate error/failure case for a collection
      failure, whose own name/classname matches none of the diff's test
      names (``_file_level_error`` below) -- that IS proof every named
      test in the file fails at base, with nothing further to check.
    - bun (and some misconfigured pytest.ini setups) write NO report at
      all on an import failure. That is indistinguishable, on its own,
      from a runner that is simply broken at both ends (card t_fd92767d
      finding 5's probe C) -- so it is only accepted as proof once the
      SAME file is confirmed to report real cases at the real HEAD
      checkout (``_file_has_report_at_head``, built lazily and only when
      a file actually needs it). A file with no report at base AND none
      at head stays red, same as before.
    """
    base_wt = clone_dir.parent / "base-wt"
    _worktree_add(clone_dir, base_wt, merge_base)
    head_wt_holder: dict = {}
    head_report_cache: dict = {}

    def _file_has_report_at_head(relpath: str) -> bool:
        if relpath in head_report_cache:
            return head_report_cache[relpath]
        if "wt" not in head_wt_holder:
            head_wt = clone_dir.parent / "check1-head-probe-wt"
            _worktree_add(clone_dir, head_wt, head_sha)
            head_wt_holder["wt"] = head_wt
        head_ctx = GateRunContext(worktree=head_wt_holder["wt"], scratch=scratch, python_exe=python_exe)
        cfg.prepare(head_ctx)
        run = _run_test_file(cfg, head_ctx, relpath, scratch / "junit-check1-head-probe")
        head_report_cache[relpath] = bool(run.cases)
        return head_report_cache[relpath]

    try:
        requirements: dict = {}  # relpath -> {name: must_fail_at_base} | None (= flag every test, default True)
        for relpath in test_files:
            content = _show_file(clone_dir, head_sha, relpath)
            target = base_wt / relpath
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            if cfg.extract_new_test_names:
                diff_text = _diff_file_text(clone_dir, merge_base, head_sha, relpath)
                head_text = content.decode("utf-8", errors="replace")
                requirements[relpath] = cfg.extract_new_test_names(diff_text, head_text)
            else:
                requirements[relpath] = None  # no extractor -- flag every test (conservative)
        ctx = GateRunContext(worktree=base_wt, scratch=scratch, python_exe=python_exe)
        cfg.prepare(ctx)
        offending, ran = [], []
        for relpath in test_files:
            run = _run_test_file(cfg, ctx, relpath, scratch / "junit-base")
            cases = run.cases
            ran.append(relpath)
            reqs = requirements.get(relpath)
            if not cases:
                # No report at all. Proof the whole file could not even run at
                # base -- as long as the SAME file genuinely runs (reports real
                # cases) at head; otherwise this is indistinguishable from a
                # runner broken on both ends, and stays red.
                if reqs is not None and _file_has_report_at_head(relpath):
                    continue
                offending.append(
                    f"{relpath} (no test cases were reported at base -- treated as red, "
                    f"not a pass; exit {run.returncode}, output tail: {run.tail})")
                continue
            # A file-level collection/import error: every case present is
            # error/failed, and none of them is one of THIS file's own named
            # tests (pytest's collection failure reports one aggregate case
            # whose name is the module path, not any individual test) -- that
            # alone proves every named test in the file fails at base.
            file_level_error = (
                reqs is not None
                and all(tc.status in ("error", "failed") for tc in cases)
                and not any(tc.name == name or tc.name.startswith(name + "[")
                            for tc in cases for name in reqs)
            )
            seen: set = set()
            for tc in cases:
                if reqs is None:
                    must_fail = True
                else:
                    # Exact match, with an optional parametrize suffix -- never a bare
                    # substring, which let a short new name (test_add) also catch an
                    # unrelated longer untouched one (test_add_basic, finding 4B).
                    match = next((name for name in reqs
                                  if name == tc.name or tc.name.startswith(name + "[")), None)
                    if match is None:
                        continue  # not one of the diff's new/changed tests -- not evaluated
                    seen.add(match)
                    must_fail = reqs[match]
                if must_fail and tc.status in ("passed", "skipped"):
                    offending.append(f"{relpath}::{tc.id} ({tc.status} at base)")
            if reqs:
                missing = sorted(name for name, must_fail in reqs.items()
                                  if must_fail and name not in seen)
                if missing and file_level_error:
                    missing = []  # the collection failure IS the proof; nothing to flag
                offending.extend(f"{relpath}::{name} (never ran at base -- no report for it; "
                                  f"exit {run.returncode}, output tail: {run.tail})"
                                  for name in missing)
        ok = not offending
        detail = ("every new/changed test (not marked a control) fails at base" if ok else
                   f"{len(offending)} test(s) do not fail at base (prove nothing): " +
                   "; ".join(offending[:20]))
        return Check1Result(mode="tests", tested_files=ran, passed_at_base=offending, ok=ok, detail=detail)
    finally:
        _worktree_remove(clone_dir, base_wt)
        if "wt" in head_wt_holder:
            _worktree_remove(clone_dir, head_wt_holder["wt"])


def _check2(cfg: RepoGateConfig, clone_dir: Path, scratch: Path, python_exe: str,
            head_sha: str, test_files: list) -> Check2Result:
    """Round 2 (card t_31caf1fc, finding 2): run each repo's own STANDARD
    test command, not only the PR's touched files -- ``cfg.standard_test_files``
    (when a repo defines one) discovers the repo's whole canonical test set
    from the HEAD worktree, unioned with the PR's own touched files, so a PR
    that touches no test files at all (a dependency bump, card t_fd92767d's
    maxflanagan.com #110) still gets real coverage instead of a vacuous
    "0 passed, 0 failed". A repo with no ``standard_test_files`` keeps the
    old shape (the PR's own touched files are its own standard -- see each
    such repo's own notes for why)."""
    if not test_files and cfg.standard_test_files is None:
        return Check2Result(ok=True, passed=0, failed=0, skipped=0, errors=0, ran_files=[],
                             detail="no test files in this PR's diff; nothing run for check 2")
    head_wt = clone_dir.parent / "head-wt"
    _worktree_add(clone_dir, head_wt, head_sha)
    try:
        ctx = GateRunContext(worktree=head_wt, scratch=scratch, python_exe=python_exe)
        cfg.prepare(ctx)
        effective_files = test_files
        if cfg.standard_test_files is not None:
            discovered = cfg.standard_test_files(ctx)
            if discovered:
                effective_files = sorted(set(test_files) | set(discovered))
        if not effective_files:
            return Check2Result(ok=True, passed=0, failed=0, skipped=0, errors=0, ran_files=[],
                                 detail="no test files in this PR's diff; nothing run for check 2")
        tally: Counter = Counter()
        ran = []
        no_report = []
        for relpath in effective_files:
            run = _run_test_file(cfg, ctx, relpath, scratch / "junit-head")
            ran.append(relpath)
            if not run.cases:
                no_report.append(f"{relpath} (exit {run.returncode}, output tail: {run.tail})")
                continue
            tally.update(tc.status for tc in run.cases)
        passed, failed = tally["passed"], tally["failed"]
        skipped, errors = tally["skipped"], tally["error"]
        # A file that reported zero test cases at head (the runner crashed before
        # writing a report, or wrote an empty one) is red, never the "0 passed, 0
        # failed" that used to read as a pass (finding 5).
        ok = failed == 0 and errors == 0 and not no_report
        detail = f"{passed} passed, {failed} failed, {skipped} skipped, {errors} errors"
        if no_report:
            detail += ("; no test cases were reported at head for: " + "; ".join(no_report) +
                       " -- treated as red, not a pass")
        return Check2Result(ok=ok, passed=passed, failed=failed, skipped=skipped, errors=errors,
                             ran_files=ran, detail=detail)
    finally:
        _worktree_remove(clone_dir, head_wt)


# --------------------------------------------------------------------------
# Top-level report + entry point

@dataclass
class GateReport:
    covered: bool
    ok: bool
    repo: str = ""
    pr_number: int = 0
    head_sha: str = ""
    pr_url: str = ""
    check1: Optional[Check1Result] = None
    check2: Optional[Check2Result] = None
    skip_reason: str = ""
    infra_error: str = ""

    def to_metadata(self) -> dict:
        out = {"covered": self.covered, "ok": self.ok, "repo": self.repo,
               "pr_number": self.pr_number}
        if self.head_sha:
            out["head_sha"] = self.head_sha
        if self.skip_reason:
            out["skip_reason"] = self.skip_reason
        if self.infra_error:
            out["infra_error"] = self.infra_error
        if self.check1:
            out["check1"] = {"mode": self.check1.mode, "ok": self.check1.ok,
                              "detail": self.check1.detail, "tested_files": self.check1.tested_files}
        if self.check2:
            out["check2"] = {"ok": self.check2.ok, "passed": self.check2.passed,
                              "failed": self.check2.failed, "skipped": self.check2.skipped,
                              "errors": self.check2.errors, "ran_files": self.check2.ran_files}
        return out

    def render_failure(self) -> str:
        """Human-readable refusal text for the tool_error the builder sees."""
        if self.infra_error:
            return (f"hand-off gate could not finish on {self.repo}#{self.pr_number}: "
                    f"{self.infra_error}")
        parts = [f"hand-off gate refused the request_review for {self.repo}#{self.pr_number}:"]
        if self.check1 and not self.check1.ok:
            parts.append(f"check 1 (new test must fail without the change) FAILED -- {self.check1.detail}")
        if self.check2 and not self.check2.ok:
            parts.append(f"check 2 (results at head) FAILED -- {self.check2.detail}")
        parts.append("fix this in the same session and call kanban_request_review again; "
                      "no new card is needed for this.")
        return " ".join(parts)


def _canonical_repo_name(repo: str) -> Optional[str]:
    """GitHub's CURRENT ``owner/name`` for ``repo`` -- follows a rename or an
    org transfer and folds case -- or ``None`` when it cannot be resolved at
    all (not a real repo, e.g. a branch name a prose regex mis-matched, or
    the API is unreachable). One ``gh api`` call; any failure is treated
    the same as "could not resolve", never an infra error of its own (the
    caller falls back to the raw name, same as before this existed)."""
    result = subprocess.run(
        ["gh", "api", f"repos/{repo}", "--jq", ".full_name"],
        capture_output=True, text=True, timeout=15, check=False)
    if result.returncode != 0:
        return None
    name = result.stdout.strip()
    return name or None


def run_gate(repo: str, number: int, *, python_exe: Optional[str] = None,
             workdir: Optional[Path] = None) -> GateReport:
    cfg = GATE_REPOS.get(repo)
    if cfg is None:
        # The literal name the hand-off named may be stale (a rename/org
        # transfer -- card t_fd92767d finding 3: 48/54 maxflanagan.com hand-offs
        # named its older ETCLCC address). Resolve once and
        # retry the lookup before giving up as uncovered.
        canonical = _canonical_repo_name(repo)
        if canonical and canonical != repo:
            alt_cfg = GATE_REPOS.get(canonical)
            if alt_cfg is not None:
                cfg, repo = alt_cfg, canonical
    if cfg is None:
        return GateReport(covered=False, ok=True, repo=repo, pr_number=number,
                           skip_reason=f"{repo} is not configured for the hand-off gate yet")
    python_exe = python_exe or sys.executable
    own_tmp = workdir is None
    workdir = workdir or Path(tempfile.mkdtemp(prefix="hermes-handoff-gate-"))
    try:
        pr = fetch_pr_info(repo, number)
        clone_dir = workdir / "clone"
        _clone(repo, clone_dir)
        _fetch_pr_refs(clone_dir, pr["baseRefName"], pr["headRefOid"], number)
        merge_base = _merge_base(clone_dir, pr["baseRefName"], pr["headRefOid"])
        diff = _diff_name_status(clone_dir, merge_base, pr["headRefOid"])
        test_files = sorted({path for status, path in diff
                              if status != "D" and cfg.is_test_file(path)})
        no_test_reason = find_no_test_marker(pr.get("body") or "")
        scratch = workdir / "scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        if test_files:
            check1 = _check1(cfg, clone_dir, scratch, python_exe, merge_base,
                              pr["headRefOid"], test_files)
        elif no_test_reason:
            check1 = Check1Result(mode="no-test-marker", tested_files=[], passed_at_base=[],
                                   ok=True, detail=f"no-test marker accepted: {no_test_reason}")
        else:
            uncovered = sorted({path for status, path in diff
                                 if status != "D" and cfg.other_test_file(path)})
            if uncovered:
                # Finding 6: a PR whose only test changes are in a language/runner
                # this repo's gate entry does not run yet (kanban-view's vitest
                # suite, hermes-agent's own *.test.ts(x)) is not "no tests" -- it
                # just is not covered, same as an unconfigured repo, not refused.
                check1 = Check1Result(
                    mode="not-covered", tested_files=[], passed_at_base=[], ok=True,
                    detail="only test files this repo's gate config does not run yet were "
                           f"added or changed ({', '.join(uncovered[:5])}); not covered, "
                           f"not refused")
            else:
                check1 = Check1Result(
                    mode="no-tests", tested_files=[], passed_at_base=[], ok=False,
                    detail="no test files were added or changed, and the PR body has no "
                           "`no-test: <reason>` marker")
        check2 = _check2(cfg, clone_dir, scratch, python_exe, pr["headRefOid"], test_files)
        ok = check1.ok and check2.ok
        return GateReport(covered=True, ok=ok, repo=repo, pr_number=number,
                           head_sha=pr["headRefOid"], pr_url=pr["url"], check1=check1, check2=check2)
    except GateInfraError as exc:
        return GateReport(covered=True, ok=False, repo=repo, pr_number=number, infra_error=str(exc))
    finally:
        if own_tmp:
            shutil.rmtree(workdir, ignore_errors=True)


# --------------------------------------------------------------------------
# PR body results block

def _sanitize_for_block(text: str) -> str:
    """Neutralise this block's own HTML-comment delimiters inside *text*.

    Everything rendered into the ``<!-- gate-results -->`` block ultimately
    comes from the party the gate exists to police: a PR body's free-text
    ``no-test:`` reason, file paths the PR itself added, and a test runner's
    output tail (which a PR's own new test file fully controls). Without
    this, a value carrying a literal ``-->`` closes the block early and a
    value carrying ``<!-- gate-results -->`` plants a second, fake start
    marker -- both survive every later rewrite because ``_BLOCK_RE`` is
    non-greedy and stops at the first end marker it finds (finding 1, card
    t_0fd69f45). Escaping to HTML entities keeps the text visibly
    near-identical and safe in both Markdown and raw HTML; it is not meant
    to be reversed.
    """
    if not text:
        return text
    return text.replace("<!--", "&lt;!--").replace("-->", "--&gt;")


def render_results_block(report: GateReport) -> str:
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [_BLOCK_START,
             "**Gate results** (written by the hand-off gate, not the builder -- rewritten on "
             "every hand-off; a hand edit here does not survive the next one)",
             f"- Head: `{report.head_sha}` at {now}"]
    c1 = report.check1
    if c1 is not None:
        status = "PASS" if c1.ok else "FAIL"
        lines.append(f"- Check 1 (new/changed test must fail without the change): {status} -- "
                      f"{_sanitize_for_block(c1.detail)}")
    c2 = report.check2
    if c2 is not None:
        status = "PASS" if c2.ok else "FAIL"
        files = (f" (files: {', '.join(_sanitize_for_block(f) for f in c2.ran_files)})"
                 if c2.ran_files else "")
        lines.append(f"- Check 2 (results at head): {status} -- {_sanitize_for_block(c2.detail)}{files}")
    lines.append(_BLOCK_END)
    return "\n".join(lines)


def _rewrite_body(body: str, block: str) -> str:
    """Replace an existing ``<!-- gate-results -->`` block in place, or append
    one. ``block`` is substituted via a callable replacement so stray ``\\``
    or ``\\g<...>`` sequences inside test output/details are never read as
    backreferences by ``re.sub``."""
    if _BLOCK_RE.search(body or ""):
        return _BLOCK_RE.sub(lambda _m: block, body)
    if not body:
        return block + "\n"
    sep = "\n" if body.endswith("\n\n") else ("\n\n" if not body.endswith("\n") else "\n")
    return body + sep + block + "\n"


def publish_results(repo: str, number: int, report: GateReport) -> None:
    """Overwrite the PR body's gate-results block with ``report`` -- always,
    whatever was there before (a stale head, or a block a human hand-edited)."""
    pr = _gh_json(["pr", "view", str(number), "-R", repo, "--json", "body"])
    new_body = _rewrite_body(pr.get("body") or "", render_results_block(report))
    fd, body_path = tempfile.mkstemp(suffix=".md", text=True)
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(new_body)
        _run(["gh", "api", "-X", "PATCH", f"repos/{repo}/pulls/{number}",
              "-F", f"body=@{body_path}"], timeout=30)
    finally:
        os.unlink(body_path)
