"""Per-repo test configuration for the kanban hand-off gate
(``hermes_cli/kanban_handoff_gate.py``).

Add a repo here to bring its PRs under the gate at ``kanban_request_review``
time. A repo not listed is not covered: ``kanban_handoff_gate.run_gate``
returns ``covered=False`` and the hand-off proceeds unenforced -- see that
module's module docstring for which repos are covered today and why the rest
are not yet.

Each ``RepoGateConfig`` needs only: how to recognise a test file in a diff,
and how to run one named test file with a JUnit XML report. The gate itself
is test-runner-agnostic -- it parses JUnit XML for every repo config, so a
repo whose runner can emit JUnit (pytest's ``--junitxml``, bun's
``--reporter=junit``, vitest's ``--reporter=junit``, go's ``gotestsum``, ...)
needs only a ``build_cmd`` entry here, not a new code path in the gate.

No model calls here or in the gate: plain subprocess/text code only.
"""
from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional


@dataclass
class GateRunContext:
    """What a repo config's callables need: the worktree root, a private
    scratch dir for this run, and the python interpreter to use for a
    python-based runner (the one the gate itself was invoked with -- the
    live installation's own venv already has pytest, so a fresh checkout
    does not need to bootstrap its own)."""

    worktree: Path
    scratch: Path
    python_exe: str


@dataclass(frozen=True)
class RepoGateConfig:
    repo: str  # "owner/name", must match the GitHub repo exactly
    language: str  # free text, shown in the gate's output only
    is_test_file: Callable[[str], bool]  # repo-relative posix path -> True if a "test"
    build_cmd: Callable[[GateRunContext, str, Path], list]
    # (ctx, repo-relative test file path, junit-xml output path) -> argv,
    # run with cwd = ctx.worktree / cwd_subdir
    prepare: Callable[[GateRunContext], None] = field(default=lambda ctx: None)
    # one-time per-worktree setup (symlink node_modules, a venv, ...)
    env_overrides: Callable[[GateRunContext], dict] = field(default=lambda ctx: {})
    cwd_subdir: str = "."
    max_seconds_per_file: int = 180
    notes: str = ""
    # (diff_text, head_file_content) -> {test_name: must_fail_at_base} for
    # every test whose own span (Python: the real AST range of the
    # function, decorators included; TS: a regex-found span running to the
    # next test/it() or EOF -- "a span for TS", no parser) overlaps a line
    # the diff ADDED (card t_fd92767d finding 4). This is what lets a
    # body-only edit to an EXISTING test register as "changed" (its own
    # ``def``/``test(`` line need not itself be a new line) while an
    # untouched sibling test living in the same file is never flagged, and
    # an exact-name match downstream (``_check1``) stops a short name
    # (``test_add``) from also catching an unrelated longer one
    # (``test_add_basic``). A deliberate CONTROL test -- one that must stay
    # green at both base and head, proving a fix costs nothing on the
    # ordinary path -- is exempt via the ``GATE: no-fail-at-base`` marker
    # anywhere in its own span (see module docstring). ``None`` falls back
    # to flagging every test in the file (documented per repo below where
    # that applies); an extractor returning ``{}`` means it ran fine and
    # found no test-level change in that file, so NOTHING in it is flagged.
    extract_new_test_names: Optional[Callable] = field(default=None)
    # repo-relative posix path -> True for a test file this repo's
    # ``build_cmd`` does not know how to run (a UI-only ``*.test.tsx``
    # suite the backend-only config here skips). When the diff's ONLY test
    # changes are such files, check 1 reads "not covered" (ok) rather than
    # "no tests" (refused) -- card t_fd92767d finding 6: a PR should not
    # need a false ``no-test:`` marker just because its tests are in a
    # language/runner this repo's gate entry does not run yet.
    other_test_file: Callable[[str], bool] = field(default=lambda path: False)
    # (ctx) -> every repo-relative test file that makes up this repo's OWN
    # canonical test command (its worker skill's standard), independent of
    # what any one PR touches -- card t_31caf1fc round 2 finding 2: check 2
    # unions this with the PR's own touched files, so a PR touching no test
    # files (a dependency bump) still gets real coverage instead of "0
    # passed, 0 failed". ``None`` (the default) means this repo's own
    # worker-skill standard really IS "the files the PR touches" -- see
    # each repo's own ``notes`` below for which is which and why.
    standard_test_files: Optional[Callable] = field(default=None)


_CONTROL_MARKER_RE = re.compile(r"gate:\s*no-fail-at-base", re.IGNORECASE)

_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)


def _changed_head_lines(diff_text: str) -> set:
    """Line numbers in the HEAD file's own numbering that a ``-U0`` unified
    diff shows as ADDED, read from each hunk's own ``+start,len`` header --
    never by counting ``+``-prefixed lines on their own, which loses the
    real line numbers once more than one hunk is in play. A hunk with no
    added lines (a pure deletion, ``len`` 0) contributes nothing: this
    gate maps CHANGES to the enclosing test via what the diff put INTO the
    head file, not what it removed from the base file (see the module
    docstring and card t_fd92767d finding 4)."""
    changed: set = set()
    for m in _HUNK_HEADER_RE.finditer(diff_text):
        start = int(m.group(1))
        length = int(m.group(2)) if m.group(2) is not None else 1
        if length:
            changed.update(range(start, start + length))
    return changed


def _function_source(content: str, start: int, end: int) -> str:
    """1-indexed, inclusive line range -> that span's own text."""
    lines = content.splitlines()
    return "\n".join(lines[start - 1:end])


def _is_py_test(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return path.startswith("tests/") and name.startswith("test_") and name.endswith(".py")


def _py_test_function_ranges(content: str) -> dict:
    """``{test_name: (start_line, end_line)}`` (1-indexed, inclusive) for
    every ``test_*`` function in HEAD's own ``content``, from the real
    AST -- never a regex over the diff's added lines alone, which cannot
    see a function whose own ``def`` line was not itself touched (card
    t_fd92767d finding 4, scenario A: a body-only edit to an EXISTING
    test). A decorator counts as part of the span, so a change or a
    control marker inside one still attributes to its test. Invalid
    Python (should not happen for a file the repo's own tests import, but
    a throwaway base/head overlay could in principle be mid-edit) yields
    no ranges rather than raising -- the caller falls back to evaluating
    nothing for that file instead of crashing the whole gate run."""
    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError):
        return {}
    ranges = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            start = node.lineno
            for dec in node.decorator_list:
                start = min(start, dec.lineno)
            end = node.end_lineno or node.lineno
            ranges[node.name] = (start, end)
    return ranges


def _py_new_test_names(diff_text: str, head_content: str) -> dict:
    changed_lines = _changed_head_lines(diff_text)
    result = {}
    for name, (start, end) in _py_test_function_ranges(head_content).items():
        if not any(start <= ln <= end for ln in changed_lines):
            continue
        span = _function_source(head_content, start, end)
        result[name] = not bool(_CONTROL_MARKER_RE.search(span))
    return result


_TS_DEF_RE = re.compile(r"^\s*(?:test|it)\(\s*['\"]([^'\"]+)['\"]", re.MULTILINE)


def _ts_test_spans(content: str) -> dict:
    """``{test_name: (start_line, end_line)}`` -- a lightweight stand-in
    for a real TS parser (the card's own wording: \"a span for TS\"). Each
    span runs from its own ``test(``/``it(`` line to the line before the
    next match, or EOF: good enough to bound where one test's body ends
    and the next begins, the same shape as the Python AST ranges above."""
    matches = list(_TS_DEF_RE.finditer(content))
    if not matches:
        return {}
    total_lines = content.count("\n") + 1
    spans = {}
    for i, m in enumerate(matches):
        start_line = content.count("\n", 0, m.start()) + 1
        if i + 1 < len(matches):
            end_line = content.count("\n", 0, matches[i + 1].start()) + 1 - 1
        else:
            end_line = total_lines
        spans[m.group(1)] = (start_line, max(start_line, end_line))
    return spans


def _ts_new_test_names(diff_text: str, head_content: str) -> dict:
    changed_lines = _changed_head_lines(diff_text)
    result = {}
    for name, (start, end) in _ts_test_spans(head_content).items():
        if not any(start <= ln <= end for ln in changed_lines):
            continue
        span = _function_source(head_content, start, end)
        result[name] = not bool(_CONTROL_MARKER_RE.search(span))
    return result


def _hermes_agent_build_cmd(ctx: GateRunContext, relpath: str, junit_path: Path) -> list:
    return ["bash", "scripts/run_tests.sh", relpath, "--", f"--junitxml={junit_path}"]


def _hermes_agent_env(ctx: GateRunContext) -> dict:
    # scripts/run_tests.sh bootstraps a fresh checkout's own python env via uv
    # when HERMES_PYTHON is unset; that bootstrap writes into a shared tool
    # store this gate has no business touching (and which is read-only to a
    # sandboxed worker). Pinning HERMES_PYTHON to the gate's own interpreter
    # (the live installation's venv, which already has pytest) makes
    # run_tests.sh skip straight to running tests with it -- confirmed via
    # ``HERMES_PYTHON=<venv> bash scripts/run_tests.sh <file> -- ...`` during
    # this card's own build.
    return {"HERMES_PYTHON": ctx.python_exe}


def _kanban_view_build_cmd(ctx: GateRunContext, relpath: str, junit_path: Path) -> list:
    return [ctx.python_exe, "-m", "pytest", "-p", "no:cacheprovider",
            f"--basetemp={ctx.scratch / 'pytest-tmp'}", relpath, f"--junitxml={junit_path}"]


def _bun_test_file(path: str) -> bool:
    return path.endswith((".test.ts", ".test.tsx", ".test.js"))


def _maxflanagan_com_build_cmd(ctx: GateRunContext, relpath: str, junit_path: Path) -> list:
    return ["bun", "test", relpath, "--reporter=junit", f"--reporter-outfile={junit_path}"]


def _maxflanagan_com_prepare(ctx: GateRunContext) -> None:
    # The repo's own dev checkout already has node_modules installed; a fresh
    # worktree for the gate's base/head checkouts borrows it the same way the
    # repo's worker skill does for a builder's own worktree.
    node_modules_src = Path.home() / "maxflanagan.com-dev" / "node_modules"
    dest = ctx.worktree / "node_modules"
    if node_modules_src.is_dir() and not dest.exists():
        dest.symlink_to(node_modules_src)


def _maxflanagan_com_env(ctx: GateRunContext) -> dict:
    bun_bin = str(Path.home() / ".bun" / "bin")
    return {"PATH": f"{bun_bin}:{os.environ.get('PATH', '')}"}


def _wall_of_cats_build_cmd(ctx: GateRunContext, relpath: str, junit_path: Path) -> list:
    return ["bun", "test", relpath, "--reporter=junit", f"--reporter-outfile={junit_path}"]


def _wall_of_cats_prepare(ctx: GateRunContext) -> None:
    node_modules_src = Path.home() / "wall-of-cats-dev" / "node_modules"
    dest = ctx.worktree / "node_modules"
    if node_modules_src.is_dir() and not dest.exists():
        dest.symlink_to(node_modules_src)


def _wall_of_cats_env(ctx: GateRunContext) -> dict:
    bun_bin = str(Path.home() / ".bun" / "bin")
    return {"PATH": f"{bun_bin}:{os.environ.get('PATH', '')}"}


def _wall_of_cats_standard_files(ctx: GateRunContext) -> list:
    """Every ``test/*.test.ts`` file -- this repo's own worker skill runs
    `bun test` with no path argument (the whole suite), and measured during
    this card's build it is cheap and green (109 tests, about 1.4s): unlike
    kanban-view's backend suite (see its own notes), there is no reason to
    limit check 2 here to only the PR's own touched files."""
    test_dir = ctx.worktree / "test"
    if not test_dir.is_dir():
        return []
    return sorted(str(p.relative_to(ctx.worktree)) for p in test_dir.glob("*.test.ts"))


def _security_feed_build_cmd(ctx: GateRunContext, relpath: str, junit_path: Path) -> list:
    return ["uv", "run", "--no-project", "--with", "pytest", "python", "-m", "pytest",
            "-p", "no:cacheprovider", relpath, f"--junitxml={junit_path}"]


def _security_feed_env(ctx: GateRunContext) -> dict:
    # The gate's own process inherits a PYTHONPATH pointed at Hermes's own
    # python (the worker skill: "the terminal's PYTHONPATH points into
    # Hermes's own python; leave it out") -- None means unset, not "".
    return {"PYTHONPATH": None}


def _mf_setup_board_test_file(path: str) -> bool:
    """mf-hermes-setup's own `kanban/board/tests/` copy -- a cleaned mirror
    of qozle/kanban-view's backend needing that same env bootstrap (see
    kanban-view's own notes above); not run here, so a PR whose only test
    changes live there reads not-covered, same shape as finding 6."""
    name = path.rsplit("/", 1)[-1]
    return path.startswith("kanban/board/tests/") and name.startswith("test_") and name.endswith(".py")


GATE_REPOS: dict[str, RepoGateConfig] = {
    "qozle/hermes-agent": RepoGateConfig(
        repo="qozle/hermes-agent", language="python",
        is_test_file=_is_py_test, build_cmd=_hermes_agent_build_cmd,
        env_overrides=_hermes_agent_env, extract_new_test_names=_py_new_test_names,
        other_test_file=_bun_test_file,
        notes="scripts/run_tests.sh per file (the repo's own canonical runner, AGENTS.md: "
              "'always scripts/run_tests.sh, never bare pytest'); HERMES_PYTHON pins the "
              "live venv so a fresh checkout skips the uv/python bootstrap. The desktop app "
              "and website's own *.test.ts(x) suites (vitest) are not run here yet -- a "
              "PR touching only those reads as not-covered, not refused (finding 6). "
              "check 2 has no `standard_test_files` here (card t_31caf1fc round 2 finding "
              "2): this repo's own worker skill runs tests per file ('always "
              "scripts/run_tests.sh <file>'), never a whole-tree invocation -- the PR's own "
              "touched files already ARE this repo's standard.",
    ),
    "qozle/kanban-view": RepoGateConfig(
        repo="qozle/kanban-view", language="python",
        is_test_file=_is_py_test, build_cmd=_kanban_view_build_cmd,
        extract_new_test_names=_py_new_test_names, other_test_file=_bun_test_file,
        notes="Backend only: tests/test_*.py via the shared venv's pytest, against this "
              "repo's self-contained seeded-board fixtures (conftest.py never touches the "
              "live kanban.db). The ui/ vitest suite is not covered yet -- it needs the "
              "local node_modules link the worker skill sets up by hand "
              "(kv_local_node_modules.sh) before vitest can run at all; a PR whose only "
              "test changes are ui/tests/*.test.tsx reads as not-covered, not refused "
              "(finding 6). check 2 has no `standard_test_files` here (round 2 finding 2): "
              "its own worker skill's standard IS the whole backend pytest run (no path "
              "argument), but a measured attempt from this gate's generic clone (no "
              "HERMES_KANBAN_HOME/systemd bootstrap of its own) found it unsafe to wire up "
              "this round -- one combined invocation across all 48 files crashes outright "
              "(test_security_headers.py's disconnect-less `receive()` stub triggers "
              "pytest-timeout's hard os._exit() once enough prior files' threads have "
              "accumulated; isolated per-file it instead finishes in about a minute), and "
              "even run file-by-file two of the 48 fail for reasons that have nothing to do "
              "with any PR (test_studio_prices_units.py asserts a systemd unit's hardcoded "
              "live-host venv path that does not exist on this gate's host; "
              "test_collect_repos.py's deep-JSON-nesting case is Python-version-sensitive). "
              "Giving kanban-view a real standard-suite check 2 needs this gate to borrow "
              "the worker skill's own env bootstrap first -- a follow-up, not built here; "
              "check 2 keeps running the PR's own touched files for this repo.",
    ),
    "qozle/maxflanagan.com": RepoGateConfig(
        repo="qozle/maxflanagan.com", language="bun/typescript",
        is_test_file=_bun_test_file, build_cmd=_maxflanagan_com_build_cmd,
        prepare=_maxflanagan_com_prepare, env_overrides=_maxflanagan_com_env,
        extract_new_test_names=_ts_new_test_names,
        notes="bun test per file via its junit reporter; node_modules symlinked from the "
              "dev checkout the same way a builder's own worktree does. check 2 has no "
              "`standard_test_files` here (round 2 finding 2): this repo's own worker "
              "skill runs `bun test <files that cover your edit>`, never the whole tree -- "
              "the full suite runs once on GitHub per PR instead, so a PR touching no test "
              "files (card t_fd92767d finding 8's maxflanagan.com #110 example) correctly has "
              "nothing of this repo's own standard to run either.",
    ),
    "qozle/new-wall-of-cats": RepoGateConfig(
        repo="qozle/new-wall-of-cats", language="bun/typescript",
        is_test_file=_bun_test_file, build_cmd=_wall_of_cats_build_cmd,
        prepare=_wall_of_cats_prepare, env_overrides=_wall_of_cats_env,
        extract_new_test_names=_ts_new_test_names,
        standard_test_files=_wall_of_cats_standard_files,
        notes="bun test per file via its junit reporter, the same shape as maxflanagan.com; "
              "node_modules symlinked from ~/wall-of-cats-dev. check 2 DOES run a "
              "`standard_test_files` here (round 2 finding 2): unlike maxflanagan.com, a whole "
              "`bun test` run over test/*.test.ts is cheap and green (measured: 109 tests, "
              "about 1.4s, no fixed ports -- app.listen() picks an ephemeral one), so every "
              "hand-off gets real coverage even when the PR touches no test file.",
    ),
    "qozle/security-feed": RepoGateConfig(
        repo="qozle/security-feed", language="python",
        is_test_file=_is_py_test, build_cmd=_security_feed_build_cmd,
        env_overrides=_security_feed_env, extract_new_test_names=_py_new_test_names,
        notes="Card t_fd92767d finding 7, covered this round after a verified dry run (not "
              "assumed from the worker skill alone): `uv run --no-project --with pytest "
              "python -m pytest <file>` per the worker skill, PYTHONPATH unset (the gate's "
              "own process inherits one pointed at Hermes's own python). Measured against "
              "the real repo: tests/test_bell.py, 29 passed in under a second.",
    ),
    "qozle/mf-hermes-setup": RepoGateConfig(
        repo="qozle/mf-hermes-setup", language="python",
        is_test_file=_is_py_test, build_cmd=_security_feed_build_cmd,
        env_overrides=_security_feed_env, extract_new_test_names=_py_new_test_names,
        other_test_file=_mf_setup_board_test_file,
        notes="Card t_fd92767d finding 7, covered this round after a verified dry run: same "
              "`uv run --no-project --with pytest` command as security-feed. Measured "
              "against the real repo: tests/test_check_tree.py, 3 passed. The repo's own "
              "`kanban/board/tests/` copy (a cleaned mirror of qozle/kanban-view's backend, "
              "needing that same env bootstrap) is not run here -- `is_test_file` only "
              "matches `tests/*.py` at the repo's own top level, so a PR whose only test "
              "changes are under kanban/board/ reads not-covered, not refused.",
    ),
}

# Repos the board builds in that are NOT in GATE_REPOS above, and the concrete reason each
# is left out (card t_fd92767d finding 7: "not configured yet" alone is not a reason).
# Revisit a row once its blocking fact changes; none of these are "just hasn't been done".
UNCOVERED_REPOS_REASONS: dict[str, str] = {
    "ETCLCC/etc-dashboard": (
        "no verified single standard test command yet -- the worker skill's own test runs "
        "are a two-tree root-set comparison (dev vs the branch, ~15-20 minutes), not a "
        "per-file JUnit-producing command this gate could run inside one hand-off."
    ),
    "qozle/MFstudio": (
        "its test suite binds a FIXED port (8299) for a fake ComfyUI for the whole pytest "
        "session (the worker skill: 'two MFstudio test runs at once ... make every test "
        "ERROR'); a gate run sharing the host with a live builder's own test run would "
        "intermittently break both."
    ),
    "qozle/maxreallylikessuzanne-site": (
        "its Python suite is `python3 -m unittest discover`, which has no built-in JUnit XML "
        "reporter this gate's junit parser could read; needs a reporter (pytest or "
        "unittest-xml-reporting) added to the repo first."
    ),
    "qozle/netboot": (
        "hardware-dependent (PXE/iPXE boot, DHCP, physical rack machines) -- there is no "
        "disposable sandboxed environment to run its suite in at all."
    ),
    "qozle/films": (
        "its tests that matter (motion, renders) are Blender/GPU jobs on a shared rack "
        "machine with no portable suite; its few pure-Python helper tests alone would not "
        "represent what the card's own Acceptance line usually asks for."
    ),
    "qozle/web-server": (
        "install.sh --check only runs from `main` and needs `caddy` + `shellcheck` on the "
        "runner, plus root-owned real values outside any throwaway clone; too "
        "environment-coupled for a generic clone-and-test gate run."
    ),
    "ETCLCC/scorefolio": (
        "the live trader -- running its suite needs a verified fully-mocked/offline mode "
        "with no path to a real broker call; not wired without that verification."
    ),
}
