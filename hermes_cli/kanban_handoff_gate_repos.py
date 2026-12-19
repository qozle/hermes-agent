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
    # Unified-diff text (one changed test file, ``-U0``) -> ``{test_name:
    # must_fail_at_base}`` for every test the diff added or touched. Used to
    # narrow check 1 to the tests that actually changed inside a MODIFIED
    # file (an unrelated pre-existing test living in the same file is not
    # flagged just for passing at base), and to exempt a deliberate CONTROL
    # test -- one that must stay green at both base and head, proving a fix
    # costs nothing on the ordinary path -- via the ``GATE: no-fail-at-base``
    # marker in its own docstring/comment (see module docstring). A newly
    # ADDED file needs no extractor: every test in it is new by construction,
    # none of them can carry the marker short of writing it, which a builder
    # still can. ``None`` falls back to flagging every test in the file
    # (documented per repo below where that applies).
    extract_new_test_names: Optional[Callable] = field(default=None)


_CONTROL_MARKER_RE = re.compile(r"gate:\s*no-fail-at-base", re.IGNORECASE)


def _split_new_tests(diff_text: str, def_re: re.Pattern) -> dict:
    """``{test_name: must_fail_at_base}`` from a unified diff's ADDED lines:
    each test's own span runs from its ``def``/``test(`` line to the next
    one (or EOF), and the control marker is searched inside that span only
    -- so it exempts the test it is written against, never every test in
    the file."""
    added = [line[1:] for line in diff_text.splitlines() if line.startswith("+") and not line.startswith("+++")]
    text = "\n".join(added)
    matches = list(def_re.finditer(text))
    result = {}
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        span = text[start:end]
        result[m.group(1)] = not _CONTROL_MARKER_RE.search(span)
    return result


def _is_py_test(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return path.startswith("tests/") and name.startswith("test_") and name.endswith(".py")


_PY_DEF_RE = re.compile(r"^\s*(?:async\s+def|def)\s+(test_\w+)\s*\(", re.MULTILINE)


def _py_new_test_names(diff_text: str) -> dict:
    return _split_new_tests(diff_text, _PY_DEF_RE)


_TS_DEF_RE = re.compile(r"^\s*(?:test|it)\(\s*['\"]([^'\"]+)['\"]", re.MULTILINE)


def _ts_new_test_names(diff_text: str) -> dict:
    return _split_new_tests(diff_text, _TS_DEF_RE)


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


def _resume_site_build_cmd(ctx: GateRunContext, relpath: str, junit_path: Path) -> list:
    return ["bun", "test", relpath, "--reporter=junit", f"--reporter-outfile={junit_path}"]


def _resume_site_prepare(ctx: GateRunContext) -> None:
    # The repo's own dev checkout already has node_modules installed; a fresh
    # worktree for the gate's base/head checkouts borrows it the same way the
    # repo's worker skill does for a builder's own worktree.
    node_modules_src = Path.home() / "resume-site-dev" / "node_modules"
    dest = ctx.worktree / "node_modules"
    if node_modules_src.is_dir() and not dest.exists():
        dest.symlink_to(node_modules_src)


def _resume_site_env(ctx: GateRunContext) -> dict:
    bun_bin = str(Path.home() / ".bun" / "bin")
    return {"PATH": f"{bun_bin}:{os.environ.get('PATH', '')}"}


GATE_REPOS: dict[str, RepoGateConfig] = {
    "qozle/hermes-agent": RepoGateConfig(
        repo="qozle/hermes-agent", language="python",
        is_test_file=_is_py_test, build_cmd=_hermes_agent_build_cmd,
        env_overrides=_hermes_agent_env, extract_new_test_names=_py_new_test_names,
        notes="scripts/run_tests.sh per file (the repo's own canonical runner, AGENTS.md: "
              "'always scripts/run_tests.sh, never bare pytest'); HERMES_PYTHON pins the "
              "live venv so a fresh checkout skips the uv/python bootstrap.",
    ),
    "qozle/kanban-view": RepoGateConfig(
        repo="qozle/kanban-view", language="python",
        is_test_file=_is_py_test, build_cmd=_kanban_view_build_cmd,
        extract_new_test_names=_py_new_test_names,
        notes="Backend only: tests/test_*.py via the shared venv's pytest, against this "
              "repo's self-contained seeded-board fixtures (conftest.py never touches the "
              "live kanban.db). The ui/ vitest suite is not covered yet -- it needs the "
              "local node_modules link the worker skill sets up by hand "
              "(kv_local_node_modules.sh) before vitest can run at all.",
    ),
    "qozle/resume-site": RepoGateConfig(
        repo="qozle/resume-site", language="bun/typescript",
        is_test_file=_bun_test_file, build_cmd=_resume_site_build_cmd,
        prepare=_resume_site_prepare, env_overrides=_resume_site_env,
        extract_new_test_names=_ts_new_test_names,
        notes="bun test per file via its junit reporter; node_modules symlinked from the "
              "dev checkout the same way a builder's own worktree does.",
    ),
}
