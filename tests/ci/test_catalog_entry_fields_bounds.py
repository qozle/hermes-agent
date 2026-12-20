"""F2170 — byte + merge/alias-expansion bounds for ci/catalog_entry_fields.py's file loader.

``catalog_entry_fields.py`` reads a third-party PR's catalog entry with only stdlib +
ruamel.yaml (no Hermes import, by design: ``python3 -I`` keeps the PR checkout's own modules
off ``sys.path`` so a hostile entry cannot shadow the parser's imports). It gets its byte cap
and merge/alias-expansion cap from the sibling ``scripts/catalog_yaml_bounds.py`` (copied from
``hermes_yaml.py``'s ``MAX_YAML_DOCUMENT_BYTES`` / ``MAX_YAML_MERGE_EXPANSIONS``, not imported
from it, so the no-install contract holds). These tests run the real CLI exactly as
``catalog_validate_pinned_entries.py`` invokes it (``python3 -I catalog_entry_fields.py
<entry>``), with a hard subprocess timeout: a regression that removes a cap must fail the test
fast, never hang the whole suite waiting on exponential expansion.

A third bound (below) was left out of scope by F2170 and added later: ``catalog_yaml_bounds``'s
``yaml.compose()`` call had no nesting-depth cap at all, so a document that nests collections
deeply without ever reusing an anchor (free under the expansion cap, since nothing in it is
repeated) reached ruamel's composer and recursed once per level in C -- deep enough, that blows
the C stack outright with ``SIGSEGV``, a process kill no ``except`` clause can catch. See
``tests/scripts/test_validate_plugin_catalog.py`` for the sibling call site's version of the
same fix and the full shape rationale.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "ci" / "catalog_entry_fields.py"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from catalog_yaml_bounds import MAX_CATALOG_YAML_BYTES

SHA = "a" * 40


def run_fields(path: Path, timeout: float = 5.0) -> dict:
    try:
        result = subprocess.run(
            [sys.executable, "-I", str(SCRIPT), str(path)],
            capture_output=True, text=True, check=False, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(
            f"did not return within {timeout}s -- a cap appears to be missing (this is the "
            "mutant-red case: a refusal must be fast, never a hang)"
        )
        raise  # pragma: no cover - pytest.fail never returns; unreachable
    assert result.returncode == 0, result.stdout + result.stderr  # the CLI always exits 0
    return json.loads(result.stdout)


def test_oversized_entry_is_refused(tmp_path):
    """An otherwise-valid entry (repo/sha/subdir all fine) padded past the byte cap is read as
    unparseable -- not silently accepted because the rest of the document is well-formed."""
    path = tmp_path / "oversized.yaml"
    path.write_text(
        f"repo: https://github.com/example/plugin\nsha: {SHA}\nsubdir: plugins/example\n"
        "description: '" + ("a" * (MAX_CATALOG_YAML_BYTES + 1)) + "'\n",
        encoding="utf-8",
    )
    fields = run_fields(path)
    assert fields["BAD"] == "entry yaml is empty or unparseable"


def test_merge_key_bomb_entry_is_refused_not_expanded(tmp_path):
    """A merge-key document that doubles in materialized size every level is read as
    unparseable in well under a second, regardless of how many levels it declares -- never
    expanded exponentially. Unbounded, this exact shape hangs well past the subprocess timeout
    above (proven at the base commit by hand: 15s+ and still running)."""
    lines = ["base: &a0 {x: 1}"]
    for i in range(1, 25):
        lines.append(f"l{i}: &a{i} {{<<: [*a{i - 1}, *a{i - 1}]}}")
    path = tmp_path / "bomb.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    fields = run_fields(path)
    assert fields["BAD"] == "entry yaml is empty or unparseable"


def test_real_catalog_entry_still_parses_under_the_new_bounds(tmp_path):
    """The bounds must not touch what a valid entry must contain: an ordinary entry, well under
    both caps, still parses its source fields exactly as before."""
    path = tmp_path / "entry.yaml"
    path.write_text(
        f"repo: https://github.com/example/plugin\nsha: {SHA}\nsubdir: plugins/example\n",
        encoding="utf-8",
    )
    fields = run_fields(path)
    assert fields["BAD"] == ""
    assert fields["REPO"] == "https://github.com/example/plugin"
    assert fields["SHA"] == SHA
    assert fields["SUBDIR"] == "plugins/example"


# ── nesting-depth cap: a deep document reaches yaml.compose() with no bound at all ─────
#
# Neither the byte cap nor the expansion cap above catches a document that nests collections
# deeply without ever reusing an anchor -- the expansion cap only charges a *repeated*
# reference, and nothing here is repeated. Unbounded, such a document reaches ruamel's
# composer, which recurses once per level IN C; deep enough, that blows the C stack outright
# with SIGSEGV instead of raising anything Python can catch -- a process kill no in-process
# assertion can observe, so every test below asserts the real subprocess's own exit code.

LEVELS = 29_000  # matches hermes_yaml.py's own measured crash threshold on python 3.11.15


def _secondary_interpreter() -> str | None:
    """A second interpreter at the oldest version ``requires-python`` allows (3.11), distinct
    from ``sys.executable``, with ``ruamel.yaml`` importable -- or ``None``. Best effort: the
    project's own CI runs this suite on its one locked interpreter, so this leg only runs
    wherever a second one happens to be on PATH (a dev box, a manual cross-version check); it
    is never a hard requirement that would make collection depend on the host having one.
    """
    exe = shutil.which("python3.11")
    if not exe or os.path.realpath(exe) == os.path.realpath(sys.executable):
        return None
    try:
        probe = subprocess.run(
            [exe, "-c", "import ruamel.yaml"], capture_output=True, timeout=10, check=False,
        )
    except OSError:
        return None
    return exe if probe.returncode == 0 else None


_INTERPRETERS = [sys.executable] + ([_secondary] if (_secondary := _secondary_interpreter()) else [])


def _interpreter_id(python_exe: str) -> str:
    return "default" if python_exe == sys.executable else "oldest-supported"


def _crash_proof_fields(path: Path, python_exe: str, *, timeout: float = 15.0):
    """Run the real CLI against *path* under *python_exe* and return the completed subprocess --
    never assert in-process: a negative returncode (killed by signal, e.g. -11/SIGSEGV) is
    exactly the failure this helper must still be able to see."""
    try:
        return subprocess.run(
            [python_exe, "-I", str(SCRIPT), str(path)],
            capture_output=True, text=True, check=False, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(
            f"did not return within {timeout}s under {python_exe} -- the nesting-depth cap "
            "appears to be missing (mutant-red case: a refusal must be fast, never a hang)"
        )
        raise  # pragma: no cover - pytest.fail never returns; unreachable


@pytest.mark.parametrize("python_exe", _INTERPRETERS, ids=_interpreter_id)
def test_deeply_nested_flow_sequence_entry_cannot_crash_the_interpreter(tmp_path, python_exe):
    """~29,000 levels of plain bracketed flow-sequence nesting, no anchor reused anywhere -- the
    shape the finding describes: a ~200 KB entry of nested flow sequences passes the byte cap
    and is charged nothing by the expansion cap. Refused cleanly instead of killing the process
    (proven at the base commit by hand: exit -11 under python 3.11.18)."""
    path = tmp_path / "entry.yaml"
    path.write_text("bomb: " + "[" * LEVELS + "1" + "]" * LEVELS + "\n", encoding="utf-8")
    result = _crash_proof_fields(path, python_exe)
    assert result.returncode >= 0, (
        f"killed by signal {-result.returncode} under {python_exe} instead of refusing cleanly; "
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert result.returncode == 0, result.stdout + result.stderr  # the CLI always exits 0
    assert json.loads(result.stdout)["BAD"] == "entry yaml is empty or unparseable"


@pytest.mark.parametrize("python_exe", _INTERPRETERS, ids=_interpreter_id)
def test_compact_block_sequence_entry_cannot_crash_the_interpreter(tmp_path, python_exe):
    """A compact block sequence (``"- " * N``) nests with no bracket at all -- the shape
    hermes_yaml.py's own pre-round-2 text scan undercounted to depth 0. The real fix reuses
    hermes_yaml's event-driven scan, which reads the same token stream the composer would and
    cannot be fooled by it (proven at the base commit by hand: exit -11 under python 3.11.18)."""
    path = tmp_path / "entry.yaml"
    path.write_text("bomb:\n" + "- " * LEVELS + "x\n", encoding="utf-8")
    result = _crash_proof_fields(path, python_exe)
    assert result.returncode >= 0, (
        f"killed by signal {-result.returncode} under {python_exe} instead of refusing cleanly; "
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["BAD"] == "entry yaml is empty or unparseable"


@pytest.mark.parametrize("python_exe", _INTERPRETERS, ids=_interpreter_id)
def test_unclosed_quote_in_plain_scalar_entry_cannot_crash_the_interpreter(tmp_path, python_exe):
    """An apostrophe inside an ordinary plain scalar (``don't``) is legal YAML -- a quote only
    delimits a scalar at its *start* -- but a naive text scan enters quoted-scalar state on any
    quote character anywhere, undercounting every bracket after it to depth 0 (proven at the
    base commit by hand: exit -11 under python 3.11.18)."""
    path = tmp_path / "entry.yaml"
    path.write_text("a: don't\nbomb: " + "[" * LEVELS + "\n", encoding="utf-8")
    result = _crash_proof_fields(path, python_exe)
    assert result.returncode >= 0, (
        f"killed by signal {-result.returncode} under {python_exe} instead of refusing cleanly; "
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["BAD"] == "entry yaml is empty or unparseable"
