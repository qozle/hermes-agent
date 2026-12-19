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
"""

from __future__ import annotations

import json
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
