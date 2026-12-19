#!/usr/bin/env python3
"""A short (48-bit) content digest names the execute_code stdout spill file; this file proves a
digest match between two DIFFERENT runs never discards one run's recorded output in favor of the
other, and that the path handed back in ``metadata["stdout_spill_path"]`` always reads back the
bytes of the run that produced it. Regression coverage for F1993 (2026-12-18 findings review,
seen by the security review on t_23bdcddf).

Forcing a real SHA-256 short-digest collision is birthday work (~2^24 trials); these tests inject
``_content_digest`` instead of spending it.
"""

import os
import unittest
from unittest.mock import patch

os.environ["TERMINAL_ENV"] = "local"

from tools.code_execution_tool import (
    MAX_STDOUT_BYTES,
    _resolve_spill_path,
    _spill_full_stdout,
    _truncate_stdout_text,
)


class TestSpillCollisionSafety(unittest.TestCase):
    """``_spill_full_stdout`` / ``_resolve_spill_path`` under a forced short-digest collision."""

    def test_colliding_digest_does_not_destroy_the_first_run(self):
        """Two different payloads forced to the same short key: the second write must not
        destroy the first, and the path handed back for each run reads back that run's own
        bytes."""
        first_text = "first run's output\n" * 100
        second_text = "second run's COMPLETELY DIFFERENT output\n" * 50
        self.assertNotEqual(first_text, second_text)

        with patch("tools.code_execution_tool._content_digest", return_value="deadbeefcafe"):
            first_path = _spill_full_stdout(first_text)
            second_path = _spill_full_stdout(second_text)

        self.assertIsNotNone(first_path)
        self.assertIsNotNone(second_path)
        # The collision must not collapse both runs onto one file.
        self.assertNotEqual(first_path, second_path)

        with open(first_path, encoding="utf-8") as f:
            self.assertEqual(f.read(), first_text)
        with open(second_path, encoding="utf-8") as f:
            self.assertEqual(f.read(), second_text)

    def test_three_way_collision_keeps_every_run_distinct(self):
        """The same forced key hit by three different payloads in a row: every earlier file
        must still read back its own run's bytes after the later ones land."""
        texts = [f"run {i} payload {'x' * 37}\n" * (i + 1) for i in range(3)]
        paths = []
        with patch("tools.code_execution_tool._content_digest", return_value="0123456789ab"):
            for text in texts:
                path = _spill_full_stdout(text)
                self.assertIsNotNone(path)
                paths.append(path)

        self.assertEqual(len(set(paths)), 3, "each colliding run must land on its own path")
        for path, text in zip(paths, texts):
            with open(path, encoding="utf-8") as f:
                self.assertEqual(f.read(), text)

    def test_identical_payloads_still_coalesce_to_one_file(self):
        """Two IDENTICAL payloads (a genuine rerun) still coalesce to one file and one path —
        the fix must not turn every rerun into a new file."""
        text = "identical rerun output\n" * 200

        path_a = _spill_full_stdout(text)
        path_b = _spill_full_stdout(text)

        self.assertIsNotNone(path_a)
        self.assertEqual(path_a, path_b)
        with open(path_a, encoding="utf-8") as f:
            self.assertEqual(f.read(), text)

    def test_resolve_spill_path_reuses_matching_bytes_without_probing_further(self):
        """Direct unit check: an existing file with the SAME bytes at the digest's base path is
        reused as-is (suffix 0), not bumped to a new numbered path."""
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            base = cache_dir / "stdout-feedface0000.txt"
            base.write_text("same bytes", encoding="utf-8")
            resolved = _resolve_spill_path(cache_dir, "feedface0000", "same bytes")
            self.assertEqual(resolved, base)


class TestSpillMetadataRoundTrip(unittest.TestCase):
    """``_truncate_stdout_text``'s ``metadata["stdout_spill_path"]`` under a forced collision —
    assert through the metadata the model actually receives, not through the helper."""

    def test_metadata_spill_path_reads_back_this_runs_own_bytes_under_collision(self):
        over_cap = MAX_STDOUT_BYTES + 10_000
        run_a = ("A" * over_cap) + "\nrun-a-tail-marker\n"
        run_b = ("B" * over_cap) + "\nrun-b-tail-marker\n"
        self.assertNotEqual(run_a, run_b)

        with patch("tools.code_execution_tool._content_digest", return_value="aaaaaaaaaaaa"):
            _text_a, meta_a = _truncate_stdout_text(run_a)
            _text_b, meta_b = _truncate_stdout_text(run_b)

        self.assertTrue(meta_a["stdout_truncated"])
        self.assertTrue(meta_b["stdout_truncated"])
        self.assertIn("stdout_spill_path", meta_a)
        self.assertIn("stdout_spill_path", meta_b)
        self.assertNotEqual(meta_a["stdout_spill_path"], meta_b["stdout_spill_path"])

        with open(meta_a["stdout_spill_path"], encoding="utf-8") as f:
            self.assertEqual(f.read(), run_a)
        with open(meta_b["stdout_spill_path"], encoding="utf-8") as f:
            self.assertEqual(f.read(), run_b)

        # The inline (head/tail) text and the warning still point at THIS run's own path.
        self.assertIn(meta_a["stdout_spill_path"], meta_a["warning"])
        self.assertIn(meta_b["stdout_spill_path"], meta_b["warning"])

    def test_metadata_spill_path_round_trips_without_a_forced_collision(self):
        """Same contract with the real digest (no injection): belt-and-braces on the plain path."""
        over_cap = MAX_STDOUT_BYTES + 5_000
        text = ("Z" * over_cap) + "\nplain-run-marker\n"

        rendered, meta = _truncate_stdout_text(text)

        self.assertTrue(meta["stdout_truncated"])
        self.assertIn("stdout_spill_path", meta)
        self.assertIn(meta["stdout_spill_path"], rendered + meta["warning"])
        with open(meta["stdout_spill_path"], encoding="utf-8") as f:
            self.assertEqual(f.read(), text)


class TestSpillFailureStillReturnsTruncatedOutput(unittest.TestCase):
    """A spill failure must stay best-effort: the truncated inline output still comes back,
    with no path, and nothing raises out of ``_truncate_stdout_text``."""

    def test_spill_write_failure_returns_truncated_text_with_no_path_and_no_raise(self):
        over_cap = MAX_STDOUT_BYTES + 5_000
        text = ("Q" * over_cap) + "\nnever-persisted-marker\n"

        with patch("tools.code_execution_tool._spill_full_stdout", return_value=None):
            rendered, meta = _truncate_stdout_text(text)

        self.assertTrue(meta["stdout_truncated"])
        self.assertNotIn("stdout_spill_path", meta)
        # The warning falls back to the no-path wording (advises a narrower re-run instead).
        self.assertIn("narrower output", meta["warning"])
        # Inline head/tail output is still present despite the spill failure.
        self.assertIn("never-persisted-marker", rendered)

    def test_underlying_write_exception_is_swallowed_and_returns_none(self):
        """Exercise the real exception path inside _spill_full_stdout (not just a mocked
        return), proving a disk/write failure never raises out to the caller."""
        with patch("hermes_constants.get_hermes_dir", side_effect=OSError("disk full")):
            path = _spill_full_stdout("some stdout text")

        self.assertIsNone(path)


if __name__ == "__main__":
    unittest.main()
