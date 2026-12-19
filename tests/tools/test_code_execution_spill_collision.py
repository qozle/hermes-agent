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

import pytest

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

    def test_matching_bytes_are_reused_without_a_write_touching_the_file(self):
        """'Never write over an existing file: same bytes means reuse without writing' — a
        rerun whose bytes already match the stored file must not even open it for write."""
        with patch("tools.code_execution_tool._content_digest", return_value="feedface0001"):
            first = _spill_full_stdout("rerun payload\n")
            mtime_before = os.stat(first).st_mtime_ns
            ino_before = os.stat(first).st_ino
            with patch("tools.spill_safety.write_text_exclusive") as mock_write:
                second = _spill_full_stdout("rerun payload\n")
            mock_write.assert_not_called()

        self.assertEqual(first, second)
        self.assertEqual(os.stat(second).st_ino, ino_before)
        self.assertEqual(os.stat(second).st_mtime_ns, mtime_before)

    def test_check_then_write_race_does_not_clobber_the_winner(self):
        """Another spill can create the chosen empty slot between the existence check and the
        write: the write must be an exclusive create (never ``overwrite=True``) so the OS
        decides the race, and the loser must re-probe instead of ever unlinking what the
        winner already wrote. Red at 7468c85aa1 on the second assertion (the base always
        passes ``overwrite=True``, so it unlinks and overwrites whatever just won the race);
        green at head, where the exclusive create raises ``FileExistsError`` and the loser
        moves to the next numbered suffix."""
        from pathlib import Path
        from tools.spill_safety import write_text_exclusive as real_write_text_exclusive

        calls = {"n": 0}

        def racing_write(path, text, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                # Simulate a concurrent spill winning the race for this exact slot: it creates
                # the file between our FileNotFoundError check and our own write attempt.
                Path(path).write_text("OTHER RUN'S OUTPUT", encoding="utf-8")
            return real_write_text_exclusive(path, text, **kwargs)

        with patch("tools.code_execution_tool._content_digest", return_value="deadbeefcafe"), \
             patch("tools.spill_safety.write_text_exclusive", side_effect=racing_write):
            path = _spill_full_stdout("MY RUN\n")

        self.assertIsNotNone(path)
        with open(path, encoding="utf-8") as f:
            self.assertEqual(f.read(), "MY RUN\n", "this run's own path must read back its own bytes")

        base_path = Path(path).parent / "stdout-deadbeefcafe.txt"
        with open(base_path, encoding="utf-8") as f:
            self.assertEqual(f.read(), "OTHER RUN'S OUTPUT",
                              "the run that actually won the race must keep its recorded bytes")

    def test_probe_exhaustion_returns_none_instead_of_overwriting_the_base_path(self):
        """When every probed slot already holds different content, the write must fail (None)
        rather than ever falling back to overwriting the first run's path. Red at 7468c85aa1
        on the ``assertIsNone`` (the base falls back to the base path and overwrites it)."""
        with patch("tools.code_execution_tool._content_digest", return_value="deadbeefcaff"), \
             patch("tools.code_execution_tool._MAX_SPILL_COLLISION_PROBES", 2):
            p0 = _spill_full_stdout("first\n")
            p1 = _spill_full_stdout("second\n")
            p2 = _spill_full_stdout("third\n")

        self.assertIsNotNone(p0)
        self.assertIsNotNone(p1)
        self.assertIsNone(p2, "exhausting every probe slot must fail the write, never reuse p0")
        with open(p0, encoding="utf-8") as f:
            self.assertEqual(f.read(), "first\n", "p0's recorded bytes must survive a failed third spill")

    def test_bom_normalised_compare_no_longer_treats_two_different_byte_strings_as_equal(self):
        """A stored '\\ufeffX' and a new 'X' encode to different bytes; the compare must read
        raw bytes (never decode with utf-8-sig, which strips a leading BOM and would make them
        read as equal). Red at 7468c85aa1 on the ``assertNotEqual`` (the base's text compare
        equates them and reuses — then unconditionally overwrites — the first run's path)."""
        from pathlib import Path

        with patch("tools.code_execution_tool._content_digest", return_value="deadbeefcafd"):
            q0 = _spill_full_stdout("\ufeffpayload\n")
            q1 = _spill_full_stdout("payload\n")

        self.assertIsNotNone(q0)
        self.assertIsNotNone(q1)
        self.assertNotEqual(q0, q1, "different byte content must not share one path")
        with open(q0, encoding="utf-8") as f:
            self.assertEqual(f.read(), "\ufeffpayload\n", "q0's path must still read back its own bytes")

    @pytest.mark.platforms("windows")
    def test_identical_payloads_still_coalesce_to_one_file_on_windows(self):
        """Windows-only copy of ``test_identical_payloads_still_coalesce_to_one_file``: on a
        real Windows host, ``write_text_exclusive``'s text-mode open translates every "\\n" the
        write puts on disk to "\\r\\n" (``os.linesep``). ``_resolve_spill_path`` must still
        compare equal on an identical rerun — i.e. it must pass ``newline=""`` through so the
        bytes it writes are exactly ``stdout_text.encode()``, the same bytes it compares against
        on the next call — or every rerun bumps to a new numbered file and, once
        ``_MAX_SPILL_COLLISION_PROBES`` is exhausted, the spill starts returning ``None``.
        Skipped on every non-Windows CI lane and locally; see
        ``windows_newline_spill_probe.py`` (not committed — a one-off diagnostic pasted into
        the PR body) for simulated red/green evidence gathered on a non-Windows host."""
        text = "identical rerun output on windows\n" * 200

        path_a = _spill_full_stdout(text)
        path_b = _spill_full_stdout(text)

        self.assertIsNotNone(path_a)
        self.assertEqual(path_a, path_b)
        # Read as bytes: on Windows this also proves the stored bytes are exactly what the
        # compare in _resolve_spill_path uses (stdout_text.encode()), not CRLF-translated.
        from pathlib import Path

        self.assertEqual(Path(path_a).read_bytes(), text.encode("utf-8"))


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
