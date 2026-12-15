"""Tests for the shared bounded sentinel/config reader (agent/sentinel_io.py).

agent/worker_pause.py (WORKER_PAUSE), agent/estop.py (ESTOP) and hermes_cli/kanban_db.py (the
board's config.yaml) all delegate their bounded, non-blocking read to
``read_bounded_regular_file`` here, and their ``reason``-style free text through
``normalize_reason_text``. These tests exercise the shared primitives directly so a regression
in any one of the three call sites (swapping back to a blocking open, dropping the type check,
or a read-whole-then-measure shape that defeats the byte cap) is caught at the source.
"""
from __future__ import annotations

import errno
import os
import threading

import pytest

from agent import sentinel_io as sio


@pytest.mark.platforms("posix")
def test_fifo_does_not_block():
    """F1443: a FIFO at the path must never hang the read. Run on a background thread with a
    hard join deadline so a regression fails fast instead of hanging the whole test process."""
    import tempfile
    tmp_dir = tempfile.mkdtemp()
    fifo_path = os.path.join(tmp_dir, "sentinel_fifo")
    os.mkfifo(fifo_path)

    result: dict = {}

    def _call():
        try:
            sio.read_bounded_regular_file(fifo_path, max_bytes=1024)
        except OSError as exc:
            result["error"] = exc

    thread = threading.Thread(target=_call, daemon=True)
    thread.start()
    thread.join(timeout=5.0)
    assert not thread.is_alive(), "read_bounded_regular_file blocked on a FIFO instead of returning"
    assert result.get("error") is not None
    assert result["error"].errno == errno.EINVAL


def test_directory_at_the_path_is_rejected(tmp_path):
    a_dir = tmp_path / "a_dir"
    a_dir.mkdir()
    with pytest.raises(OSError) as exc_info:
        sio.read_bounded_regular_file(a_dir, max_bytes=1024)
    assert exc_info.value.errno == errno.EINVAL


def test_missing_path_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        sio.read_bounded_regular_file(tmp_path / "does_not_exist", max_bytes=1024)


def test_file_within_the_cap_is_read_whole(tmp_path):
    path = tmp_path / "ok.txt"
    path.write_text("hello world", encoding="utf-8")
    assert sio.read_bounded_regular_file(path, max_bytes=1024) == "hello world"


def test_file_over_the_cap_raises_efbig_via_the_stat_fast_path(tmp_path):
    path = tmp_path / "big.txt"
    path.write_text("x" * 2000, encoding="utf-8")
    with pytest.raises(OSError) as exc_info:
        sio.read_bounded_regular_file(path, max_bytes=1000)
    assert exc_info.value.errno == errno.EFBIG


def test_oversized_file_never_reads_past_the_cap_plus_one(tmp_path, monkeypatch):
    """The cap must hold on bytes ACTUALLY READ, not just on a post-hoc length check — a mutant
    that reads the whole file in one shot and only then measures its length (``if
    len(os.read(fd, 10**8)) > max_bytes:`` in place of the ``st_size`` fast path) still raises
    the same ``OSError`` here, so the oversize-is-unreadable behavior alone can't tell them
    apart. Wrap ``os.read`` to add up every chunk this call ever requests/receives and assert
    the running total never exceeds ``max_bytes + 1`` — a wrapper around a one-shot
    ``os.read(fd, 10**8)`` call would report the whole file's length and fail this assertion.
    """
    max_bytes = 1000
    path = tmp_path / "big.txt"
    path.write_text("x" * (max_bytes + 5000), encoding="utf-8")

    real_read = sio.os.read
    totals: list = []

    def _counting_read(fd, n):
        chunk = real_read(fd, n)
        totals.append(len(chunk))
        return chunk

    monkeypatch.setattr(sio.os, "read", _counting_read)

    with pytest.raises(OSError) as exc_info:
        sio.read_bounded_regular_file(path, max_bytes=max_bytes)
    assert exc_info.value.errno == errno.EFBIG
    assert sum(totals) <= max_bytes + 1, (
        f"read {sum(totals)} bytes off a file over the {max_bytes}-byte cap; the read must stop "
        f"at {max_bytes + 1} bytes, never load the whole oversized file to find out it's oversized"
    )


def test_encoding_and_errors_are_honored(tmp_path):
    path = tmp_path / "bom.txt"
    path.write_bytes(b"\xef\xbb\xbf{\"a\": 1}")
    assert sio.read_bounded_regular_file(path, max_bytes=1024, encoding="utf-8-sig") == '{"a": 1}'

    path2 = tmp_path / "bad_utf8.txt"
    path2.write_bytes(b"ok \xff\xfe garbage")
    out = sio.read_bounded_regular_file(path2, max_bytes=1024, encoding="utf-8", errors="replace")
    assert out.startswith("ok ")


def test_reason_breaks_collapsed_to_single_space_and_capped():
    raw = ("line one\nline two\u2028line three\r\n" * 10) + ("x" * 500)
    out = sio.normalize_reason_text(raw, max_chars=120)
    assert len(out) <= 120
    assert "\n" not in out and "\r" not in out and "\u2028" not in out


def test_reason_control_characters_dropped():
    raw = "ok\x00\x1b[31mred\x7fmore"
    out = sio.normalize_reason_text(raw, max_chars=120)
    assert "\x00" not in out and "\x1b" not in out and "\x7f" not in out


def test_reason_non_ascii_passes_through():
    raw = "日本語テスト"
    assert sio.normalize_reason_text(raw, max_chars=120) == raw


def test_reason_default_cap_is_120():
    assert sio.DEFAULT_MAX_REASON_CHARS == 120
    assert len(sio.normalize_reason_text("x" * 500)) == 120


def test_reason_bidi_override_dropped():
    """F-bidi: a RIGHT-TO-LEFT OVERRIDE (U+202E, category Cf) can reorder how the reason
    displays without changing its bytes. The old hand-built ASCII-range filter let it straight
    through (only C0/DEL/C1 were dropped); this is red on the base."""
    raw = "paused by worker\u202e reversed tail"
    out = sio.normalize_reason_text(raw, max_chars=120)
    assert "\u202e" not in out


def test_reason_isolate_control_dropped():
    """F-isolate: a directional isolate (U+2066-U+2069, category Cf) is a format character the
    old ASCII-range filter also let through unchanged; this is red on the base."""
    for isolate in ("\u2066", "\u2067", "\u2068", "\u2069"):
        out = sio.normalize_reason_text(f"before{isolate}after", max_chars=120)
        assert isolate not in out, f"{isolate!r} survived normalize_reason_text"


def test_reason_line_separator_character_dropped():
    """U+2028 (LINE SEPARATOR) must not reach the caller either way: REASON_BREAKS collapses it
    to a space before the printable filter ever runs, and the filter itself (every non-printable
    code point, category Zl included) would catch it even if that first pass did not."""
    out = sio.normalize_reason_text("before\u2028after", max_chars=120)
    assert "\u2028" not in out


def test_reason_ordinary_non_ascii_text_survives_the_widened_filter():
    """The widened filter must stay a category test (Cc/Cf/Zl/Zp/Zs-minus-space), not an
    ASCII-only one: accented Latin text and CJK text carry no control/format/separator code
    points and must come back byte-for-byte."""
    raw = "café naïve déjà vu — 日本語のテスト文章"
    assert sio.normalize_reason_text(raw, max_chars=200) == raw


def test_reason_other_space_separators_become_a_plain_space():
    """F-space: a category-Zs separator other than the ASCII space (NBSP U+00A0, the CJK
    ideographic space U+3000) must not vanish — ``str.isprintable()`` alone treats both as
    non-printable and the naive fix (drop everything it rejects) runs the words either side
    together ("quota\\u00a0reached" -> "quotareached"). Red at cc67e59033."""
    assert sio.normalize_reason_text("quota\u00a0reached 10\u00a0000", max_chars=120) == (
        "quota reached 10 000"
    )
    assert sio.normalize_reason_text("日本\u3000語", max_chars=120) == "日本 語"


def test_reason_zero_width_joiner_still_dropped():
    """The Zs-to-space carve-out must not widen to other format characters: ZWJ/ZWNJ (category
    Cf, not Zs) still has to be dropped outright, exactly as plain ``isprintable()`` already
    dropped it — this is what splits an emoji ZWJ sequence or changes a Persian spelling, and
    the fix must not accidentally turn it into a space too."""
    out = sio.normalize_reason_text("left\u200dright", max_chars=120)
    assert out == "leftright"
    assert "\u200d" not in out
