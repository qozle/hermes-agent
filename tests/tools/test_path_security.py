"""Tests for tools/path_security.py::has_unsafe_path_chars.

F1986: the class used to cover C0, DEL, NEL and the Zl/Zp separators but not a bidi override or
an isolate, so a model-emitted path carrying one of those was not refused.
"""
from __future__ import annotations

from tools.path_security import has_unsafe_path_chars


def test_ordinary_path_is_safe():
    assert has_unsafe_path_chars("skills/my-skill/SKILL.md") is False
    assert has_unsafe_path_chars("/home/user/.hermes/cron/jobs.json") is False


def test_bidi_override_is_unsafe():
    """F1986: U+202E (RIGHT-TO-LEFT OVERRIDE) can make a path read differently than its bytes.
    Red on dev 36362867."""
    assert has_unsafe_path_chars("skills/report\u202egnp.exe") is True


def test_bidi_isolate_is_unsafe():
    """F1986: a directional isolate (U+2066-U+2069) was not in the old class either.
    Red on dev 36362867."""
    assert has_unsafe_path_chars("skills/report\u2066.md") is True


def test_c0_control_and_separators_still_unsafe():
    """Pre-existing coverage must survive the widening."""
    assert has_unsafe_path_chars("skills/report\x00.md") is True
    assert has_unsafe_path_chars("skills/report\nmore.md") is True
    assert has_unsafe_path_chars("skills/report\u2028more.md") is True
