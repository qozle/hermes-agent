"""Unicode-range split-token tests for agent.redact's control-char scrubber.

Split out of tests/agent/test_redact.py to keep that file under the repo's
2,000-line file-size health ratchet (scripts/check --only health).
"""

import pytest

from agent.redact import redact_sensitive_text


@pytest.fixture(autouse=True)
def _ensure_redaction_enabled(monkeypatch):
    """Ensure HERMES_REDACT_SECRETS is not disabled by prior test imports."""
    monkeypatch.delenv("HERMES_REDACT_SECRETS", raising=False)
    # Also patch the module-level snapshot so it reflects the cleared env var
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)


class TestControlCharSplitTokens:
    """Tokens split by control/zero-width chars must still mask — #77484."""

    def _assert_split_masked(self, text, tok):
        # Bare token (no KEY= context). Assert the LONGEST FRAGMENT is gone
        # from the result: the token is split in the input, so `tok` (whole,
        # contiguous) is absent from ANY output — even one that leaks every
        # fragment verbatim (review finding: whole-token assertion is a false
        # negative; the tail fragment appears contiguously in the leak).
        result = redact_sensitive_text(text, force=True)
        longest = max(tok[10:], tok[:10], key=len)
        assert longest not in result

    def test_c1_control_split_token_masks(self):
        """F1983: the old class covered only \\x00-\\x1f/\\x7f, not the C1 range U+0080-U+009F —
        a credential split by a C1 control (e.g. NEL U+0085) escaped the contiguous prefix regex
        and was printed in cleartext. Red on dev 36362867."""
        tok = "ghp_abcdef1234567890ABCDEF1234567890abcdef"
        for c1 in ("\u0085", "\u0090"):
            self._assert_split_masked(f"{tok[:10]}{c1}{tok[10:]}", tok)

    def test_bidi_isolate_split_token_masks(self):
        """F1983: a directional isolate (U+2066-U+2069) also escaped the old class, which only
        went as far as the single word-joiner U+2060. Red on dev 36362867."""
        tok = "ghp_" + "A1b2C3d4E5f6G7h8I9j0"
        self._assert_split_masked(f"{tok[:10]}\u2066{tok[10:]}", tok)

    def test_soft_hyphen_split_token_masks(self):
        """F1987: U+00AD (soft hyphen, category Cf, invisible in most renderers) was not in the
        shared class at all — a27c9cd16e still missed most of Cf. Red on dev 36362867 and on
        a27c9cd16e."""
        tok = "ghp_" + "A1b2C3d4E5f6G7h8I9j0"
        self._assert_split_masked(f"{tok[:10]}\u00ad{tok[10:]}", tok)

    def test_tag_character_split_token_masks(self):
        """F1987: the deprecated language-tag block (U+E0001, U+E0020-U+E007F — invisible,
        usable for text smuggling) was not in the shared class either. Red on dev 36362867 and
        on a27c9cd16e."""
        tok = "ghp_" + "A1b2C3d4E5f6G7h8I9j0"
        self._assert_split_masked(f"{tok[:10]}\U000e0041{tok[10:]}", tok)

    def test_narrow_no_break_space_split_token_still_masks(self):
        """F1987: dev's class carried U+2028-U+202f; a27c9cd16e's shared class stops at
        U+202e, silently dropping U+202f (narrow no-break space) from the secret-split
        detector while widening the path-refusal check (which must not flag it — macOS
        screenshot filenames carry it). Must stay green here with the fix in place."""
        tok = "ghp_" + "A1b2C3d4E5f6G7h8I9j0"
        self._assert_split_masked(f"{tok[:10]}\u202f{tok[10:]}", tok)
