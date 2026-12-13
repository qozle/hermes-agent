"""Card t_760568c9: live per-seat usage snapshot for the board's Usage tab.

Every successful Anthropic reply already carries
``anthropic-ratelimit-unified-{5h,7d}-{utilization,reset}`` headers. ``RateLimitCreditsMixin.
_capture_live_usage`` saves the calling pool seat's figures to ``usage-live/<label>.json`` under
this process's own Hermes home: version 1, label, read_at, ``session`` (from the 5h headers) and
``weekly_all`` (from the 7d headers), each as ``pct``/``resets_at``. Covers the real seat3 example
from the card body, the pool/label guards, the null-on-bad-value guard, and the fail-open
read-only-folder guard, plus (round 1 of review) the real streamed Anthropic turn a normal reply
actually takes: ``_interruptible_streaming_api_call`` -> ``_call_anthropic`` ->
``_anthropic_stream_created`` now also calls ``_capture_live_usage``, not just the side path
``_anthropic_messages_create`` exercised by ``TestHappyPath`` above.
"""

from __future__ import annotations

import json
import stat
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.credential_pool import CredentialPool, PooledCredential
from agent.rate_limit_credits import RateLimitCreditsMixin

_BASE = "https://api.anthropic.com"

# Real seat3 headers quoted in the card body.
_SEAT3_HEADERS = {
    "anthropic-ratelimit-unified-5h-utilization": "0.82",
    "anthropic-ratelimit-unified-5h-reset": "1797130200",
    "anthropic-ratelimit-unified-7d-utilization": "0.1",
    "anthropic-ratelimit-unified-7d-reset": "1797717600",
}
# Independently computed (date -u -d @1797130200 / @1797717600, not copy-pasted from the code
# under test) so a reversed/mis-scaled conversion in production would still be caught.
_SEAT3_5H_RESET_ISO = "2026-12-13T02:50:00Z"
_SEAT3_7D_RESET_ISO = "2026-12-19T22:00:00Z"


def _entry(entry_id: str, label: str) -> PooledCredential:
    return PooledCredential(provider="anthropic", id=entry_id, label=label, auth_type="oauth",
                            priority=0, source="manual", access_token=f"tok-{entry_id}")


def _pool(*entries: PooledCredential) -> CredentialPool:
    return CredentialPool(provider="anthropic", entries=list(entries))


class _Agent(RateLimitCreditsMixin):
    """Minimal stand-in carrying only what ``_capture_live_usage`` reads off ``AIAgent``."""

    def __init__(self, pool=None, entry_id=None):
        self._credential_pool = pool
        self._credential_pool_entry_id = entry_id


def _response(headers: dict, status_code: int = 200) -> SimpleNamespace:
    return SimpleNamespace(status_code=status_code, headers=headers)


def _snapshot_path(home, label: str):
    return home / "usage-live" / f"{label}.json"


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A writable Hermes home dedicated to this test (on top of the autouse per-test isolation)."""
    live_home = tmp_path / "hermes_home"
    live_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(live_home))
    return live_home


class TestHappyPath:
    def test_real_seat3_headers_write_pct_and_reset_times(self, home):
        agent = _Agent(pool=_pool(_entry("e1", "seat3")), entry_id="e1")
        agent._capture_live_usage(_response(dict(_SEAT3_HEADERS)))

        path = _snapshot_path(home, "seat3")
        assert path.exists()
        data = json.loads(path.read_text())
        assert data["version"] == 1
        assert data["label"] == "seat3"
        assert data["session"] == {"pct": pytest.approx(82.0), "resets_at": _SEAT3_5H_RESET_ISO}
        assert data["weekly_all"] == {"pct": pytest.approx(10.0), "resets_at": _SEAT3_7D_RESET_ISO}
        read_at = datetime.strptime(data["read_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
        assert abs((datetime.now(UTC) - read_at).total_seconds()) < 60

    def test_file_is_0600_and_folder_is_0700(self, home):
        agent = _Agent(pool=_pool(_entry("e1", "seat3")), entry_id="e1")
        agent._capture_live_usage(_response(dict(_SEAT3_HEADERS)))

        path = _snapshot_path(home, "seat3")
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700

    def test_only_5h_header_present_still_writes_with_weekly_all_null(self, home):
        agent = _Agent(pool=_pool(_entry("e1", "seat3")), entry_id="e1")
        agent._capture_live_usage(_response({
            "anthropic-ratelimit-unified-5h-utilization": "0.5",
            "anthropic-ratelimit-unified-5h-reset": "1797130200",
        }))

        data = json.loads(_snapshot_path(home, "seat3").read_text())
        assert data["session"] == {"pct": pytest.approx(50.0), "resets_at": _SEAT3_5H_RESET_ISO}
        assert data["weekly_all"] == {"pct": None, "resets_at": None}

    def test_non_2xx_reply_writes_nothing(self, home):
        agent = _Agent(pool=_pool(_entry("e1", "seat3")), entry_id="e1")
        agent._capture_live_usage(_response(dict(_SEAT3_HEADERS), status_code=429))
        assert not _snapshot_path(home, "seat3").exists()

    def test_no_relevant_headers_writes_nothing(self, home):
        agent = _Agent(pool=_pool(_entry("e1", "seat3")), entry_id="e1")
        agent._capture_live_usage(_response({"content-type": "application/json"}))
        assert not _snapshot_path(home, "seat3").exists()


class TestPoolAndLabelGuards:
    """'No pool, no label, or a label that is not plain letters, digits, dot, dash or underscore:
    save nothing.'"""

    def test_no_pool_writes_nothing(self, home):
        agent = _Agent(pool=None, entry_id="e1")
        agent._capture_live_usage(_response(dict(_SEAT3_HEADERS)))
        assert not list((home / "usage-live").glob("*.json")) if (home / "usage-live").exists() else True

    def test_no_entry_id_writes_nothing(self, home):
        agent = _Agent(pool=_pool(_entry("e1", "seat3")), entry_id=None)
        agent._capture_live_usage(_response(dict(_SEAT3_HEADERS)))
        assert not (home / "usage-live").exists()

    def test_entry_id_matches_no_pool_row_writes_nothing(self, home):
        agent = _Agent(pool=_pool(_entry("e1", "seat3")), entry_id="unknown-id")
        agent._capture_live_usage(_response(dict(_SEAT3_HEADERS)))
        assert not (home / "usage-live").exists()

    def test_empty_label_writes_nothing(self, home):
        agent = _Agent(pool=_pool(_entry("e1", "")), entry_id="e1")
        agent._capture_live_usage(_response(dict(_SEAT3_HEADERS)))
        assert not (home / "usage-live").exists()

    @pytest.mark.parametrize("bad_label", ["seat 3", "seat/3", "seat;rm -rf", "seat\n3", "seat$3"])
    def test_label_outside_the_plain_shape_writes_nothing(self, home, bad_label):
        agent = _Agent(pool=_pool(_entry("e1", bad_label)), entry_id="e1")
        agent._capture_live_usage(_response(dict(_SEAT3_HEADERS)))
        assert not (home / "usage-live").exists()

    @pytest.mark.parametrize("good_label", ["seat3", "seat-3", "seat_3", "seat.3", "SEAT3"])
    def test_label_inside_the_plain_shape_writes(self, home, good_label):
        agent = _Agent(pool=_pool(_entry("e1", good_label)), entry_id="e1")
        agent._capture_live_usage(_response(dict(_SEAT3_HEADERS)))
        assert _snapshot_path(home, good_label).exists()


class TestNullOnBadValue:
    """'A header that is missing or not a finite number gives null.'"""

    def test_nan_utilization_gives_null_pct(self, home):
        agent = _Agent(pool=_pool(_entry("e1", "seat3")), entry_id="e1")
        agent._capture_live_usage(_response({
            "anthropic-ratelimit-unified-5h-utilization": "NaN",
            "anthropic-ratelimit-unified-5h-reset": "1797130200",
        }))
        data = json.loads(_snapshot_path(home, "seat3").read_text())
        assert data["session"]["pct"] is None
        assert data["session"]["resets_at"] == _SEAT3_5H_RESET_ISO

    def test_infinite_utilization_gives_null_pct(self, home):
        agent = _Agent(pool=_pool(_entry("e1", "seat3")), entry_id="e1")
        agent._capture_live_usage(_response({
            "anthropic-ratelimit-unified-5h-utilization": "inf",
        }))
        data = json.loads(_snapshot_path(home, "seat3").read_text())
        assert data["session"]["pct"] is None

    def test_text_reset_gives_null_resets_at(self, home):
        agent = _Agent(pool=_pool(_entry("e1", "seat3")), entry_id="e1")
        agent._capture_live_usage(_response({
            "anthropic-ratelimit-unified-5h-utilization": "0.82",
            "anthropic-ratelimit-unified-5h-reset": "not-a-number",
        }))
        data = json.loads(_snapshot_path(home, "seat3").read_text())
        assert data["session"]["pct"] == pytest.approx(82.0)
        assert data["session"]["resets_at"] is None

    def test_missing_7d_headers_give_null_weekly_all(self, home):
        agent = _Agent(pool=_pool(_entry("e1", "seat3")), entry_id="e1")
        agent._capture_live_usage(_response({
            "anthropic-ratelimit-unified-5h-utilization": "0.82",
            "anthropic-ratelimit-unified-5h-reset": "1797130200",
        }))
        data = json.loads(_snapshot_path(home, "seat3").read_text())
        assert data["weekly_all"] == {"pct": None, "resets_at": None}


class TestReadOnlyFolder:
    def test_read_only_folder_raises_nothing(self, home, monkeypatch):
        """'Never raise, never slow the reply.' A read-only ``usage-live/`` folder surfaces to the
        atomic writer as a ``PermissionError`` — raised directly here (rather than via a real
        chmod) because a CI container commonly runs as root, where POSIX permission bits on a
        directory the process owns are not enforced, which would make a chmod-based repro flaky."""
        import utils as utils_module

        def _raise_permission_denied(*args, **kwargs):
            raise PermissionError(13, "Permission denied")

        monkeypatch.setattr(utils_module, "atomic_json_write", _raise_permission_denied)
        agent = _Agent(pool=_pool(_entry("e1", "seat3")), entry_id="e1")
        agent._capture_live_usage(_response(dict(_SEAT3_HEADERS)))  # must not raise
        assert not _snapshot_path(home, "seat3").exists()


class TestStreamedAnthropicTurn:
    """Round 1 of review: the save only ran on the side path ``_anthropic_messages_create``; a
    normal reply streams (``_should_stream`` defaults True) and never reached
    ``_capture_live_usage``. These drive the REAL streamed Anthropic turn end to end — the exact
    entry point a normal reply takes — with a pool seat set on the agent, through
    ``AIAgent._interruptible_streaming_api_call``."""

    @staticmethod
    def _stream_cm(final_message, events, response):
        stream = MagicMock()
        stream.__iter__ = MagicMock(return_value=iter(events))
        stream.get_final_message = MagicMock(return_value=final_message)
        stream.response = response
        cm = MagicMock()
        cm.__enter__ = MagicMock(return_value=stream)
        cm.__exit__ = MagicMock(return_value=False)
        return cm

    @staticmethod
    def _event(event_type, **fields):
        return SimpleNamespace(type=event_type, **fields)

    def _streaming_agent(self):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key", base_url=_BASE, model="claude-test",
            quiet_mode=True, skip_context_files=True, skip_memory=True,
        )
        agent.api_mode = "anthropic_messages"
        agent._interrupt_requested = False
        agent._anthropic_client = MagicMock()
        agent._anthropic_api_key = "test-key"
        agent._create_request_anthropic_client = lambda *args, **kwargs: agent._anthropic_client
        # The pool seat a real reply resolves its label from (same shape as TestHappyPath).
        agent._credential_pool = _pool(_entry("e1", "seat3"))
        agent._credential_pool_entry_id = "e1"
        return agent

    def test_streamed_turn_writes_the_seat3_live_usage_snapshot(self, home):
        """Drives the stream to completion with the real seat3 headers on the stream's httpx
        response and asserts the file this normal reply leaves behind holds 82.0 and 10.0 — show
        this test red with the ``_capture_live_usage`` call removed from ``_anthropic_stream_created``
        (agent/chat_completion_helpers.py) before trusting it covers the defect."""
        agent = self._streaming_agent()
        response = SimpleNamespace(status_code=200, headers=dict(_SEAT3_HEADERS))
        completed = SimpleNamespace(content=[SimpleNamespace(type="text", text="done")], stop_reason="end_turn")
        agent._anthropic_client.messages.stream.return_value = self._stream_cm(
            completed,
            [
                self._event("message_start"),
                self._event("content_block_delta", delta=SimpleNamespace(type="text_delta", text="done")),
                self._event("message_stop"),
            ],
            response,
        )

        result = agent._interruptible_streaming_api_call({"model": "claude-test"})

        assert result is completed  # the turn itself is unaffected
        data = json.loads(_snapshot_path(home, "seat3").read_text())
        assert data["session"] == {"pct": pytest.approx(82.0), "resets_at": _SEAT3_5H_RESET_ISO}
        assert data["weekly_all"] == {"pct": pytest.approx(10.0), "resets_at": _SEAT3_7D_RESET_ISO}
