"""Egress hardening for the kanban -> notification centre hook (card t_e3ac01c1).

``post()`` used to follow a redirect with the plain URL opener (urllib's default
``HTTPRedirectHandler`` carries custom headers -- ``X-Notify-Token`` included -- onto
whatever host a 3xx response names) and accepted any scheme, so a misconfigured
``http://`` destination put the token on the wire in clear. ``build()`` sent the card
title and block reason / completion summary -- worker-written free text -- out exactly
as written, with no redaction pass at all.

These tests pin: a redirect is refused before the second request is ever built (the
target sees nothing, the post is reported as failed); a non-https, non-loopback
destination is refused before any socket opens; and worker text going through
``build()`` is run through the same scrub ``cron/wake_origin.py`` uses for its own
outward text.
"""
from __future__ import annotations

import http.server
import json
import threading
from types import SimpleNamespace
from unittest import mock

import pytest

from gateway import kanban_notification_centre as centre

# Synthetic vendor-prefixed key, long enough to trip the redactor; never a real credential
# (same convention as tests/cron/test_cron_delivery_redaction.py's FAKE_SECRET).
FAKE_SECRET = "sk-" + "A" * 32


class _FakeResp:
    def read(self): return b"{}"
    def __enter__(self): return self
    def __exit__(self, *a): return False


def _loopback_server(handler_cls):
    """A throwaway HTTP server on an OS-assigned loopback port, stopped by its own handle."""
    httpd = http.server.HTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, thread


# ── guard 1: a redirect is refused, never followed ──────────────────────────

def test_a_redirect_never_reaches_the_second_server_and_the_post_fails():
    """The reviewer's own PoC shape: two real loopback servers, one answering 302 to the
    other. The second server must see zero requests, and the token must never leave for it."""
    hits = {"count": 0, "token": None}

    class RedirectTarget(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits["count"] += 1
            hits["token"] = self.headers.get("X-Notify-Token")
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *a):
            pass

    target_httpd, target_thread = _loopback_server(RedirectTarget)
    try:
        target_port = target_httpd.server_address[1]

        class Redirector(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.send_response(302)
                self.send_header(
                    "Location", f"http://127.0.0.1:{target_port}/dashboard/api/notifications")
                self.end_headers()

            def log_message(self, *a):
                pass

        redirector_httpd, redirector_thread = _loopback_server(Redirector)
        try:
            base = f"http://127.0.0.1:{redirector_httpd.server_address[1]}"
            with pytest.raises(Exception):
                centre.post("red", "kanban", "T", "B", base_url=base, token="canary-token")
        finally:
            redirector_httpd.shutdown()
            redirector_thread.join(timeout=5)
    finally:
        target_httpd.shutdown()
        target_thread.join(timeout=5)

    assert hits["count"] == 0, "the redirect target received a request -- the token could have too"
    assert hits["token"] is None


def test_claim_reports_a_redirect_refusal_as_a_failed_post_not_a_claim(monkeypatch):
    """The platform ping must still fire when the centre's own post attempt is refused."""
    monkeypatch.setenv("NOTIFY_TOKEN", "t")
    monkeypatch.setenv("NOTIFY_URL", "https://dash.example")
    import urllib.error
    with mock.patch.object(centre, "post", side_effect=urllib.error.HTTPError("u", 302, "Found", {}, None)):
        ok = centre.claim(
            SimpleNamespace(kind="completed", payload={"summary": "s"}, id=1),
            SimpleNamespace(title="t", status="done"), "t_abc")
    assert ok is False


# ── guard 2: https, or loopback -- nothing else ─────────────────────────────

def test_http_to_a_non_loopback_destination_posts_nothing():
    with mock.patch.object(centre._OPENER, "open") as opener_open:
        with pytest.raises(ValueError):
            centre.post("red", "kanban", "T", "B", base_url="http://dash.example", token="tok")
    opener_open.assert_not_called()


def test_https_to_a_non_loopback_destination_is_allowed():
    with mock.patch.object(centre._OPENER, "open", return_value=_FakeResp()) as opener_open:
        centre.post("red", "kanban", "T", "B", base_url="https://dash.example", token="tok")
    opener_open.assert_called_once()


@pytest.mark.parametrize("base", ["http://127.0.0.1:8449", "http://localhost:8449", "http://[::1]:8449"])
def test_plain_http_on_loopback_is_allowed(base):
    """Local dev and this module's own integration test above both speak plain http to
    127.0.0.1 -- nothing leaves the box, so the https requirement does not apply there."""
    with mock.patch.object(centre._OPENER, "open", return_value=_FakeResp()) as opener_open:
        centre.post("red", "kanban", "T", "B", base_url=base, token="tok")
    opener_open.assert_called_once()


# ── guard 3: worker-written text is redacted before it is built into a body ─

def test_a_completion_summary_carrying_host_and_home_path_text_is_redacted():
    """Realistic worker-written free text: it names a host and a home folder (exactly what
    finding 5 describes workers routinely doing) AND happens to carry a leaked credential.
    The credential must not survive into the notification body; the surrounding prose,
    which is the whole point of a completion summary, must -- but the embedded path is
    another user's home folder (``/home/alice/...``), so it is shortened to its last
    component rather than surviving whole (F1400 round 3's boundary: a path, not a credential,
    still must not carry a login/home prefix off the box)."""
    summary = (
        f"Deployed to host db-prod-7.internal.example.com. Found a stray key "
        f"{FAKE_SECRET} under /home/alice/project/.env and rotated it.")
    _level, _title, body = centre.build(
        SimpleNamespace(kind="completed", payload={"summary": summary}, id=1),
        SimpleNamespace(title="Deploy job", status="done"), "t_abc")
    assert FAKE_SECRET not in body, "the leaked credential reached the notification body"
    assert "Deployed to host" in body, "ordinary text was over-redacted into nothing"
    assert "db-prod-7.internal.example.com" in body
    assert "/home/alice/project/.env" not in body, "the full path survived the path scrub"
    assert "/home/alice" not in body, "the embedded home-folder prefix survived the path scrub"
    assert ".env" in body, "the file's own name was over-redacted away along with the path"


def test_a_block_reason_carrying_a_credential_is_redacted():
    _level, _title, body = centre.build(
        SimpleNamespace(
            kind="blocked", payload={"kind": "needs_input", "reason": f"token {FAKE_SECRET} expired"},
            id=1),
        SimpleNamespace(title="Pick an account", status="blocked"), "t_xyz")
    assert FAKE_SECRET not in body
    assert "expired" in body


def test_a_credential_in_the_card_title_is_redacted():
    _level, title, _body = centre.build(
        SimpleNamespace(kind="completed", payload={"summary": "s"}, id=1),
        SimpleNamespace(title=f"rotate {FAKE_SECRET} daily", status="done"), "t_abc")
    assert FAKE_SECRET not in title


def test_build_runs_through_the_same_redactor_cron_wake_uses():
    """Direct seam check: build() must call through _redact_cron_payload (not some parallel,
    possibly-divergent scrub), the same function cron/wake_origin.py uses for its own text."""
    with mock.patch("cron.scheduler_delivery._redact_cron_payload", side_effect=lambda t, w: t) as redactor:
        centre.build(
            SimpleNamespace(kind="completed", payload={"summary": "s"}, id=1),
            SimpleNamespace(title="t", status="done"), "t_abc")
    assert redactor.called
