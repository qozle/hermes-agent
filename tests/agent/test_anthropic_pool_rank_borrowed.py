"""Local commit #45: the borrowed Claude Code login keeps its pool rank in resolve_anthropic_token().

Every native-Anthropic request re-resolves its token (``_try_refresh_anthropic_client_credentials``), and the
resolver used to skip the borrowed ``claude_code`` row outright, so an owned seat ranked BELOW it by
``hermes auth priority`` carried every call (2026-11-28: the second seat at 96 % of its week while the
first-ranked login sat at 5 %). Upstream's guard stays: an expired borrowed token is never refreshed while
another seat can serve.
"""
import json
import time

import pytest

from agent import anthropic_credentials as ac

MODEL = "claude-opus-5-5"


def _seed(tmp_path, monkeypatch, *, borrowed_first=True, borrowed_expired=False, cooldowns=None):
    monkeypatch.setattr(ac, "_first_env", lambda *names: "")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    claude_dir = tmp_path / ".claude"
    claude_dir.mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_dir))
    monkeypatch.setattr(ac.Path, "home", lambda: tmp_path)
    now_ms = int(time.time() * 1000)
    borrowed = claude_dir / ".credentials.json"
    borrowed.write_text(json.dumps({"claudeAiOauth": {
        "accessToken": "borrowed-token", "refreshToken": "borrowed-refresh",
        "expiresAt": 1 if borrowed_expired else now_ms + 3_600_000,
    }}))
    cc_rank, owned_rank = (0, 1) if borrowed_first else (1, 0)
    rows = [
        {"id": "cc0001", "label": "claude_code", "source": "claude_code", "auth_type": "oauth",
         "priority": cc_rank, "priority_pinned": cc_rank + 1, "last_status": "ok",
         "model_cooldowns": (cooldowns or {}).get("claude_code", {})},
        {"id": "own001", "label": "seat2", "source": "manual:hermes_pkce", "auth_type": "oauth",
         "access_token": "owned-token", "refresh_token": "owned-refresh",
         "expires_at_ms": now_ms + 3_600_000, "priority": owned_rank, "priority_pinned": owned_rank + 1,
         "last_status": "ok", "model_cooldowns": (cooldowns or {}).get("seat2", {})},
    ]
    (tmp_path / "auth.json").write_text(json.dumps({"credential_pool": {"anthropic": rows}}))

    def forbidden(*args, **kwargs):
        pytest.fail("the borrowed Claude Code grant was refreshed")
    monkeypatch.setattr(ac, "_refresh_oauth_token", forbidden)
    return borrowed


def test_borrowed_login_ranked_first_carries_the_call(tmp_path, monkeypatch):
    borrowed = _seed(tmp_path, monkeypatch)
    before = borrowed.read_bytes()
    assert ac.resolve_anthropic_token() == "borrowed-token"
    assert ac.resolve_anthropic_token(model=MODEL) == "borrowed-token"
    assert borrowed.read_bytes() == before


def test_owned_seat_ranked_first_carries_the_call(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, borrowed_first=False)
    assert ac.resolve_anthropic_token(model=MODEL) == "owned-token"


def test_expired_borrowed_login_falls_to_the_next_seat_without_a_refresh(tmp_path, monkeypatch):
    borrowed = _seed(tmp_path, monkeypatch, borrowed_expired=True)
    before = borrowed.read_bytes()
    assert ac.resolve_anthropic_token(model=MODEL) == "owned-token"
    assert borrowed.read_bytes() == before


def test_benched_first_seat_hands_the_model_to_the_next_seat(tmp_path, monkeypatch):
    until = time.time() + 86_400
    _seed(tmp_path, monkeypatch, cooldowns={"claude_code": {MODEL: until}})
    assert ac.resolve_anthropic_token(model=MODEL) == "owned-token"
    assert ac.resolve_anthropic_token(model="claude-sonnet-5") == "borrowed-token"


def test_benched_owned_seat_ranked_first_hands_the_model_to_the_borrowed_login(tmp_path, monkeypatch):
    until = time.time() + 86_400
    _seed(tmp_path, monkeypatch, borrowed_first=False, cooldowns={"seat2": {MODEL: until}})
    assert ac.resolve_anthropic_token(model=MODEL) == "borrowed-token"
