"""A refused Anthropic sign-in renews the seat whose token was sent.

The per-request resolver takes the first seat with room, in rank order, and does not look at the
token's expiry. When a benched seat comes back with an expired token, the request carries that
token while the agent's entry id still names the seat it used before. Recovery then renewed the
healthy seat until the cap and gave up, with the expired seat still first in line.

Everything below the HTTP layer is real: the pool, its store, the resolver, the credential swap
and the recovery ladder. Tokens are dummies and the refresh POST is a stub.
"""

import json
import time

import pytest

from agent import anthropic_credentials as ac
from agent.agent_runtime_helpers import recover_with_credential_pool
from agent.credential_pool import STATUS_EXHAUSTED, load_pool
from agent.error_classifier import FailoverReason
from run_agent import AIAgent

HOUR_MS = 3_600_000


def _row(seat: str, priority: int, token: str, *, expires_in_ms: int, **extra) -> dict:
    return {
        "id": seat, "label": seat, "source": "manual:hermes_pkce", "auth_type": "oauth",
        "priority": priority, "access_token": token, "refresh_token": f"refresh-of-{token}",
        "expires_at_ms": int(time.time() * 1000) + expires_in_ms, **extra,
    }


def _reopened_seat3(token: str = "seat3-expired") -> dict:
    """First in rank, its cooldown lapsed a minute ago, its token expired days ago."""
    now = time.time()
    return _row("seat3", 0, token, expires_in_ms=-72 * HOUR_MS, last_status=STATUS_EXHAUSTED,
                last_status_at=now - 7 * 86400, last_error_code=429, last_error_reset_at=now - 60)


class _Client:
    def __init__(self, token: str) -> None:
        self.token = token

    def close(self) -> None:
        pass


class _Endpoint:
    """The token endpoint and the messages endpoint: only issued, unexpired tokens are accepted."""

    def __init__(self, store) -> None:
        self.store = store
        self.renewed: list[str] = []
        self.accepted: set[str] = set()

    def refresh(self, refresh_token: str, **_kwargs) -> dict:
        seat = refresh_token.removeprefix("refresh-of-").split("-")[0]
        self.renewed.append(seat)
        token = f"{seat}-renewed{len(self.renewed)}"
        self.accepted.add(token)
        return {"access_token": token, "refresh_token": f"refresh-of-{token}",
                "expires_at_ms": int(time.time() * 1000) + 8 * HOUR_MS}


@pytest.fixture
def endpoint(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(ac, "_first_env", lambda *_names: "")
    monkeypatch.setattr(ac, "read_claude_code_credentials", lambda *_a, **_k: None)
    fake = _Endpoint(home / "auth.json")
    monkeypatch.setattr(ac, "refresh_anthropic_oauth_pure", fake.refresh)
    monkeypatch.setattr(ac, "_post_oauth_token", lambda *_a, **_k: pytest.fail("network call"))
    return fake


def _save(endpoint: _Endpoint, *rows: dict) -> None:
    endpoint.store.write_text(json.dumps({"credential_pool": {"anthropic": list(rows)}}))


def _agent(*, seat: str, token: str) -> AIAgent:
    """An agent that has been running on *seat*, with the pool it loaded at the time."""
    agent = AIAgent.__new__(AIAgent)
    agent.provider = "anthropic"
    agent.model = "claude-sonnet-5"
    agent.api_mode = "anthropic_messages"
    agent.api_key = agent._anthropic_api_key = token
    agent._base_url = agent._base_url_lower = agent._anthropic_base_url = "https://api.anthropic.com"
    agent._is_anthropic_oauth = True
    agent._credential_pool = load_pool("anthropic")
    agent._credential_pool_entry_id = seat
    agent._auth_pool_refresh_counts = {}
    agent._anthropic_client = _Client(token)
    agent._build_direct_anthropic_client = lambda key, _base_url: _Client(key)
    return agent


def _send(agent: AIAgent) -> str:
    """What one request does before the wire; returns the token that goes out."""
    agent._try_refresh_anthropic_client_credentials()
    return agent._anthropic_client.token


def _recover(agent: AIAgent) -> bool:
    recovered, _ = recover_with_credential_pool(
        agent, status_code=401, has_retried_429=False, classified_reason=FailoverReason.auth,
    )
    return recovered


def _seat(agent: AIAgent, seat: str):
    return next(entry for entry in agent._credential_pool.entries() if entry.id == seat)


def test_reopened_seat_with_expired_token_is_the_one_renewed(endpoint):
    _save(endpoint, _reopened_seat3(), _row("seat1", 1, "seat1-valid", expires_in_ms=8 * HOUR_MS))
    agent = _agent(seat="seat1", token="seat1-valid")
    assert _send(agent) == "seat3-expired"  # the switch of seat leaves the entry id on seat1
    assert agent._credential_pool_entry_id == "seat1"

    assert _recover(agent)

    assert endpoint.renewed == ["seat3"]
    assert _send(agent) in endpoint.accepted
    assert agent._credential_pool_entry_id == "seat3"
    assert _seat(agent, "seat1").access_token == "seat1-valid"


def test_refused_token_known_only_to_the_store_still_names_its_seat(endpoint):
    """Another process renewed seat3 after this agent loaded its pool, and that token expired too."""
    seat1 = _row("seat1", 1, "seat1-valid", expires_in_ms=8 * HOUR_MS)
    _save(endpoint, _reopened_seat3("seat3-older"), seat1)
    agent = _agent(seat="seat1", token="seat1-valid")
    _save(endpoint, _reopened_seat3(), seat1)
    assert _send(agent) == "seat3-expired"

    assert _recover(agent)

    assert endpoint.renewed == ["seat3"]
    assert _send(agent) in endpoint.accepted


def test_failed_renewal_benches_the_refused_seat_only(endpoint, monkeypatch):
    """seat3's grant is dead: the turn moves to seat1, which is neither renewed nor benched."""
    _save(endpoint, _reopened_seat3(), _row("seat1", 1, "seat1-valid", expires_in_ms=8 * HOUR_MS))
    agent = _agent(seat="seat1", token="seat1-valid")
    assert _send(agent) == "seat3-expired"
    tried: list[str] = []

    def _dead_grant(refresh_token, **_kwargs):
        tried.append(refresh_token)
        raise ValueError("invalid_grant: refresh token revoked")

    monkeypatch.setattr(ac, "refresh_anthropic_oauth_pure", _dead_grant)

    assert _recover(agent)

    assert set(tried) == {"refresh-of-seat3-expired"}
    assert _send(agent) == "seat1-valid"
    assert _seat(agent, "seat1").last_status != STATUS_EXHAUSTED


def test_cap_counts_the_seat_actually_renewed(endpoint):
    """Two renewals of seat3 are allowed; the third refusal in a row gives up."""
    _save(endpoint, _reopened_seat3(), _row("seat1", 1, "seat1-valid", expires_in_ms=8 * HOUR_MS))
    agent = _agent(seat="seat1", token="seat1-valid")
    outcomes = []
    for _ in range(3):
        _send(agent)
        outcomes.append(_recover(agent))

    assert outcomes == [True, True, False]
    assert set(endpoint.renewed) == {"seat3"}
    assert {key: state["refreshes"] for key, state in agent._auth_pool_refresh_counts.items()} == {
        ("anthropic", "seat3"): 3,
    }


def test_refused_token_of_the_named_seat_renews_that_seat(endpoint):
    """GATE: no-fail-at-base -- deliberate control: the token and the entry id agree, as before."""
    _save(endpoint, _row("seat1", 0, "seat1-expired", expires_in_ms=-HOUR_MS),
          _row("seat3", 1, "seat3-valid", expires_in_ms=8 * HOUR_MS))
    agent = _agent(seat="seat1", token="seat1-expired")
    assert _send(agent) == "seat1-expired"

    assert _recover(agent)

    assert endpoint.renewed == ["seat1"]
    assert _send(agent) in endpoint.accepted


def test_refused_token_of_no_seat_falls_back_to_the_named_seat(endpoint):
    """GATE: no-fail-at-base -- deliberate control: the refused token was already rotated away."""
    _save(endpoint, _row("seat3", 0, "seat3-valid", expires_in_ms=8 * HOUR_MS),
          _row("seat1", 1, "seat1-valid", expires_in_ms=8 * HOUR_MS))
    pool = load_pool("anthropic")

    renewed = pool.try_refresh_matching(api_key_hint="rotated-away", credential_id="seat1")

    assert endpoint.renewed == ["seat1"]
    assert renewed is not None and renewed.id == "seat1"
    assert renewed.access_token in endpoint.accepted


def test_fallback_still_adopts_a_rotation_another_process_made(endpoint):
    """GATE: no-fail-at-base -- deliberate control: the store lookup must not turn an adopt into a renewal."""
    seat3 = _row("seat3", 0, "seat3-valid", expires_in_ms=8 * HOUR_MS)
    _save(endpoint, seat3, _row("seat1", 1, "seat1-older", expires_in_ms=-HOUR_MS))
    pool = load_pool("anthropic")
    _save(endpoint, seat3, _row("seat1", 1, "seat1-rotated", expires_in_ms=8 * HOUR_MS))

    renewed = pool.try_refresh_matching(api_key_hint="rotated-away", credential_id="seat1")

    assert endpoint.renewed == []
    assert renewed is not None and renewed.access_token == "seat1-rotated"
