"""Local commit #63: a Kanban card's agent carries the seat pool, so a 429 moves it to a free seat.

Live case (2026-12-12): three Kanban cards on claude-sonnet-5 hit ``429 This request would exceed
your account's rate limit`` on the first seat and retried it every 600 s for 20 minutes while the
second seat had room: no ``rotating`` line, no ``rotated to pool entry`` line. An in-process chat
hitting the same seat at the same time rotated at once. A card runs in its own managed worker
process, and ``worker_route`` handed that process's agent only ``api_key`` / ``base_url`` /
``api_mode`` — the resolved runtime's ``credential_pool`` was dropped, so
``recover_with_credential_pool`` returned at ``pool is None`` without a word.

These tests build the worker's agent the real way (``agent.managed_worker.execute`` ->
``_construct_agent`` -> ``worker_route`` -> a real ``AIAgent``), not a stand-in object: the
earlier fix (#40) bound the pool one layer up and its stand-in tests passed while live workers
still could not rotate.
"""
import json
import time

import httpx
import pytest

import run_agent

from tests.gateway.test_managed_worker_route_key import _constructed_agent, _execute, _routed_frame

MODEL = 'claude-sonnet-5'
BASE = 'https://api.anthropic.com'
REFUSED = "This request would exceed your account's rate limit. Please try again later."


def _seat(entry_id, label, priority):
    return {'id': entry_id, 'label': label, 'auth_type': 'oauth', 'priority': priority,
            'access_token': f'tok-{label}', 'refresh_token': f'rt-{label}',
            'expires_at_ms': int((time.time() + 86400) * 1000), 'base_url': BASE,
            'source': 'manual:hermes_pkce', 'last_status': 'ok'}


@pytest.fixture
def two_seats(monkeypatch):
    """Two healthy Anthropic seats in the worker's own Hermes home; no env token outranks them."""
    from hermes_constants import get_hermes_home
    for name in ('ANTHROPIC_API_KEY', 'ANTHROPIC_TOKEN', 'CLAUDE_CODE_OAUTH_TOKEN'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr('agent.anthropic_credentials.read_claude_code_credentials', lambda *a, **k: None,
                        raising=False)
    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    auth = {'version': 1, 'credential_pool': {'anthropic': [_seat('aaaa01', 'seat1', 0),
                                                              _seat('bbbb02', 'seat3', 1)]}}
    (home / 'auth.json').write_text(json.dumps(auth))
    (home / 'auth.json').chmod(0o600)
    return home


def _anthropic_frame(tmp_path, monkeypatch, api_key=None):
    return _routed_frame(tmp_path, monkeypatch, MODEL, {'provider': 'anthropic'}, api_key=api_key)


def _refusal():
    import anthropic
    request = httpx.Request('POST', f'{BASE}/v1/messages')
    body = {'type': 'error', 'error': {'type': 'rate_limit_error', 'message': REFUSED}}
    return anthropic.RateLimitError('Error code: 429', response=httpx.Response(429, request=request, json=body),
                                    body=body)


def test_kanban_worker_agent_carries_the_seat_pool(tmp_path, monkeypatch, two_seats):
    agent = _constructed_agent(_anthropic_frame(tmp_path, monkeypatch), monkeypatch)
    assert agent.provider == 'anthropic' and agent.model == MODEL
    assert agent.api_key == 'tok-seat1', 'the first seat by priority serves the first request'
    pool = agent._credential_pool
    assert pool is not None, (
        "the card's agent has no seat pool: a 429 on its seat cannot rotate "
        "(recover_with_credential_pool returns at 'pool is None')"
    )
    assert sorted(e.label for e in pool.entries()) == ['seat1', 'seat3']


def test_kanban_worker_rotates_to_the_free_seat_on_a_429(tmp_path, monkeypatch, two_seats):
    """The refusal the live cards got, classified by the real classifier, through the agent's own
    recovery entry point: the worker moves to the free seat instead of waiting on the refused one."""
    from agent.error_classifier import classify_api_error
    agent = _constructed_agent(_anthropic_frame(tmp_path, monkeypatch), monkeypatch)
    classified = classify_api_error(_refusal(), provider=agent.provider, model=agent.model)

    recovered, has_retried_429 = agent._recover_with_credential_pool(
        status_code=429, has_retried_429=False, classified_reason=classified.reason,
        error_context={'message': REFUSED},
    )

    assert (recovered, has_retried_429) == (True, False), 'the 429 waited instead of rotating to the free seat'
    assert agent.api_key == 'tok-seat3'
    stored = json.loads((two_seats / 'auth.json').read_text())['credential_pool']['anthropic']
    benched = next(e for e in stored if e['label'] == 'seat1')
    assert (benched.get('model_cooldowns') or {}).get(MODEL, 0) > time.time(), (
        'the refused seat is benched for this model in the shared seat list, so every other worker skips it too'
    )


def test_bound_launch_key_gets_no_seat_pool(tmp_path, monkeypatch, two_seats):
    """A key the caller bound at launch is that caller's own credential: never rotated away from."""
    built = _execute(_anthropic_frame(tmp_path, monkeypatch, api_key='sk-ant-launch-key'), monkeypatch)
    assert built['api_key'] == 'sk-ant-launch-key'
    assert built.get('credential_pool') is None
