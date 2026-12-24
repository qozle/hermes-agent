"""LOCAL COMMIT: a message the gateway refuses ``queue_full`` is reported as not sent, never as a model
failure, and the two commands the copy names do what it says."""
import asyncio

import pytest

from agent.i18n import t
from hermes_cli.cli_chat_error_copy import chat_error_response
from hermes_cli.gateway_client import GatewayRPCError
from hermes_cli.gateway_connection import GatewayConnection
from hermes_cli.gateway_session_store import GatewaySessionStore
from hermes_state_runtime import ADMISSION_QUEUE_MAX, admit_session_input, list_session_admissions
from tests.hermes_cli.test_cli_gateway_model_scope import RecordingConnection, _chat_cli, _submits
from tests.hermes_cli.test_cli_queue_gateway_fifo import _busy_cli, _command, _Owners
from tests.hermes_cli.test_gateway_agent import submit_against

COPY = ('Your message was not sent: 32 messages are already waiting. '
        '`/queue list` shows them and `/queue clear` removes them.')


def test_queue_full_copy_says_not_sent_and_never_blames_the_model():
    for error in ('queue_full', GatewayRPCError('queue_full')):
        assert chat_error_response(error, provider='openrouter', model='m') == COPY
    assert COPY == t('cli.error.queue_full', limit=ADMISSION_QUEUE_MAX)
    assert 'model' not in COPY


def test_a_submit_refused_queue_full_keeps_no_history_row():
    result = submit_against(GatewayRPCError('queue_full'))
    assert result['failed'] is True and result['admitted'] is False and result['messages'] == []
    assert chat_error_response(result['error'], failure_reason=result['failure_reason']) == COPY


class _FullOnce(RecordingConnection):
    """The owner refuses the first ``prompt.submit`` with ``queue_full``: nothing was admitted."""

    def __init__(self, info):
        super().__init__(info)
        self.refused = False

    def call(self, method, *, timeout=None, **params):
        if method == 'prompt.submit' and not self.refused:
            self.refused = True
            self.calls.append((method, params))
            raise GatewayRPCError('queue_full')
        return super().call(method, timeout=timeout, **params)


def _render_for_real(cli_mod, stub):
    """``_chat_cli`` stubs the post-turn display; put main's back and collect what the panel shows."""
    shown = []
    for name in ('_chat_render_turn', '_chat_settle_turn'):
        setattr(stub, name, getattr(cli_mod.HermesCLI, name).__get__(stub))
    stub._chat_resolve_interrupt = lambda *_a: (None, False)
    stub._chat_print_response_panel = lambda turn, response: shown.append(response)
    for name in ('_chat_print_reasoning_box', '_flush_stream', '_emit_focus_recovery_line'):
        setattr(stub, name, lambda *_a: None)
    stub._ring_bell = lambda **_k: None
    stub._voice_continuous = stub._last_turn_interrupted = False
    return shown


def test_the_chat_shows_the_copy_and_a_resend_carries_what_the_refused_send_had(monkeypatch):
    conn = _FullOnce({'model': 'old/model', 'provider': 'openrouter'})
    cli_mod, stub, _printed = _chat_cli(monkeypatch, conn)
    shown = _render_for_real(cli_mod, stub)
    cli_mod.HermesCLI._handle_model_switch(stub, '/model claude-sonnet-4.6 --provider anthropic --once')
    stub.chat('refused')
    assert shown == [COPY]
    assert 'refused' not in [row.get('content') for row in stub.conversation_history]
    stub.chat('the resend')
    assert shown[1:] == ['ok']
    refused, resend = _submits(conn)
    assert refused.get('model_override') and resend.get('model_override') == refused['model_override']


@pytest.mark.asyncio
async def test_queue_refused_full_names_the_commands_that_show_and_clear_the_queue(tmp_path, monkeypatch):
    owners = await _Owners().start(tmp_path, monkeypatch)
    conn = GatewayConnection(connect=owners.dial)
    try:
        store = GatewaySessionStore(conn)
        await asyncio.to_thread(store.attach, owners.sid)
        cli = _busy_cli(store, owners.sid)
        db, epoch = owners.current.db, owners.current.epoch

        def waiting():
            return [row['payload']['text'] for row in list_session_admissions(db, session_id=owners.sid)]

        def admit(principal, request_id, text):
            admit_session_input(db, epoch=epoch, principal_id=principal, session_id=owners.sid,
                                request_id=request_id, payload={'text': text})

        admit('automation:route', '["kanban-wake","route","1"]', '[kanban] Task t_a completed.')
        for n in range(ADMISSION_QUEUE_MAX):
            admit('uid:other', f'typed{n}', f'typed{n}')
        refused = await asyncio.to_thread(_command, cli, '/queue one more')
        assert COPY in refused and 'one more' not in waiting()

        # The list the copy names shows everything waiting, card notices too, once the owner publishes it
        # (a live CLI gets it in a session.info frame; this harness reads it from the owner).
        snapshot = await asyncio.to_thread(conn.call, 'session.resume', session_id=owners.sid)
        conn.state(owners.sid).pending = snapshot['pending']
        listed = await asyncio.to_thread(_command, cli, '/queue list')
        assert 'typed0' in listed and '[kanban] Task t_a' in listed
        await asyncio.to_thread(_command, cli, '/queue clear')
        assert waiting() == []
    finally:
        await owners.close(conn)
