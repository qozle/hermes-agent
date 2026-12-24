"""A reopened local chat takes the profile's current ``compression`` section (CFG-2, like its step limit).

Real GatewayRunner, SessionAuthority, config.yaml and agent build; the model is a loopback server.
"""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tests.waiting import async_wait_until

START, HOLD = 'start a background command', 'hold your answer'


class _Model(BaseHTTPRequestHandler):
    """An OpenAI-compatible model: asked to START it runs one background command, otherwise it answers."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        last = body['messages'][-1]
        if HOLD in str(last['content']):
            self.server.held.set()
            self.server.release.wait(30)
        message, finish = {'role': 'assistant', 'content': 'done'}, 'stop'
        if last['role'] == 'user' and START in str(last['content']):
            command = {'command': 'sleep 120', 'background': True}
            message = {'role': 'assistant', 'content': None, 'tool_calls': [
                {'index': 0, 'id': 'bg', 'type': 'function',
                 'function': {'name': 'terminal', 'arguments': json.dumps(command)}}]}
            finish = 'tool_calls'
        reply = {'id': 'r', 'object': 'chat.completion', 'model': body['model'],
                 'choices': [{'index': 0, 'message': message, 'finish_reason': finish}],
                 'usage': {'prompt_tokens': 10, 'completion_tokens': 10, 'total_tokens': 20}}
        content_type, payload = 'application/json', json.dumps(reply)
        if body.get('stream'):
            chunk = {**reply, 'object': 'chat.completion.chunk',
                     'choices': [{'index': 0, 'delta': message, 'finish_reason': finish}]}
            content_type, payload = 'text/event-stream', f'data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n'
        self.send_response(200)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(payload.encode())))
        self.end_headers()
        self.wfile.write(payload.encode())


class _Chat:
    """A terminal chat on a real gateway owner, its profile compressing at 250000 when it is created."""

    def __init__(self, tmp_path, monkeypatch):
        from gateway import run
        from hermes_constants import get_hermes_home
        self.cwd, self.home, self.connections = str(tmp_path), get_hermes_home(), []
        self.home.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(run, '_hermes_home', self.home)
        self.peer = ThreadingHTTPServer(('127.0.0.1', 0), _Model)
        self.peer.held, self.peer.release = threading.Event(), threading.Event()
        threading.Thread(target=self.peer.serve_forever, daemon=True).start()

    def profile(self, size, extra=''):
        url = f'http://127.0.0.1:{self.peer.server_port}/v1'
        (self.home / 'config.yaml').write_text(
            f'model: {{default: m1, provider: custom, base_url: "{url}", api_key: k, context_length: 1000000}}\n'
            'auxiliary: {compression: {context_length: 1000000}, title_generation: {enabled: false}}\n'
            'platform_toolsets: {cli: [terminal]}\nterminal: {backend: local}\n'
            f'compression: {{threshold_tokens: {size}{extra}}}\n')

    async def open(self, extra=''):
        from gateway.config import GatewayConfig
        from gateway.run import GatewayRunner
        from gateway.session_authority import initialize_session_authority
        self.profile(250000, extra)
        self.runner = GatewayRunner(GatewayConfig(sessions_dir=self.home / 'sessions'))
        self.authority = await initialize_session_authority(self.runner, profile_id=str(self.home), instance_id='only')
        self.owner = self.client()
        self.sid = (await self.call(self.owner, 'session.create', request_id='c', source='cli',
                                    cwd=self.cwd))['session_id']

    def client(self):
        from gateway.session_controls import AuthorityConnection
        self.connections.append(AuthorityConnection(self.authority, object(), {'user_id': 'human'}))
        return self.connections[-1]

    async def call(self, connection, method, **params):
        reply = await connection.dispatch({'id': 1, 'method': method, 'params': params})
        assert 'result' in reply, reply
        return reply['result']

    async def reopen(self):
        """A client attaching anew, as ``hermes -c`` after closing the window does."""
        await self.call(self.client(), 'session.resume', session_id=self.sid)

    async def submit(self, request_id, text):
        from gateway.session_contract import SessionRef, Submission
        receipt = await self.authority.submit(self.owner.actor, Submission(
            request_id, SessionRef(self.authority.profile_id, self.sid), {'text': text}, 'queue'))
        return receipt.admission_id

    async def turn(self, request_id, text):
        await self.settled(await self.submit(request_id, text))

    async def settled(self, admission_id):
        import hermes_state_runtime as rt

        def row():
            found = rt.get_session_admission(self.authority.db, admission_id=admission_id)
            return found['status'] == 'terminal' and found
        assert (await async_wait_until(row, timeout=60, what='the turn to settle'))['outcome'] == 'completed'

    def policy(self):
        from gateway.session_policy import restore_policy
        from hermes_state_local import local_receipt
        return restore_policy(local_receipt(self.authority.db, self.sid)['policy'])

    def stored(self):
        return json.loads(self.policy().config_json)['compression']

    def generation(self):
        return self.authority.db.get_session(self.sid)['runtime_generation']

    def compresses_at(self):
        """The size the agent that ran the last turn compresses at."""
        agent = self.runner._cached_agent_for(self.authority.sessions[self.sid].route)
        return agent.context_compressor.threshold_tokens

    async def close(self):
        for connection in self.connections:
            await connection.close()
        self.runner.session_store.close_all_db_handles()
        self.peer.shutdown()
        self.peer.server_close()


@pytest.mark.asyncio
async def test_a_reopened_chat_compresses_at_the_profiles_current_size(tmp_path, monkeypatch):
    from tools.process_registry import process_registry
    chat, started = _Chat(tmp_path, monkeypatch), []

    def running():
        return [process_registry.poll(process)['status'] for process in started]
    try:
        await chat.open()
        await chat.turn('one', START)
        started = [process['session_id'] for process in process_registry.list_sessions()]
        assert running() == ['running'] and chat.compresses_at() == 250000
        chat.profile(350000)
        await chat.reopen()
        assert chat.stored()['threshold_tokens'] == 350000
        assert running() == ['running']
        await chat.turn('two', 'hello')
        assert chat.compresses_at() == 350000
        assert running() == ['running']
    finally:
        for process in started:
            process_registry.kill_process(process)
        await chat.close()


@pytest.mark.asyncio
async def test_a_reopen_with_a_turn_queued_changes_nothing(tmp_path, monkeypatch):
    import hermes_state_runtime as rt
    chat = _Chat(tmp_path, monkeypatch)
    try:
        await chat.open()
        running = await chat.submit('one', HOLD)
        await async_wait_until(chat.peer.held.is_set, timeout=60, what='the first turn to reach the model')
        queued = await chat.submit('two', 'hello')
        assert rt.get_session_admission(chat.authority.db, admission_id=queued)['status'] == 'queued'
        chat.profile(350000)
        stored, generation = chat.policy(), chat.generation()
        await chat.reopen()
        assert (chat.policy(), chat.generation()) == (stored, generation)
        assert chat.stored()['threshold_tokens'] == 250000
        chat.peer.release.set()
        await chat.settled(running)
        await chat.settled(queued)
        assert chat.compresses_at() == 250000
        # The chat is idle now: the next reopen takes the new size.
        await chat.reopen()
        assert chat.stored()['threshold_tokens'] == 350000
    finally:
        chat.peer.release.set()
        await chat.close()


@pytest.mark.asyncio
async def test_a_private_value_in_the_section_stays_off_the_stored_policy(tmp_path, monkeypatch):
    chat = _Chat(tmp_path, monkeypatch)
    try:
        await chat.open(extra=', summary_api_key: first-private-value')
        chat.profile(350000, extra=', summary_api_key: second-private-value')
        await chat.reopen()
        assert chat.stored() == {'threshold_tokens': 350000, 'summary_api_key': None}
        assert chat.policy().config(chat.authority)['compression']['summary_api_key'] == 'second-private-value'
        generation = chat.generation()
        await chat.reopen()
        assert chat.generation() == generation
    finally:
        await chat.close()
