"""LOCAL COMMIT: card notices waiting in a chat never turn away a person's message, and they join into
one notice holding the newest of each card.

A long-running chat once had 32 card notices waiting; the next typed message was refused
``queue_full`` and lost. Real notifier, board, GatewayRunner, adapter, SessionAuthority and SQLite;
only the turn is a stand-in. The cards are made up.
"""
import asyncio
from contextlib import closing
import json

import pytest
import pytest_asyncio

from agent.i18n import t
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn
from hermes_state import SessionDB
from hermes_state_runtime import RuntimeStoreError, get_session_admission, list_session_admissions
from tests.gateway.test_local_producer_admission import _Gateway
from tests.gateway.test_wake_during_restart_drain_authority import Hold, authority_route, start_human_turn
from tests.waiting import async_wait_until

ROUTE = 'agent:main:local:dm:1'


@pytest.fixture
def rt_db(tmp_path):
    import hermes_state_runtime as rt
    db = SessionDB(db_path=tmp_path / 'state.db')
    db.create_session('s', source='test')
    epoch = rt.begin_runtime_epoch(db, instance_id='boot')
    yield rt, db, epoch
    db.close()


def _admit(rt, db, epoch, principal, request_id):
    return rt.admit_session_input(db, epoch=epoch, principal_id=principal, session_id='s',
                                  request_id=request_id, payload={'text': request_id})


def _notice_row(rt, db, epoch, n):
    return _admit(rt, db, epoch, 'automation:' + ROUTE, json.dumps(['kanban-wake', ROUTE, f'{n}']))


def _refused(admit, *args):
    with pytest.raises(RuntimeStoreError) as refused:
        admit(*args)
    return refused.value.reason


def test_waiting_card_notices_never_refuse_a_person_and_the_message_runs_first(rt_db):
    rt, db, epoch = rt_db
    for n in range(rt.ADMISSION_QUEUE_MAX):
        _notice_row(rt, db, epoch, n)
    assert _refused(_notice_row, rt, db, epoch, 99) == 'queue_full'  # one more notice still is refused
    _admit(rt, db, epoch, 'uid:app', 'typed')
    assert rt.claim_session_input(db, epoch=epoch, session_id='s')['payload']['text'] == 'typed'


def test_waiting_messages_from_a_person_still_fill_the_queue(rt_db):
    rt, db, epoch = rt_db
    for n in range(rt.ADMISSION_QUEUE_MAX):
        _admit(rt, db, epoch, 'uid:app', f'typed{n}')
    assert _refused(_admit, rt, db, epoch, 'uid:app', 'one-more') == 'queue_full'
    assert _refused(_notice_row, rt, db, epoch, 0) == 'queue_full'


def test_only_inputs_that_are_not_wakes_count_against_a_person(rt_db):
    rt, db, epoch = rt_db
    for n in range(rt.ADMISSION_QUEUE_MAX):
        _notice_row(rt, db, epoch, n)
    for n in range(rt.ADMISSION_QUEUE_MAX - 1):
        _admit(rt, db, epoch, 'uid:app', f'typed{n}')
    _admit(rt, db, epoch, 'automation:' + ROUTE, '["completion","proc",1.0]')  # not a wake: it counts
    assert _refused(_admit, rt, db, epoch, 'uid:app', 'one-more') == 'queue_full'


def _card(title, session_key, *, platform, chat_id, user_id):
    with closing(kbc.connect()) as conn:
        tid = kb.create_task(conn, title=title, assignee='worker', session_id=session_key)
        kbn.add_notify_sub(conn, task_id=tid, platform=platform, chat_id=chat_id, user_id=user_id,
                           chat_type='dm', delivery_mode='wake')
    return tid


async def _happens(runner, change, *args, **kwargs):
    """Change a card on the board, then run one notifier tick."""
    from gateway.config import Platform
    from gateway.kanban_watchers_notifier import _KanbanNotification, _notifier_collect
    with closing(kbc.connect()) as conn:
        change(conn, *args, **kwargs)
    deliveries = await asyncio.to_thread(_notifier_collect, runner, kb, notifier_profile=None,
                                         gc_due=False, gc_retention_days=30)
    for delivery in deliveries:
        await _KanbanNotification(runner, delivery, platform_cls=Platform, sub_fail_counts={}).deliver()


class _Chat:
    """A Discord DM whose human turn ``A`` is running, so every later input waits in the FIFO."""

    async def start(self, tmp_path, monkeypatch):
        monkeypatch.setenv('HERMES_KANBAN_DB', str(tmp_path / 'board.db'))
        self.hold, self.turns = Hold(), []
        self.runner, self.adapter, self.authority, self.source = await authority_route(monkeypatch, [], self.hold)
        self.runner._kanban_dispatcher_lock_handle = object()
        turn = self.runner._handle_message_with_agent

        async def recording(event, source, quick_key, run_generation):
            self.turns.append(event)
            return await turn(event, source, quick_key, run_generation)
        monkeypatch.setattr(self.runner, '_handle_message_with_agent', recording)
        await start_human_turn(self.runner, self.adapter, self.authority, self.source, self.hold)
        self.key = self.runner.session_store._generate_session_key(self.source)
        self.owner = self.runner.session_store.peek_session_id(self.key)
        return self

    def card(self, title):
        return _card(title, self.key, platform='discord', chat_id='42', user_id='42')

    async def happens(self, change, *args, **kwargs):
        await _happens(self.runner, change, *args, **kwargs)

    async def wake(self, text, card=None, category='result'):
        from gateway.wake import deliver_wake
        notice = card and {'cards': [[card, text]], 'closing': 'closing'}
        await deliver_wake(self.adapter, text=text + '\n\nclosing' if card else text, source=self.source,
                           card_wake=bool(card), card_notice=notice, notification_category=category)

    def rows(self, status=None):
        rows = list_session_admissions(self.authority.db, session_id=self.owner, pending_only=False)
        return [row for row in rows if row['principal_id'].startswith('automation:')
                and status in (None, row['status'])]

    def waiting(self):
        return [row['payload']['text'] for row in self.rows('queued')]

    async def finish(self):
        self.hold.finish.set()

        def done():
            rows = list_session_admissions(self.authority.db, session_id=self.owner, pending_only=False)
            return all(row['status'] == 'terminal' for row in rows)
        await async_wait_until(done, timeout=30, what='every input to settle')
        return [event for event in self.turns if event.text != 'A']


@pytest_asyncio.fixture
async def chat(tmp_path, monkeypatch):
    chat = await _Chat().start(tmp_path, monkeypatch)
    yield chat
    chat.hold.finish.set()


@pytest.mark.asyncio
async def test_retry_counts_the_queue_the_same_way(chat):
    from hermes_state_runtime import ADMISSION_QUEUE_MAX, admit_session_input

    def admit(principal, request_id):
        admit_session_input(chat.authority.db, epoch=chat.authority.epoch, principal_id=principal,
                            session_id=chat.owner, request_id=request_id, payload={'text': request_id})

    for n in range(ADMISSION_QUEUE_MAX):
        admit('automation:' + chat.key, json.dumps(['kanban-wake', chat.key, f'{n}']))
    assert chat.runner._retry_authority_refusal(chat.source) is None
    for n in range(ADMISSION_QUEUE_MAX):
        admit('uid:app', f'typed{n}')
    assert 'waiting' in chat.runner._retry_authority_refusal(chat.source)
    # These rows stand for a backlog only; nothing may try to run them after the test.
    chat.authority._schedule = lambda ref: None


@pytest.mark.asyncio
async def test_notices_for_two_cards_join_into_one_waiting_row_and_one_turn(chat):
    alpha, beta = chat.card('made-up card alpha'), chat.card('made-up card beta')
    await chat.happens(kb.block_task, alpha, reason='first', kind='needs_input')
    await chat.happens(kb.complete_task, beta, summary='beta is finished')
    await chat.happens(kb.complete_task, alpha, summary='alpha is finished')

    [text] = chat.waiting()
    assert text.startswith(f'[kanban] Task {beta} ')  # arrival order of each card's newest notice
    assert text.index(f'Task {beta} ') < text.index(f'Task {alpha} ')
    assert text.count(f'[kanban] Task {alpha} ') == 1 and t('gateway.kanban.wake.blocked') not in text
    assert 'alpha is finished' in text and 'beta is finished' in text
    assert text.count(t('gateway.kanban.wake.guidance')) == 1 and text.endswith(t('gateway.kanban.wake.guidance'))
    # A replaced row keeps only its identity: the joined one carries its cards.
    assert [(row['outcome'], row['payload']['text']) for row in chat.rows('terminal')] == [
        ('cancelled', '[joined into a later card notice]')] * 2

    [turn] = await chat.finish()
    assert turn.text == text and turn.metadata['card_wake'] is True


@pytest.mark.asyncio
async def test_a_notice_joins_from_any_place_and_other_inputs_stay(chat):
    await chat.wake('[kanban] Task t_a completed.', card='b/t_a')
    await chat.wake('[kanban] a scheduled job says hello')  # a wake that is no card notice
    await chat.wake('[kanban] Task t_b completed.', card='b/t_b')
    assert chat.waiting() == ['[kanban] a scheduled job says hello',
                              '[kanban] Task t_a completed.\n\n[kanban] Task t_b completed.\n\nclosing']


@pytest.mark.asyncio
async def test_a_notice_waiting_for_another_chat_on_the_session_is_left_alone(chat):
    from hermes_state_runtime import admit_session_input
    notice = {'cards': [['b/t_x', '[kanban] Task t_x completed.']], 'closing': 'closing'}
    admit_session_input(chat.authority.db, epoch=chat.authority.epoch, principal_id='automation:another-chat',
                        session_id=chat.owner, request_id='["kanban-wake","another-chat","1"]',
                        payload={'text': 'theirs', 'local_automation_v1': {'card_notice': notice}})
    await chat.wake('[kanban] Task t_a completed.', card='b/t_a')
    assert chat.waiting() == ['theirs', '[kanban] Task t_a completed.\n\nclosing']
    chat.authority._schedule = lambda ref: None  # the made-up row is never run


@pytest.mark.parametrize('notice', [
    'text', {'cards': [], 'closing': 'c'}, {'cards': [['only-a-card']], 'closing': 'c'},
    {'cards': [['card', 'text']]}, {'cards': [['card', 7]], 'closing': 'c'},
])
def test_a_malformed_card_notice_is_refused(notice):
    from gateway.session_automation import automation_card_notice_metadata
    with pytest.raises(RuntimeStoreError) as refused:
        automation_card_notice_metadata({'card_notice': notice})
    assert refused.value.reason == 'invalid_params'


@pytest.mark.asyncio
async def test_only_notices_of_one_category_join(chat):
    await chat.wake('[kanban] Task t_a completed.', card='b/t_a')
    await chat.wake('[kanban] Task t_b crashed.', card='b/t_b', category='diagnostic')
    await chat.wake('[kanban] Task t_c completed.', card='b/t_c')
    await chat.wake('[kanban] Task t_d timed out.', card='b/t_d', category='diagnostic')
    assert chat.waiting() == ['[kanban] Task t_a completed.\n\n[kanban] Task t_c completed.\n\nclosing',
                              '[kanban] Task t_b crashed.\n\n[kanban] Task t_d timed out.\n\nclosing']


@pytest.mark.asyncio
async def test_two_notices_arriving_together_still_leave_one_row(chat):
    await asyncio.gather(chat.wake('[kanban] Task t_a completed.', card='b/t_a'),
                         chat.wake('[kanban] Task t_b completed.', card='b/t_b'))
    [text] = chat.waiting()
    assert 'Task t_a ' in text and 'Task t_b ' in text


@pytest.mark.asyncio
async def test_a_notice_that_starts_as_another_arrives_loses_and_repeats_nothing(chat, monkeypatch):
    alpha, beta = chat.card('made-up card alpha'), chat.card('made-up card beta')
    await chat.happens(kb.complete_task, alpha, summary='alpha is finished')
    admit, raced = chat.authority.admit_automation, []

    async def claimed_first(adapter, event, identity, replaces=None, fold=None):
        if replaces is not None:  # the drain claims the waiting notice between the check and the write
            raced.append(replaces)
            chat.hold.finish.set()
            await async_wait_until(lambda: get_session_admission(chat.authority.db, admission_id=replaces)
                                   ['status'] != 'queued', timeout=15, what='the waiting notice to start')
        return await admit(adapter, event, identity, replaces, fold)
    monkeypatch.setattr(chat.authority, 'admit_automation', claimed_first)

    await chat.happens(kb.complete_task, beta, summary='beta is finished')
    assert len(raced) == 1
    first, second = [turn.text for turn in await chat.finish()]
    assert f'Task {alpha} ' in first and f'Task {beta} ' not in first
    assert f'Task {beta} ' in second and f'Task {alpha} ' not in second
    assert [row['outcome'] for row in chat.rows()] == ['completed', 'completed']


@pytest.mark.asyncio
async def test_a_joined_notice_waiting_across_a_restart_runs_once(tmp_path, monkeypatch):
    """The terminal chat: a local session subscribed to two cards, its owner restarted over the same
    state.db while the joined notice waits."""
    from gateway.session_authorities import owner_scope
    from gateway.session_local_recovery import recover_local_sessions
    monkeypatch.setenv('HERMES_KANBAN_DB', str(tmp_path / 'board.db'))
    gateway = _Gateway(tmp_path, monkeypatch)
    await gateway.start()
    try:
        sid = gateway.launch.session_id
        gateway.primary._schedule = lambda ref: None  # a turn is running: nothing drains
        live = gateway.primary.sessions[sid]
        gateway.runner._kanban_dispatcher_lock_handle = object()
        cards = [_card(f'made-up card {name}', live.route, platform='local', chat_id=sid,
                       user_id=live.source.user_id) for name in ('alpha', 'beta')]
        for card in cards:
            await _happens(gateway.runner, kb.complete_task, card, summary='finished')
        [joined] = [row['payload']['text'] for row in gateway.rows(gateway.primary, sid)
                    if row['status'] == 'queued']
        assert all(f'Task {card} ' in joined for card in cards) and joined.startswith('[kanban] Task ')
        assert gateway.turns == []
        await gateway.stop()

        await gateway.start()
        with owner_scope(gateway.primary):
            recover_local_sessions(gateway.primary, schedule=True)  # as gateway startup does
        await gateway.settled(gateway.primary, sid, 2)
        assert [turn.text for turn in gateway.turns] == [joined]
        assert [row['outcome'] for row in gateway.rows(gateway.primary, sid)] == ['cancelled', 'completed']
    finally:
        await gateway.stop()
