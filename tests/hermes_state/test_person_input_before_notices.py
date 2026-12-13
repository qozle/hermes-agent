"""LOCAL COMMIT: a queued producer wake (a kanban card notice, a loop tick, a goal continuation, a
cron route wake) yields to every other queued input.

A voice note waited 40 minutes and a photo 6 minutes, each behind about twenty card-notice wakes
queued while one long turn ran. The interrupt cut the running notice turn, then the claim took
the next notice by ``seq``. ``claim_session_input`` and ``queued_head`` now take the oldest row
that is not a producer wake first and the wakes after, each group in order. Process completions
and cron-owner runs keep their FIFO place: a person asking about a finished process sees it first.
"""
import pytest

from hermes_state import SessionDB
from hermes_state_keys import CRON_PRINCIPAL_ID

ROUTE = 'agent:main:whatsapp:dm:1'
PERSON = 'messaging:[null,"whatsapp","c",null,"u"]'


@pytest.fixture
def rt_db(tmp_path):
    import hermes_state_runtime as rt
    db = SessionDB(db_path=tmp_path / 'state.db')
    db.create_session('s', source='test')
    epoch = rt.begin_runtime_epoch(db, instance_id='boot')
    yield rt, db, epoch
    db.close()


def _admit(rt, db, epoch, principal, request_id, text=None):
    return rt.admit_session_input(db, epoch=epoch, principal_id=principal, session_id='s',
                                  request_id=request_id, payload={'text': text or request_id})


def _wake(rt, db, epoch, producer, n):
    return _admit(rt, db, epoch, 'automation:' + ROUTE, f'["{producer}","{ROUTE}","{n:032x}"]', f'{producer}{n}')


def _drain(rt, db, epoch):
    order = []
    while (row := rt.claim_session_input(db, epoch=epoch, session_id='s')):
        order.append(row['payload']['text'])
        rt.settle_session_input(db, epoch=epoch, admission_id=row['admission_id'],
                                generation=row['generation'], outcome='completed')
    return order


def test_person_input_runs_before_older_card_notices(rt_db):
    rt, db, epoch = rt_db
    for n in range(3):
        _wake(rt, db, epoch, 'kanban-wake', n)
    _admit(rt, db, epoch, PERSON, 'voice')
    _wake(rt, db, epoch, 'kanban-wake', 3)
    _admit(rt, db, epoch, PERSON, 'photo')
    assert _drain(rt, db, epoch) == ['voice', 'photo', 'kanban-wake0', 'kanban-wake1', 'kanban-wake2', 'kanban-wake3']


@pytest.mark.parametrize('producer', ['loop-tick', 'goal-continuation', 'cron'])
def test_other_producer_wakes_also_yield(rt_db, producer):
    rt, db, epoch = rt_db
    _wake(rt, db, epoch, producer, 0)
    _admit(rt, db, epoch, PERSON, 'typed')
    assert _drain(rt, db, epoch) == ['typed', f'{producer}0']


def test_completions_and_cron_runs_keep_their_place(rt_db):
    rt, db, epoch = rt_db
    _wake(rt, db, epoch, 'kanban-wake', 0)
    _admit(rt, db, epoch, 'automation:' + ROUTE, 'completion-1')
    _admit(rt, db, epoch, CRON_PRINCIPAL_ID, 'cron:job:exec-1')
    _admit(rt, db, epoch, PERSON, 'typed')
    assert _drain(rt, db, epoch) == ['completion-1', 'cron:job:exec-1', 'typed', 'kanban-wake0']


def test_only_wakes_keep_seq_order(rt_db):
    rt, db, epoch = rt_db
    for n in range(3):
        _wake(rt, db, epoch, 'kanban-wake', n)
    assert _drain(rt, db, epoch) == ['kanban-wake0', 'kanban-wake1', 'kanban-wake2']


def test_queued_head_matches_the_claim(rt_db):
    rt, db, epoch = rt_db
    _wake(rt, db, epoch, 'kanban-wake', 0)
    _admit(rt, db, epoch, 'uid:app', 'typed')
    head = rt.queued_head(rt.list_session_admissions(db, session_id='s'))
    assert head['payload']['text'] == 'typed'
    # The authority passes the head it validated; a different head would claim nothing.
    claimed = rt.claim_session_input(db, epoch=epoch, session_id='s', head=head['admission_id'])
    assert claimed['payload']['text'] == 'typed'


def test_deferred_wake():
    import hermes_state_runtime as rt
    assert rt.deferred_wake({'principal_id': 'automation:' + ROUTE, 'request_id': f'["kanban-wake","{ROUTE}","x"]'})
    assert not rt.deferred_wake({'principal_id': 'automation:' + ROUTE, 'request_id': f'["completion","{ROUTE}","x"]'})
    assert not rt.deferred_wake({'principal_id': PERSON, 'request_id': '["kanban-wake","r","x"]'})
    assert not rt.deferred_wake({'principal_id': CRON_PRINCIPAL_ID, 'request_id': 'cron:job:exec-1'})
