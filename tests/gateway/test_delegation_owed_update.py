"""Opt-in completion updates traverse the production producer, FIFO and final send."""
import asyncio
from queue import Queue
from time import monotonic

import pytest

from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent
from gateway.run_notifications_ledger import deliver_async_events
from gateway.session_automation import completion_admission, goal_wake_pin, withdraw_queued
from gateway.session_authority import admission_row
from hermes_cli.goals import manager as goals
from gateway.session_contract import SessionRef
from tests.gateway.test_native_redelivery_after_restart import _gateway, _restart, _settled
from tests.waiting import async_wait_until
from agent.subagents import background as delegation
from terminal_backends.process_registry import process_registry


_FALLBACK = 'The background task finished, but no update was generated.'


async def _dispatch(producer_queue, key, owner, owed):
    result = {'results': [{'status': 'completed', 'summary': 'private worker output'}]}
    handle = delegation.dispatch_async_delegation_batch(
        goals=['Check this'], context=None, toolsets=None, role='leaf', model=None,
        session_key=key, parent_session_id=owner, runner=lambda: result, owed_update=owed,
    )
    assert handle['status'] == 'dispatched'
    original = await asyncio.to_thread(producer_queue.get, True, 10)
    assert original['delegation_id'] == handle['delegation_id']
    assert original.get('owed_update', False) is owed
    return original


@pytest.mark.asyncio
@pytest.mark.parametrize('owed,reply,boundary,visible', [
    (True, '[SILENT]', None, _FALLBACK),
    (True, 'NO_REPLY', None, _FALLBACK),
    (False, '[SILENT]', None, None),
    (True, 'Here is the result.', None, 'Here is the result.'),
    (True, '[SILENT]', 'new', None),
    (True, '[SILENT]', 'wrong-topic', None),
    (True, '[SILENT]', 'cancelled', None),
])
async def test_completion_update_delivery(tmp_path, monkeypatch, owed, reply, boundary, visible):
    runner, adapter, sent, calls = await _gateway(tmp_path, monkeypatch)
    authority = await _restart(runner)
    source = adapter.build_source(chat_id='42', chat_type='group', user_id='42', thread_id='T1')
    human = MessageEvent(text='Check this', source=source, message_id='origin')
    producer_queue = Queue()
    monkeypatch.setattr(process_registry, 'completion_queue', producer_queue)
    try:
        await adapter.handle_message(human)
        await _settled(adapter, sent, calls, want=lambda: 'the answer' in sent)
        key = runner.session_store._generate_session_key(source)
        owner = runner.session_store.peek_session_id(key)
        assert owner and 'the answer' in sent
        original = await _dispatch(producer_queue, key, owner, owed)
        # Make the gateway consume the durable event, not the producer's in-memory copy.
        replay = Queue()
        assert delegation.restore_undelivered_completions(replay) == 1
        evt = replay.get_nowait()
        assert evt['delegation_id'] == original['delegation_id']
        assert evt.get('owed_update', False) is owed

        if boundary == 'new':
            assert runner.session_store.reset_session(key) is not None
            assert runner.session_store.peek_session_id(key) != owner
        elif boundary == 'wrong-topic':
            other = adapter.build_source(chat_id='42', chat_type='group', user_id='42', thread_id='T2')
            await adapter.handle_message(MessageEvent(text='Other topic', source=other, message_id='other'))
            await _settled(adapter, sent, calls, want=lambda: 'Other topic' in calls)
            evt = {**evt, 'session_key': runner.session_store._generate_session_key(other)}
            assert evt['session_key'] != key and runner.session_store.peek_session_id(evt['session_key'])

        calls.clear()
        delivered = []

        async def send(chat_id, content, reply_to=None, metadata=None):
            delivered.append((chat_id, (metadata or {}).get('thread_id'), content))
            return SendResult(success=True, message_id='completion-final')

        async def run_agent(**kwargs):
            calls.append(kwargs['message'])
            return {'final_response': reply, 'messages': [], 'tools': [], 'history_offset': 0,
                    'last_prompt_tokens': 0, 'completed': True}

        monkeypatch.setattr(adapter, 'send', send)
        runner._run_agent = run_agent
        expected = [('42', 'T1', visible)] if visible else []
        if boundary in {'new', 'wrong-topic'}:
            await runner._deliver_async_delegation_group([evt])
            assert completion_admission(runner, evt) is None
            assert calls == delivered == []
            return
        if boundary == 'cancelled':
            with monkeypatch.context() as paused:
                paused.setattr(authority, '_schedule', lambda ref: None)
                assert await runner._deliver_async_delegation_group([evt]) is True
                row = completion_admission(runner, evt)
                assert row is not None and row['status'] == 'queued'
                queued = authority.persistence.admissions.get(admission_id=row['admission_id'])
                assert queued is not None and queued.target_session_id == owner
                assert await withdraw_queued(authority, queued)
            await authority._drain(SessionRef(authority.profile_id, row['target_session_id']))
            cancelled = completion_admission(runner, evt)
            assert cancelled is not None and cancelled['outcome'] == 'cancelled'
            await runner._deliver_async_delegation_group([evt])
            assert calls == delivered == []
            return

        assert await runner._deliver_async_delegation_group([evt]) is True
        await async_wait_until(lambda: (completion_admission(runner, evt) or {}).get('status') == 'terminal')
        drain = next(iter(authority.sessions.values())).task
        if drain is not None:
            await asyncio.wait_for(asyncio.shield(drain), 10)
        assert len(calls) == 1
        assert delivered == expected
        row = completion_admission(runner, evt)
        assert row['target_session_id'] == owner
        runner._completion_deliveries_delivered.clear()  # replay without the in-memory dedupe cache
        await runner._deliver_async_delegation_group([evt])
        assert completion_admission(runner, evt)['admission_id'] == row['admission_id']
        assert len(calls) == 1
        assert delivered == expected
    finally:
        for session in list(authority.sessions.values()):
            if session.task is not None and not session.task.done():
                await asyncio.wait_for(asyncio.shield(session.task), 10)
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('units,reply,evidence', [
    pytest.param((True,), '[SILENT]', False, id='owed-silent'),
    pytest.param((True,), 'NO_REPLY', False, id='owed-no-reply'),
    pytest.param((False,), '[SILENT]', False, id='unowed-silent'),
    pytest.param((False,), 'NO_REPLY', False, id='unowed-no-reply'),
    pytest.param((True,), 'Here is the result.', True, id='substantive'),
    pytest.param((True,), _FALLBACK, True, id='same-words-from-agent'),
    pytest.param((False, True), '[SILENT]', False, id='ordinary-first'),
    pytest.param((True, False), 'NO_REPLY', False, id='owed-first'),
])
async def test_last_completion_goal_evidence(tmp_path, monkeypatch, units, reply, evidence):
    runner, adapter, sent, calls = await _gateway(tmp_path, monkeypatch)
    authority = await _restart(runner)
    producer = Queue()
    monkeypatch.setattr(process_registry, 'completion_queue', producer)
    monkeypatch.setattr(goals, '_get_session_db', lambda: authority.persistence)
    judged = []

    def judge(goal, text, **kwargs):
        judged.append(text)
        if len(judged) == 1:
            return 'continue', 'more work', False, None, False
        return 'done', 'checked', False, None, False

    monkeypatch.setattr(goals, 'judge_goal', judge)
    source = adapter.build_source(chat_id='42', chat_type='group', user_id='42', thread_id='T1')
    try:
        await adapter.handle_message(MessageEvent(text='Check this', source=source, message_id='origin'))
        await _settled(adapter, sent, calls, want=lambda: 'the answer' in sent)
        key = runner.session_store._generate_session_key(source)
        owner = runner.session_store.peek_session_id(key)
        assert owner and 'the answer' in sent
        goals.GoalManager(owner).set('Check this', max_turns=3)
        assert goals.load_goal(owner).status == 'active'
        originals = [await _dispatch(producer, key, owner, owed) for owed in units]
        assert goals.count_active_delegations(owner) == 0  # no live sibling masking a charge
        replay = Queue()
        assert delegation.restore_undelivered_completions(replay) == len(units)
        restored = {evt['delegation_id']: evt for evt in (replay.get_nowait() for _ in units)}
        events = [restored[evt['delegation_id']] for evt in originals]
        assert tuple(evt.get('owed_update', False) for evt in events) == units
        calls.clear()
        sent.clear()

        async def run_agent(**kwargs):
            calls.append(kwargs['message'])
            # Let a real continuation run once and supply its own evidence.
            answer = reply if len(calls) <= len(units) else 'Checks complete.'
            return {'final_response': answer, 'messages': [], 'tools': [], 'history_offset': 0,
                    'last_prompt_tokens': 0, 'completed': True}

        runner._run_agent = run_agent
        # Use the watcher's grouping key, not a hand-assembled mixed delivery group.
        # Repeat with fresh producer copies after losing the in-memory delivery cache.
        first_ids = None
        for batch in (events, originals):
            await deliver_async_events(runner, batch, process_registry, monotonic)
            assert producer.empty()
            task = authority.sessions[owner].task
            if task is not None:
                await asyncio.wait_for(asyncio.shield(task), 10)
            rows = [completion_admission(runner, evt) for evt in batch]
            assert all(row and row['target_session_id'] == owner and row['status'] == 'terminal' for row in rows)
            ids = [row['admission_id'] for row in rows]
            assert len(set(ids)) == len(units)
            if first_ids is None:
                first_ids = ids
            assert ids == first_ids
            wakes = [row for row in authority.persistence.admissions.list(session_id=owner, pending_only=False)
                     if goal_wake_pin(admission_row(row)) is not None]
            state = goals.load_goal(owner)
            assert judged == ([reply, 'Checks complete.'] if evidence else []), (state.turns_used, judged, len(wakes))
            assert state.turns_used == len(judged)
            assert state.status == ('done' if evidence else 'active')
            assert len(wakes) == int(evidence)
            assert len(calls) == len(units) + len(wakes)
            for evt, message in zip(batch, calls):
                assert evt['delegation_id'] in message
            if evidence:
                assert sent.count(reply) == 1
            else:
                assert sent == ([_FALLBACK] if any(units) else [])
            runner._completion_deliveries_delivered.clear()
    finally:
        for session in list(authority.sessions.values()):
            if session.task is not None and not session.task.done():
                await asyncio.wait_for(asyncio.shield(session.task), 10)
        runner.session_store.close_all_db_handles()
