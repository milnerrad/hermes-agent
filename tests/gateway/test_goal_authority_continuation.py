"""Ordinary catalogue scheduler decisions through the private durable FIFO."""
import asyncio
from unittest.mock import AsyncMock

import pytest

from gateway.platforms.event import MessageEvent
from gateway.session_automation import admit_route_wake, goal_wake_pin
from hermes_cli.goals import manager as goals
from gateway.session_authority import admission_row
from tests.gateway.test_native_redelivery_after_restart import _gateway, _restart, _settled


def _rows(authority, sid, *, pending_only=True):
    return [admission_row(row) for row in authority.persistence.admissions.list(
        session_id=sid, pending_only=pending_only)]


@pytest.mark.asyncio
@pytest.mark.parametrize('control', ['none', 'pause', 'pause-resume', 'clear', 'replace', 'stop', 'estop', 'human-first'])
async def test_durable_goal_wake_revision_and_replay(tmp_path, monkeypatch, control):
    runner, adapter, sent, calls = await _gateway(tmp_path, monkeypatch)
    authority = await _restart(runner)
    monkeypatch.setattr(goals, '_get_session_db', lambda: authority.persistence)
    source = adapter.build_source(chat_id='42', chat_type='dm', user_id='42', thread_id='T1')
    await adapter.handle_message(MessageEvent(text='Catalogue', source=source, message_id='human'))
    await _settled(adapter, sent, calls, want=lambda: 'the answer' in sent)
    key = runner.session_store._generate_session_key(source)
    sid = runner.session_store.peek_session_id(key)
    mgr = goals.GoalManager(sid)
    mgr.set('Catalogue sample colours')
    monkeypatch.setattr(goals, 'judge_goal', lambda *a, **k: ('continue', 'entries remain', False, None, False))
    decision = mgr.evaluate_after_turn('partial catalogue')
    metadata = {'gateway_session_id': sid, 'goal_revision': mgr.state.revision,
                'goal_stop_epoch': authority.route_epoch(key)}
    schedule = authority._schedule
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    try:
        if control == 'human-first':
            from gateway.session_ingress_context import native_callback
            from hermes_constants import get_hermes_home
            human = MessageEvent(text='Human catalogue correction', source=source, message_id='correction')
            with native_callback(runner, human, get_hermes_home()):
                await authority.admit_native(human)
        for _ in range(2):
            assert await admit_route_wake(runner, adapter, source, decision['continuation_prompt'],
                                          'goal-continuation', metadata=metadata)
        rows = _rows(authority, sid)
        assert len(rows) == (2 if control == 'human-first' else 1)
        assert goal_wake_pin(rows[-1]) == (key, sid, mgr.state.revision)
        if control == 'pause':
            mgr.pause()
        elif control == 'pause-resume':
            mgr.pause()
            mgr.resume()
        elif control == 'clear':
            mgr.clear()
        elif control == 'replace':
            mgr.set('Different catalogue')
        elif control == 'stop':
            await runner._hm_stop_owner_turn(key)
        elif control == 'estop':
            monkeypatch.setattr('agent.estop.paused_reply', lambda *a, **k: 'paused')
        monkeypatch.setattr(goals, 'judge_goal', lambda *a, **k: ('done', 'catalogue reviewed', False, None, False))
        from gateway.session_contract import SessionRef
        monkeypatch.setattr(authority, '_schedule', schedule)
        schedule(SessionRef(authority.profile_id, sid))
        task = authority.sessions[sid].task
        if task is not None:
            await asyncio.wait_for(asyncio.shield(task), 10)
        assert len(calls) == (2 if control in ('none', 'human-first') else 1)
        if control == 'human-first':
            assert calls[-1] == 'Human catalogue correction'
        rows = _rows(authority, sid, pending_only=False)
        assert len(rows) == (3 if control == 'human-first' else 2) and rows[-1]['status'] == 'terminal'
        if control == 'stop':
            assert rows[-1]['outcome'] == 'cancelled'
    finally:
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_native_turn_budget_and_continuation_refusal(tmp_path, monkeypatch):
    runner, adapter, sent, calls = await _gateway(tmp_path, monkeypatch)
    authority = await _restart(runner)
    monkeypatch.setattr(goals, '_get_session_db', lambda: authority.persistence)
    source = adapter.build_source(chat_id='42', chat_type='dm', user_id='42', thread_id='T1')
    await adapter.handle_message(MessageEvent(text='Catalogue', source=source, message_id='human'))
    await _settled(adapter, sent, calls, want=lambda: 'the answer' in sent)
    key = runner.session_store._generate_session_key(source)
    sid = runner.session_store.peek_session_id(key)
    mgr = goals.GoalManager(sid)
    mgr.set('Catalogue sample colours', max_turns=3)
    monkeypatch.setattr(goals, 'judge_goal', lambda *a, **k: ('continue', 'entries remain', False, None, False))
    try:
        await adapter.handle_message(MessageEvent(text='Start catalogue', source=source, message_id='start'))
        await _settled(adapter, sent, calls, want=lambda: goals.load_goal(sid).status == 'paused')
        task = authority.sessions[sid].task
        if task is not None:
            await asyncio.wait_for(asyncio.shield(task), 10)
        assert len(calls) == 4
        assert goals.load_goal(sid).turns_used == 3
        assert len(_rows(authority, sid, pending_only=False)) == 4
        assert not adapter._pending_messages
        mgr = goals.GoalManager(sid)
        mgr.resume()
        monkeypatch.setattr('gateway.session_automation.admit_route_wake', AsyncMock(return_value=False))
        await adapter.handle_message(MessageEvent(text='Resume catalogue', source=source, message_id='resume'))
        await _settled(adapter, sent, calls, want=lambda: any('not queued' in s for s in sent))
        assert len(calls) == 5
        assert any('not queued' in s for s in sent)
        assert not adapter._pending_messages
    finally:
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_stop_after_last_agent_generation_check(tmp_path, monkeypatch):
    runner, adapter, sent, calls = await _gateway(tmp_path, monkeypatch)
    authority = await _restart(runner)
    monkeypatch.setattr(goals, '_get_session_db', lambda: authority.persistence)
    source = adapter.build_source(chat_id='42', chat_type='dm', user_id='42', thread_id='T1')
    await adapter.handle_message(MessageEvent(text='Catalogue', source=source, message_id='human'))
    await _settled(adapter, sent, calls, want=lambda: 'the answer' in sent)
    key = runner.session_store._generate_session_key(source)
    sid = runner.session_store.peek_session_id(key)
    goals.GoalManager(sid).set('Catalogue sample colours', max_turns=2)
    monkeypatch.setattr(goals, 'judge_goal', lambda *a, **k: ('continue', 'entries remain', False, None, False))
    shape = runner._hmwa_shape_agent_response
    stopped = []

    async def stop_at_shape(*args, **kwargs):
        if not stopped:
            # This is the first await AFTER the last agent-result generation check.
            # The owner stop's route fence is the cancellation authority for writes.
            authority.fence_route(key)
            stopped.append(authority.route_epoch(key))
        return await shape(*args, **kwargs)

    monkeypatch.setattr(runner, '_hmwa_shape_agent_response', stop_at_shape)
    try:
        await adapter.handle_message(MessageEvent(text='Start catalogue', source=source, message_id='start'))
        await _settled(adapter, sent, calls, want=lambda: bool(stopped))
        task = authority.sessions[sid].task
        if task is not None:
            await asyncio.wait_for(asyncio.shield(task), 10)
        assert stopped == [1]
        assert len(calls) == 2
        assert not any(goal_wake_pin(row) is not None for row in
                       _rows(authority, sid, pending_only=False))
        assert goals.load_goal(sid).turns_used == 0
    finally:
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('action', ['skip', 'rewrite', 'allow'])
async def test_goal_wake_dispatch_and_anchor(tmp_path, monkeypatch, action):
    from hermes_cli import lifecycle
    from gateway.platforms.base import _reply_anchor_for_event
    runner, adapter, sent, calls = await _gateway(tmp_path, monkeypatch)
    authority = await _restart(runner)
    monkeypatch.setattr(goals, '_get_session_db', lambda: authority.persistence)
    source = adapter.build_source(chat_id='42', chat_type='dm', user_id='42', thread_id='T1')
    await adapter.handle_message(MessageEvent(text='Catalogue', source=source, message_id='human'))
    await _settled(adapter, sent, calls, want=lambda: 'the answer' in sent)
    key = runner.session_store._generate_session_key(source)
    sid = runner.session_store.peek_session_id(key)
    goals.GoalManager(sid).set('Catalogue sample colours', max_turns=2)
    monkeypatch.setattr(goals, 'judge_goal', lambda *a, **k: ('continue', 'entries remain', False, None, False))
    hook_calls, anchors = [], []
    original_hook = lifecycle.ainvoke_hook
    original_agent = runner._run_agent

    async def hook(name, **kwargs):
        if name == 'pre_gateway_dispatch':
            event = kwargs['event']
            hook_calls.append(event.text)
            if event.text.startswith('[Continuing toward your standing goal]'):
                return [{'action': action, 'text': 'Rewritten catalogue'}]
        return await original_hook(name, **kwargs)

    async def agent(**kwargs):
        anchors.append(kwargs['event_message_id'])
        return await original_agent(**kwargs)

    # Do not stub the anchor helper: exercise actual Telegram DM-topic routing.
    assert runner._reply_anchor_for_event is _reply_anchor_for_event
    monkeypatch.setattr(lifecycle, 'ainvoke_hook', hook)
    monkeypatch.setattr(runner, '_run_agent', agent)
    try:
        await adapter.handle_message(MessageEvent(text='Start catalogue', source=source, message_id='start'))
        await _settled(adapter, sent, calls, want=lambda: len(calls) >= 2)
        task = authority.sessions[sid].task
        if task is not None:
            await asyncio.wait_for(asyncio.shield(task), 10)
        assert len(hook_calls) == 2
        assert hook_calls[0] == 'Start catalogue'
        assert hook_calls[1].startswith('[Continuing toward your standing goal]')
        assert len(calls) == (2 if action == 'skip' else 3)
        if action == 'rewrite':
            assert calls[-1] == 'Rewritten catalogue'
        if action == 'allow':
            assert calls[-1].startswith('[Continuing toward your standing goal]')
        assert anchors == (['start'] if action == 'skip' else ['start', None])
        assert not adapter._pending_messages
    finally:
        runner.session_store.close_all_db_handles()
