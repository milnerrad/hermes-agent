"""A human correction during a delegation result: native ingress, SQLite, real agent tickets."""
import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from gateway.platforms.event import MessageEvent
from gateway.session_ingress import busy_commit
from gateway.session_ingress_context import native_callback
from gateway.session_results import execution_result
from hermes_constants import get_hermes_home
from tests.gateway import test_native_fifo_context_exhaustion as fifo
from tests.gateway.test_busy_images import bare_agent

native = fifo.native


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['model', 'tool', 'unread', 'declined', 'photo', 'children', 'compression',
                                  'unknown', 'stop', 'duplicate', 'stale', 'quote', 'undispatched', 'telegram'])
async def test_correction_joins_delegation_result(native, monkeypatch, case):
    runner, authority, source = native.runner, native.authority, native.source
    if case == 'telegram':
        from gateway.config import Platform, PlatformConfig
        from plugins.platforms.telegram.adapter import TelegramAdapter
        monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', '42')
        monkeypatch.setenv('TELEGRAM_GROUP_ALLOWED_USERS', '42')
        adapter = TelegramAdapter(PlatformConfig(enabled=True, typing_indicator=False))
        monkeypatch.setattr(adapter, 'send', native.adapter.send)
        runner.adapters = {Platform.TELEGRAM: adapter}
        runner._wire_adapter_handlers(adapter)
        native.adapter = adapter
        native.source = source = adapter.build_source(chat_id='-100100', chat_type='group', user_id='42',
                                                       thread_id='17', user_name='Tester')
    key = runner._session_key_for_source(source)
    agent = bare_agent()
    agent._supports_active_turn_redirect = True
    agent._executing_tools = case == 'tool'
    if case != 'declined':
        agent._model_request_active.set()
    if case == 'children':
        agent._active_children.append(object())
    monkeypatch.setattr(runner, '_effective_busy_input_mode', lambda _: 'interrupt')
    monkeypatch.setattr(runner, '_effective_busy_text_mode', lambda _: 'interrupt')
    monkeypatch.setattr(runner, '_session_has_compression_in_flight', AsyncMock(return_value=False))
    monkeypatch.setenv('HERMES_GATEWAY_BUSY_ACK_ENABLED', 'true')
    if case in ('compression', 'unknown', 'stale'):
        async def compression(*args):
            if case == 'stale':
                authority.adopt_agent(sid, authority.executing[sid], bare_agent())
                return False
            return True if case == 'compression' else None
        monkeypatch.setattr('gateway.continuation_redirect.compression_active_for_decision', compression)
    committed = asyncio.get_running_loop().create_future()
    ack = asyncio.Event()
    notices, turns, inputs, anchors = [], [], [], []

    async def record(event, adapter, message):
        notices.append(message)
        ack.set()
        if case == 'telegram':
            assert committed.done(), 'A slow network ACK must not delay the durable command barrier'

    monkeypatch.setattr(runner, '_send_busy_ack_reply', record)
    ready, release = asyncio.Event(), asyncio.Event()
    _, seed = await fifo._admit(native, 'start')
    sid = seed.ref.session_id

    async def turn(event, source, session_key, run_generation):
        turns.append(event.text)
        execution_result.get()['result'] = {'messages': [], 'final_response': 'done'}
        if event.internal:
            assert not event._adapter_drains_after
            authority.adopt_agent(sid, authority.executing[sid], agent)
            runner._session_state(key).turn.agent = agent
            ready.set()
            await release.wait()
            if case == 'unread':
                execution_result.get()['result'].update(failed=True)
            elif case == 'stop':
                execution_result.get()['result'].update(interrupted=True)
            elif case == 'tool':
                inputs.append(agent._drain_pending_steer())
            elif (text := agent._drain_pending_redirect()):
                from agent.conversation_loop import _apply_active_turn_redirect
                from agent.interrupt_control import note_model_dispatch, take_back_undispatched_steers
                messages = [{'role': 'user', 'content': 'result'}]
                assert _apply_active_turn_redirect(agent, messages, text)
                if case == 'undispatched':
                    assert take_back_undispatched_steers(agent, messages) == 1
                else:
                    note_model_dispatch(agent)
                    assert take_back_undispatched_steers(agent, messages) == 0
                    inputs.append(messages[-1]['api_content'])
            anchors.append(event.ledger_message_id)
        return 'done'

    monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
    await authority._drain(seed.ref)
    wake = MessageEvent(text='result', source=source, internal=True, metadata={'gateway_session_id': sid})
    await authority.admit_automation(native.adapter, wake, '["async_delegation","task",""]')
    drain = asyncio.create_task(authority._drain(seed.ref))
    correction = MessageEvent(text='change course', source=source, message_id='102')
    if case == 'quote':
        correction.reply_to_message_id = '77'
        correction.reply_to_text = 'the replacement is blue'
        correction.reply_to_is_own_message = True
    tasks = [drain]
    try:
        await asyncio.wait_for(ready.wait(), 5)
        if case == 'photo':
            from tests.gateway.test_busy_image_fallback import _late_burst
            photo = _late_burst(source)[0]
            await fifo._admit(native, photo.text, photo)
        with native_callback(runner, correction, get_hermes_home()):
            if case == 'telegram':
                correction.reply_to_message_id = source.thread_id
                runner._session_state(key).turn.started_ts -= 10  # outside follow-up grace
                token = busy_commit.set(committed)
                try:
                    tasks.append(asyncio.create_task(runner._handle_message(correction)))
                finally:
                    busy_commit.reset(token)
            else:
                tasks.append(asyncio.create_task(runner._hm_authority_admission(correction, source, key, False)))
        await asyncio.wait_for(ack.wait(), 5)
        if case == 'stop':
            await runner._hm_stop_owner_turn(key)
        if case == 'duplicate':
            copy = replace(correction)
            with native_callback(runner, copy, get_hermes_home()):
                await asyncio.wait_for(runner._hm_authority_admission(copy, source, key, False), 3)
    finally:
        release.set()
        await asyncio.wait_for(asyncio.gather(*tasks), 10)
    redirected = case in ('model', 'tool', 'unread', 'stop', 'duplicate', 'quote', 'undispatched', 'telegram')
    assert ('Redirected current run' if redirected else 'Queued for the next turn') in notices[0]
    assert len(notices) == 1
    if case in ('model', 'tool', 'duplicate', 'quote', 'telegram'):
        if case == 'quote':
            assert 'the replacement is blue' in inputs[0]
        assert inputs[0] and inputs[0].count('change course') == 1 and '102' in inputs[0]
        assert anchors == ['102']
        assert turns == ['start', 'result']
        outcome = 'steered'
    elif case == 'stop':
        assert turns == ['start', 'result']
        outcome = 'cancelled'
    else:
        assert not any(inputs)
        assert turns == ['start', 'result'] + (['first caption'] if case == 'photo' else []) + ['change course']
        outcome = 'completed'
    assert not agent._pending_redirect and not agent._pending_steer
    assert not authority.steer_transfers and not authority.waiters
    rows = authority.persistence.admissions.list(session_id=sid, pending_only=False)
    assert [(r.request_id, r.outcome) for r in rows if r.request_id == '102'] == [('102', outcome)]