"""Stop racing a native redirect whose receiving turn has already returned."""
import asyncio
import threading
from unittest.mock import AsyncMock

import pytest

from gateway import session_results
from gateway.platforms.event import MessageEvent
from gateway.session_ingress_context import native_callback
from hermes_constants import get_hermes_home
from tests.gateway import test_native_fifo_context_exhaustion as fifo
from tests.gateway.test_busy_images import bare_agent

native = fifo.native


@pytest.mark.asyncio
@pytest.mark.parametrize('phase', ['before_write', 'in_write', 'no_stop', 'consumed'])
async def test_unread_redirect_at_settlement(native, monkeypatch, phase):
    runner, authority, source = native.runner, native.authority, native.source
    key = runner._session_key_for_source(source)
    agent = bare_agent()
    agent._supports_active_turn_redirect = True
    agent._executing_tools = False
    agent._model_request_active.set()
    monkeypatch.setattr(runner, '_effective_busy_input_mode', lambda _: 'interrupt')
    monkeypatch.setattr(runner, '_effective_busy_text_mode', lambda _: 'interrupt')
    monkeypatch.setattr(runner, '_session_has_compression_in_flight', AsyncMock(return_value=False))
    monkeypatch.setenv('HERMES_GATEWAY_BUSY_ACK_ENABLED', 'true')
    ready, accepted = asyncio.Event(), asyncio.Event()
    notices, turns = [], []
    _, seed = await fifo._admit(native, 'start')
    sid = seed.ref.session_id

    async def acknowledge(event, adapter, message):
        notices.append(message)
        accepted.set()

    async def turn(event, source, session_key, run_generation):
        turns.append(event.text)
        session_results.execution_result.get()['result'] = {'messages': [], 'final_response': 'done'}
        if event.internal:
            authority.adopt_agent(sid, authority.executing[sid], agent)
            runner._session_state(key).turn.agent = agent
            ready.set()
            await accepted.wait()
            if phase == 'consumed':
                assert agent._drain_pending_redirect()
        return 'done'

    monkeypatch.setattr(runner, '_send_busy_ack_reply', acknowledge)
    monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
    await authority._drain(seed.ref)
    wake = MessageEvent(text='result', source=source, internal=True, metadata={'gateway_session_id': sid})
    await authority.admit_automation(native.adapter, wake, '["async_delegation","task",""]')
    entered, release = threading.Event(), threading.Event()
    if phase == 'in_write':
        # Already decided to requeue, but the WAL reader still sees terminal/steering.
        from persistence.sqlite.authority import _runtime as target
        name = '_requeue_transfer'
    else:
        target, name = session_results, 'finish_result'
    finish = getattr(target, name)

    def gated_finish(*args, **kwargs):
        if phase == 'in_write' or kwargs.get('transfers'):  # Ticket withdrawn, but settlement not yet written.
            entered.set()
            assert release.wait(10)
        return finish(*args, **kwargs)

    monkeypatch.setattr(target, name, gated_finish)
    tasks = [asyncio.create_task(authority._drain(seed.ref))]
    try:
        await asyncio.wait_for(ready.wait(), 5)
        correction = MessageEvent(text='change course', source=source, message_id='102')
        with native_callback(runner, correction, get_hermes_home()):
            tasks.append(asyncio.create_task(runner._hm_authority_admission(correction, source, key, False)))
        assert await asyncio.to_thread(entered.wait, 5)
        assert 'Redirected current run' in notices[0]
        if phase == 'in_write':
            fenced = asyncio.Event()
            fence = authority.fence_route

            def mark_fenced(*args):
                fence(*args)
                fenced.set()

            monkeypatch.setattr(authority, 'fence_route', mark_fenced)
            tasks.append(asyncio.create_task(runner._hm_stop_owner_turn(key)))
            await asyncio.wait_for(fenced.wait(), 5)
        elif phase != 'no_stop':
            await asyncio.wait_for(runner._hm_stop_owner_turn(key), 5)
    finally:
        accepted.set()
        release.set()
        await asyncio.wait_for(asyncio.gather(*tasks), 10)
    assert turns == ['start', 'result'] + (['change course'] if phase == 'no_stop' else [])
    outcome = {'no_stop': 'completed', 'consumed': 'steered'}.get(phase, 'cancelled')
    rows = authority.persistence.admissions.list(session_id=sid, pending_only=False)
    assert [r.outcome for r in rows if r.request_id == '102'] == [outcome]
    assert not authority.waiters and not authority.steer_transfers and not authority.native_transfer_fences
