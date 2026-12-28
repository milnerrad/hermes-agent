"""A LOCAL exhaustion reset must use the ownership visible at settlement, not response shaping."""

import asyncio

import pytest

from gateway.platforms.event import MessageEvent
from gateway.session_contract import Submission
from gateway.session_results import execution_result
from gateway.session_runtime_workers import mutation_tasks
from gateway.session_authority import admission_row
from tests.gateway.test_session_end_delegations import _local


@pytest.mark.asyncio
@pytest.mark.parametrize('intervening', ['automation', 'none', 'new_generation', 'new_target'])
async def test_local_exhaustion_reset_rechecks_ownership_after_settlement(tmp_path, monkeypatch, intervening):
    from gateway import session_settlement_recovery as settlement
    from agent.i18n import t

    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    live = authority.sessions[ref.session_id]
    old = runner.session_store.peek_session_id(live.route)
    overflow = await authority.submit(actor, Submission('overflow', ref, {'text': 'overflow'}, 'queue'))
    first_reply, seen = [], []
    arrival = unlock = None
    replacement_id = None
    order_held_by_test = False
    settle = settlement.settle_with_retry

    admission_waiting, reset_waiting = asyncio.Event(), asyncio.Event()

    class ObservedOrder(asyncio.Lock):
        async def acquire(self):
            if self.locked():
                (reset_waiting if admission_waiting.is_set() else admission_waiting).set()
            return await super().acquire()

    order = authority._ordered_writes = ObservedOrder()

    def release_order():
        nonlocal order_held_by_test
        if order_held_by_test:
            order_held_by_test = False
            order.release()

    async def release_when_both_wait():
        # The earlier admission must still be uncommitted when the reset requests its slot.
        await reset_waiting.wait()
        release_order()

    async def turn(event, source, route, generation):
        entry = runner.session_store.lookup_by_session_key(route)
        seen.append((event.text, entry.session_id))
        if event.text != 'overflow':
            execution_result.get()['result'] = {'final_response': 'processed', 'messages': []}
            return 'processed'
        result = {'failed': True, 'compression_exhausted': True, 'messages': []}
        execution_result.get()['result'] = result
        response, kept = await runner._hmwa_compression_exhaustion_reset(
            result, 'context exhausted', entry, route, source, event=event)
        assert kept.session_id == old
        first_reply.append(response)
        return response

    async def settle_with_arrival(owner, lane, target, row, *args):
        nonlocal arrival, unlock, replacement_id, order_held_by_test
        if row['admission_id'] == overflow.admission_id:
            assert live.route in authority.deferred_resets
            assert runner.session_store.peek_session_id(live.route) == old
            if intervening == 'automation':
                await order.acquire()
                order_held_by_test = True
                event = MessageEvent(text='owned follow-up', source=live.source, internal=True, metadata={
                    'gateway_session_key': live.route, 'gateway_session_id': old})
                arrival = asyncio.create_task(authority.admit_automation(
                    runner._adapter_for_source(live.source), event, 'follow-up'))
                await admission_waiting.wait()
                unlock = asyncio.create_task(release_when_both_wait())
        result = await settle(owner, lane, target, row, *args)
        if row['admission_id'] == overflow.admission_id:
            if intervening == 'new_generation':
                runner._invalidate_session_run_generation(live.route, reason='test intervening stop')
            elif intervening == 'new_target':
                replacement = await runner.async_session_store.reset_session(live.route)
                replacement_id = replacement.session_id
        return result

    monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
    monkeypatch.setattr(settlement, 'settle_with_retry', settle_with_arrival)
    drain = asyncio.create_task(authority._drain(ref))
    try:
        await asyncio.wait_for(asyncio.shield(drain), 10)
        current = runner.session_store.peek_session_id(live.route)
        if intervening == 'automation':
            assert current == old, 'the reset abandoned the owner of work admitted during settlement'
            assert seen == [('overflow', old), ('owned follow-up', old)]
            later = await arrival
            assert later.ref == ref
            row = admission_row(authority.persistence.admissions.get(admission_id=later.admission_id))
            assert (row['status'], row['outcome']) == ('terminal', 'completed')
            assert row['payload']['local_automation_v1']['target'] == old
        elif intervening == 'none':
            assert current != old
            assert authority.persistence.sessions.get(old).end_reason == 'session_reset'
        elif intervening == 'new_generation':
            assert current == old
        else:
            assert replacement_id is not None and current == replacement_id
        assert t('gateway.session.auto_reset_context_exhausted').strip() not in first_reply[0]
    finally:
        if unlock is not None and not unlock.done():
            unlock.cancel()
            await asyncio.gather(unlock, return_exceptions=True)
        release_order()
        if not drain.done():
            drain.cancel()
            await asyncio.gather(drain, return_exceptions=True)
        if arrival is not None:
            await asyncio.gather(arrival, return_exceptions=True)
        await asyncio.gather(*mutation_tasks(authority))
        from persistence_assembly import close_stores_under
        close_stores_under(authority.persistence.scope.profile_dir)
