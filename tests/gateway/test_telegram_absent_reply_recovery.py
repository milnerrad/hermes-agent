"""Networkless canonical drain + SQLite + fake Telegram transport reproductions."""
import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from persistence_assembly import profile_scope
from tests.gateway.test_delivery_ledger import _holder

from gateway import delivery_ledger as dl
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.session_results import execution_result
from gateway.session_authority import admission_row


class Transport(BasePlatformAdapter):
    def __init__(self):
        super().__init__(PlatformConfig(enabled=True, typing_indicator=False), Platform.TELEGRAM)
        self._owner_profile = None
        self.sent = []
        self.documents = []
        self.retired = False

    @property
    def send_path_degraded(self):
        return self.retired

    async def connect(self, **kw):
        return True

    async def disconnect(self):
        pass

    async def get_chat_info(self, chat_id):
        return {'id': chat_id}

    async def send(self, chat_id, content, **kw):
        self.sent.append((chat_id, content, kw))
        return SendResult(success=not self.retired, message_id='synthetic',
                          error='send_path_degraded' if self.retired else None)

    async def send_document(self, chat_id, file_path, **kw):
        self.documents.append((chat_id, file_path, kw))
        return SendResult(success=not self.retired, message_id='synthetic-document',
                          error='send_path_degraded' if self.retired else None)


@pytest.fixture
def recovery(owner, monkeypatch, tmp_path):
    runner: Any = object.__new__(GatewayRunner)
    runner.__dict__.update(owner.runner.__dict__)
    owner.runner = runner
    owner.profile_id = str(tmp_path)
    owner.home_path = tmp_path
    runner.session_authority = owner
    runner._session_authorities = {str(tmp_path): owner}
    runner._native_transport_homes = {None: tmp_path}
    runner._adapter_credential_fingerprint = lambda adapter: 'synthetic-credential'
    runner.config = GatewayConfig()
    runner.adapters = {}
    runner._profile_adapters = {}
    runner._background_tasks = set()
    runner.delivery_router = SimpleNamespace(adapters=runner.adapters)
    runner._schedule_planned_restart_replay = lambda: None
    runner._sync_voice_mode_state_to_adapter = lambda adapter: None
    runner._active_profile_name = lambda: 'default'
    runner._adapter_flag = lambda *a: False
    runner._adapter_profile_for_source = lambda source: source.profile
    runner._is_user_authorized_for_source = lambda source, **kw: source.user_id == 'allowed'
    runner._delivery_adapter_for = lambda source: runner.adapters.get(source.platform) if source.profile in (None, 'default') else None
    runner._authorization_adapter = lambda platform, profile=None: runner.adapters.get(platform) if profile in (None, 'default') else None
    async def clear(*a, **kw):
        return None
    runner._clear_durable_active_turn = clear
    runner._schedule_flood_redelivery = lambda *a, **kw: None
    home = tmp_path / "delivery-ledger"
    home.mkdir(exist_ok=True)
    monkeypatch.setattr(dl, "_scope", lambda: profile_scope(home=home))
    monkeypatch.setattr(dl, 'ledger_enabled', lambda: True)
    adapter = Transport()
    adapter.gateway_runner = runner
    runner.adapters[Platform.TELEGRAM] = adapter
    source = adapter.build_source(chat_id='synthetic-chat', chat_type='group', thread_id='topic', user_id='allowed')
    return owner, runner, adapter, source


def ledger_rows():
    with _holder()._read_ctx() as conn:
        # Upstream creates the table lazily on the first ledger operation.
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='delivery_obligations'").fetchone():
            return []
        cursor = conn.execute('SELECT * FROM delivery_obligations')
        fields = [column[0] for column in cursor.description]
        return [dict(zip(fields, row)) for row in cursor]


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['human', 'automation'])
async def test_reply_finishing_without_adapter_is_durable_after_terminal_settlement(recovery, kind):
    owner, runner, adapter, source = recovery
    seeded = None
    if kind == 'automation':
        async def seed(event):
            return None
        runner._handle_message = seed
        event = MessageEvent(text='seed', message_id='seed', source=source)
        from gateway.session_ingress_context import native_callback
        with native_callback(runner, event, owner.home_path):
            seeded = await owner.admit_native(event)
        await owner.sessions[seeded.ref.session_id].task
    entered, release = asyncio.Event(), asyncio.Event()
    async def handle(event):
        entered.set()
        await release.wait()
        execution_result.get()['result'] = {'final_response': 'final answer', 'messages': [], 'completed': True}
        return 'final answer'
    runner._handle_message = handle
    if kind == 'automation':
        assert seeded is not None
        receipt = await owner.admit_automation(adapter, MessageEvent(
            text='question', source=source, internal=True, metadata={'gateway_session_id': seeded.ref.session_id}),
            'synthetic:absent-completion')
    else:
        receipt = await owner.admit_native(MessageEvent(text='question', message_id='human-1', source=source))
    await entered.wait()
    runner.adapters.clear()
    assert ledger_rows() == []
    release.set()
    await owner.sessions[receipt.ref.session_id].task
    assert admission_row(owner.persistence.admissions.get(admission_id=receipt.admission_id))['status'] == 'terminal'
    rows = ledger_rows()
    assert len(rows) == 1, 'settled reply lost its delivery obligation when the adapter vanished'
    assert (rows[0]['state'], rows[0]['last_error']) == ('failed', 'send_path_degraded')
    assert (rows[0]['thread_id'], rows[0]['adapter_profile']) == ('topic', 'default')
    assert not adapter.sent
    replacement = Transport()
    replacement.gateway_runner = runner
    await install(runner, replacement)
    assert len(replacement.sent) == 1 and ledger_rows()[0]['state'] == 'delivered'


@pytest.mark.asyncio
async def test_deferred_attachment_is_uploaded_by_recovery_not_sent_as_literal_text(recovery, tmp_path, monkeypatch):
    owner, runner, adapter, source = recovery
    document = tmp_path / 'answer.pdf'
    document.write_bytes(b'%PDF synthetic fixture')
    from contextlib import contextmanager
    scoped = []
    original_scope = adapter._media_delivery_scope
    @contextmanager
    def scope(bound_source):
        scoped.append(bound_source)
        with original_scope(bound_source):
            yield
    monkeypatch.setattr(adapter, '_media_delivery_scope', scope)
    monkeypatch.setattr('gateway.platforms.base.MEDIA_DELIVERY_SAFE_ROOTS', (tmp_path,))
    async def handle(event):
        runner.adapters.clear()
        return f'answer with attachment\nMEDIA:{document}'
    runner._handle_message = handle
    receipt = await owner.admit_native(MessageEvent(text='question', message_id='media-1', source=source))
    await owner.sessions[receipt.ref.session_id].task
    assert len(ledger_rows()) == 1
    # v1.1.1 scopes both extraction and Docker media staging to the executing source.
    assert len(scoped) == 2
    assert all((s.platform, s.chat_id, s.thread_id, s.profile) ==
               (source.platform, source.chat_id, source.thread_id, source.profile) for s in scoped)
    replacement = Transport()
    replacement.gateway_runner = runner
    runner.adapters[Platform.TELEGRAM] = replacement
    count = await runner._redeliver_failed_obligations_for_platform(Platform.TELEGRAM)
    assert count == 1, str(ledger_rows())
    assert len(replacement.documents) == 1, 'recovery must upload the attachment, not echo its MEDIA reference'
    assert replacement.documents[0][0:2] == ('synthetic-chat', str(document))
    assert replacement.documents[0][2]['metadata']['thread_id'] == 'topic'
    assert len(replacement.sent) == 1 and 'MEDIA:' not in replacement.sent[0][1]
    assert await runner._redeliver_failed_obligations_for_platform(Platform.TELEGRAM) == 0
    assert len(replacement.documents) == len(replacement.sent) == 1


async def install(runner, adapter):
    runner._failed_platforms = {Platform.TELEGRAM: {}}
    runner._update_platform_runtime_status = lambda *a, **kw: None
    runner._schedule_resume_pending_sessions = lambda **kw: None
    async def warnings(*a, **kw):
        return None
    runner._send_startup_warnings = warnings
    await runner._install_reconnected_adapter(Platform.TELEGRAM, adapter)
    for task in list(runner._background_tasks):
        await task


@pytest.mark.asyncio
async def test_disconnect_finish_queued_completion_reconnect_without_human(recovery):
    owner, runner, adapter, source = recovery
    entered, release = asyncio.Event(), asyncio.Event()
    calls = []
    async def handle(event):
        calls.append(event.text)
        if event.text == 'question':
            entered.set()
            await release.wait()
        return 'answer:' + event.text
    runner._handle_message = handle
    event = MessageEvent(text='question', message_id='human-1', source=source)
    from gateway.session_ingress_context import native_callback
    with native_callback(runner, event, owner.home_path):
        first = await owner.admit_native(event)
    await entered.wait()
    completion = await owner.admit_automation(adapter, MessageEvent(text='completion', source=source, internal=True, metadata={'gateway_session_id': first.ref.session_id}), 'synthetic:completion')
    runner.adapters.clear()
    release.set()
    await owner.sessions[first.ref.session_id].task
    live = owner.sessions[first.ref.session_id]
    assert admission_row(owner.persistence.admissions.get(admission_id=completion.admission_id))['status'] == 'queued'
    assert calls == ['question']
    assert len(ledger_rows()) == 1
    replacement = Transport()
    replacement.gateway_runner = runner
    await install(runner, replacement)
    if live.task:
        await live.task
    assert calls == ['question', 'completion'], 'reconnect left canonical completion FIFO paused'
    assert admission_row(owner.persistence.admissions.get(admission_id=completion.admission_id))['status'] == 'terminal'
    assert [row['state'] for row in ledger_rows()] == ['delivered', 'delivered']
    assert len(replacement.sent) == 2
    await install(runner, replacement)
    assert calls == ['question', 'completion'] and len(replacement.sent) == 2


async def paused_native_queue(recovery):
    owner, runner, _adapter, source = recovery
    entered, release = asyncio.Event(), asyncio.Event()
    calls = []
    async def handle(event):
        calls.append(event.text)
        if event.text == 'head':
            entered.set()
            await release.wait()
    runner._handle_message = handle
    first = await owner.admit_native(MessageEvent(text='head', message_id='head', source=source))
    await entered.wait()
    second = await owner.admit_native(MessageEvent(text='queued', message_id='queued', source=source))
    runner.adapters.clear()
    release.set()
    await owner.sessions[first.ref.session_id].task
    assert admission_row(owner.persistence.admissions.get(admission_id=second.admission_id))['status'] == 'queued'
    return second, calls


@pytest.mark.asyncio
@pytest.mark.parametrize('fence', ['wrong_thread', 'wrong_profile', 'revoked_sender', 'suspended', 'reset', 'unknown'])
async def test_reconnect_does_not_override_current_route_and_policy_fences(recovery, fence):
    owner, runner, _adapter, source = recovery
    queued, calls = await paused_native_queue(recovery)
    entry = runner.session_store.lookup_by_session_key(owner.sessions[queued.ref.session_id].route)
    replacement = Transport()
    replacement.gateway_runner = runner
    if fence == 'wrong_thread':
        entry.origin.thread_id = 'other-topic'
    elif fence == 'wrong_profile':
        replacement._owner_profile = 'other-profile'
        runner._delivery_adapter_for = lambda source: None
    elif fence == 'revoked_sender':
        runner._is_user_authorized_for_source = lambda *a, **kw: False
    elif fence == 'suspended':
        entry.suspended = True
    elif fence == 'reset':
        runner.session_store.get_or_create_session(source, force_new=True)
    elif fence == 'unknown':
        # Unknown execution requires a real claim's owner epoch and generation.
        admissions = owner.persistence.admissions
        claimed = admissions.claim(epoch=owner.epoch, session_id=queued.ref.session_id)
        assert claimed.admission_id == queued.admission_id
        assert admissions.mark_unknown(epoch=owner.epoch, admission_id=queued.admission_id,
                                       generation=claimed.generation) == 'unknown'
    await install(runner, replacement)
    task = owner.sessions[queued.ref.session_id].task
    if task:
        await task
    if fence == 'suspended':
        entry.suspended = False  # arbitrary not_found is not a transport pause earned by this edge
    await install(runner, replacement)
    assert calls == ['head'], f'reconnect bypassed {fence}'
    row = admission_row(owner.persistence.admissions.get(admission_id=queued.admission_id))
    if fence == 'unknown':
        # A lost native chat turn is resolved once, never replayed. Only its
        # interruption notice may go out; no original model reply or attachment.
        from agent.turn_failure_copy import LOST_CHAT_TURN_NOTICE
        from gateway.session_unattended_unknown import drain_lost_turn_notices
        await drain_lost_turn_notices(owner)
        assert (row['status'], row['outcome']) == ('terminal', 'interrupted')
        assert [(chat, text) for chat, text, _ in replacement.sent] == [
            (source.chat_id, f'⚠️ {LOST_CHAT_TURN_NOTICE}')]
        assert not replacement.documents
        return
    if fence in ('wrong_thread', 'reset'):
        # v0.22.7 refuses a repeatedly conflicting head so it cannot strand successors.
        # The safety contract is no unauthorized execution/delivery, not indefinite pausing.
        assert (row['status'], row['outcome']) == ('terminal', 'cancelled')
    else:
        assert row['status'] in ('queued', 'unknown')
    assert replacement.sent == [] and ledger_rows() == []


@pytest.mark.asyncio
async def test_failed_turn_filtered_media_and_intentional_silence_remain_filtered(recovery, tmp_path):
    owner, runner, _adapter, source = recovery
    async def failed(event):
        runner.adapters.clear()
        execution_result.get()['result'] = {'failed': True, 'final_response': f'raw failure MEDIA:{tmp_path}/secret.pdf'}
        return 'failed safely'  # production handler strips failed-turn media before returning
    runner._handle_message = failed
    receipt = await owner.admit_native(MessageEvent(text='question', source=source, message_id='failed'))
    await owner.sessions[receipt.ref.session_id].task
    assert 'secret.pdf' not in ledger_rows()[0]['content']
    replacement = Transport()
    replacement.gateway_runner = runner
    await install(runner, replacement)
    assert len(replacement.sent) == 1 and replacement.documents == []
    async def silent(event):
        runner.adapters.clear()
    runner._handle_message = silent
    receipt = await owner.admit_native(MessageEvent(text='quiet', source=source, message_id='silent'))
    await owner.sessions[receipt.ref.session_id].task
    assert len(ledger_rows()) == 1


@pytest.mark.asyncio
async def test_reconnect_racing_inflight_absence_preflight_is_consumed_once(recovery):
    owner, runner, _adapter, _source = recovery
    queued, calls = await paused_native_queue(recovery)
    live = owner.sessions[queued.ref.session_id]
    entered, release = asyncio.Event(), asyncio.Event()
    original = owner._claim_next
    once = True
    from persistence.core.errors import AuthorityRefusal
    async def delayed(ref, current):
        nonlocal once
        if once:
            once = False
            entered.set()
            await release.wait()
            raise AuthorityRefusal('not_found', field='adapter')
        return await original(ref, current)
    owner._claim_next = delayed
    owner._schedule(queued.ref)
    await entered.wait()
    replacement = Transport()
    replacement.gateway_runner = runner
    await install(runner, replacement)
    release.set()
    await live.task
    assert calls == ['head', 'queued']
    await install(runner, replacement)
    assert calls == ['head', 'queued']


@pytest.mark.asyncio
async def test_reconnect_before_deferred_ledger_write_does_not_strand_late_obligation(recovery, monkeypatch):
    owner, runner, adapter, source = recovery
    extracting, release = asyncio.Event(), asyncio.Event()
    original = adapter._extract_response_content
    async def extract(*a, **kw):
        extracting.set()
        await release.wait()
        return await original(*a, **kw)
    monkeypatch.setattr(adapter, '_extract_response_content', extract)
    async def handle(event):
        runner.adapters.clear()
        return 'late reply'
    runner._handle_message = handle
    receipt = await owner.admit_native(MessageEvent(text='question', message_id='late', source=source))
    await extracting.wait()
    assert admission_row(owner.persistence.admissions.get(admission_id=receipt.admission_id))['status'] == 'terminal'
    assert ledger_rows() == []
    replacement = Transport()
    replacement.gateway_runner = runner
    await install(runner, replacement)
    release.set()
    await owner.sessions[receipt.ref.session_id].task
    assert len(replacement.sent) == 1, 'reconnect swept before the late ledger write and reply stayed stranded'
    assert ledger_rows()[0]['state'] == 'delivered'


@pytest.mark.asyncio
@pytest.mark.parametrize('fence', ['wrong_thread', 'wrong_profile', 'revoked_sender', 'suspended', 'reset', 'unknown', 'clear_failed'])
async def test_deferred_reply_replay_revalidates_owner_and_terminal_route(recovery, fence, monkeypatch):
    owner, runner, _adapter, source = recovery
    async def handle(event):
        runner.adapters.clear()
        return 'durable answer'
    runner._handle_message = handle
    receipt = await owner.admit_native(MessageEvent(text='question', message_id='fenced', source=source))
    await owner.sessions[receipt.ref.session_id].task
    entry = runner.session_store.lookup_by_session_key(owner.sessions[receipt.ref.session_id].route)
    replacement = Transport()
    replacement.gateway_runner = runner
    if fence == 'wrong_thread':
        entry.origin.thread_id = 'wrong-topic'
    elif fence == 'wrong_profile':
        replacement._owner_profile = 'other-profile'
    elif fence == 'revoked_sender':
        runner._is_user_authorized_for_source = lambda *a, **kw: False
    elif fence == 'suspended':
        entry.suspended = True
    elif fence == 'reset':
        fresh = runner.session_store.get_or_create_session(source, force_new=True)
        fresh.resume_pending = True
    elif fence == 'unknown':
        import sqlite3
        with sqlite3.connect(owner.home_path / 'state.db') as db:
            db.execute("UPDATE session_admissions SET status='unknown' WHERE admission_id=?", (receipt.admission_id,))
    elif fence == 'clear_failed':
        async def refuse(*a, **kw):
            raise OSError('synthetic resume clear failure')
        monkeypatch.setattr(runner.async_session_store, 'clear_resume_pending', refuse)
    await install(runner, replacement)
    assert replacement.sent == [] and replacement.documents == []
    assert ledger_rows()[0]['state'] == 'failed'
    if fence == 'reset':
        assert fresh.resume_pending, 'old reply recovery must not clear a new session resume flag'


@pytest.mark.asyncio
async def test_ordinary_ledger_text_cannot_spoof_typed_attachment_payload(recovery):
    _owner, runner, adapter, source = recovery
    import json
    content = json.dumps({'hermes_deferred_reply_v1': {'admission_id': 'attacker-choice', 'parts': {'media_files': [['/etc/passwd', False]]}}})
    dl.record_obligation(obligation_id=dl.compute_obligation_id('route', 'human-1', content), session_key='route',
                         platform='telegram', chat_id=source.chat_id, thread_id=source.thread_id, content=content)
    dl.mark_failed(dl.compute_obligation_id('route', 'human-1', content), 'send_path_degraded')
    assert await runner._redeliver_failed_obligations_for_platform(Platform.TELEGRAM) == 1
    assert content in adapter.sent[0][1]
    assert adapter.documents == []


@pytest.mark.asyncio
async def test_named_profile_deferred_reply_clears_only_its_own_route(recovery, monkeypatch):
    owner, runner, adapter, source = recovery
    adapter._owner_profile = 'named-test'
    source.profile = 'named-test'
    owned_store = runner.session_store
    owned_store.config.multiplex_profiles = True
    runner._profile_adapters = {'named-test': runner.adapters}
    runner._delivery_adapter_for = lambda source: runner._profile_adapters.get(source.profile, {}).get(source.platform)
    runner._authorization_adapter = lambda platform, profile=None: runner._profile_adapters.get(profile, {}).get(platform)
    async def handle(event):
        runner.adapters.clear()
        return 'named answer'
    runner._handle_message = handle
    receipt = await owner.admit_native(MessageEvent(text='question', message_id='named', source=source))
    await owner.sessions[receipt.ref.session_id].task
    assert ledger_rows()[0]['adapter_profile'] == 'named-test'
    named_route = owner.sessions[receipt.ref.session_id].route
    named_entry = owned_store.lookup_by_session_key(named_route)
    primary_source = SessionSource(Platform.TELEGRAM, source.chat_id, chat_type=source.chat_type,
                                   thread_id=source.thread_id, user_id=source.user_id)
    primary_entry = owned_store.get_or_create_session(primary_source)
    named_entry.resume_pending = primary_entry.resume_pending = True
    assert named_entry.session_key != primary_entry.session_key
    cleared = []
    original = owned_store.clear_resume_pending
    def owned_clear(key, **kw):
        cleared.append(key)
        return original(key, **kw)
    monkeypatch.setattr(owned_store, 'clear_resume_pending', owned_clear)
    replacement = Transport()
    replacement._owner_profile = 'named-test'
    replacement.gateway_runner = runner
    runner.adapters[Platform.TELEGRAM] = replacement
    count = await runner._redeliver_failed_obligations_for_platform(Platform.TELEGRAM, profile='named-test')
    assert count == 1 and len(replacement.sent) == 1
    assert cleared == [named_route]
    assert not named_entry.resume_pending and primary_entry.resume_pending


@pytest.mark.asyncio
async def test_reset_between_preflight_and_strict_resume_clear_cannot_clear_new_session(recovery, monkeypatch):
    owner, runner, _adapter, source = recovery
    async def handle(event):
        runner.adapters.clear()
        return 'old answer'
    runner._handle_message = handle
    receipt = await owner.admit_native(MessageEvent(text='question', message_id='reset-race', source=source))
    await owner.sessions[receipt.ref.session_id].task
    original = runner.async_session_store.clear_resume_pending
    fresh = []
    async def reset_before_write(key, **kw):
        entry = runner.session_store.get_or_create_session(source, force_new=True)
        entry.resume_pending = True
        fresh.append(entry)
        return await original(key, **kw)
    monkeypatch.setattr(runner.async_session_store, 'clear_resume_pending', reset_before_write)
    replacement = Transport()
    replacement.gateway_runner = runner
    await install(runner, replacement)
    assert replacement.sent == []
    assert fresh and fresh[0].resume_pending, 'a raced reset lost the new session resume flag'
    assert ledger_rows()[0]['state'] == 'failed'

@pytest.mark.asyncio
@pytest.mark.parametrize('replacement_timing', [
    'after_delivery', 'at_settlement', 'during_execution', 'after_connected_completion',
])
@pytest.mark.parametrize('attachment', [False, True])
async def test_settled_transport_replacement_uses_durable_handoff(
        recovery, tmp_path, monkeypatch, replacement_timing, attachment):
    from gateway import session_ingress
    from gateway.session_deferred_delivery import deferred_payload
    owner, runner, old, source = recovery
    document = tmp_path / 'answer.pdf'
    document.write_bytes(b'%PDF synthetic fixture')
    monkeypatch.setattr('gateway.platforms.base.MEDIA_DELIVERY_SAFE_ROOTS', (tmp_path,))
    replacement = Transport()
    replacement.gateway_runner = runner
    calls = []

    async def handle(event):
        calls.append(event.text)
        if replacement_timing != 'after_connected_completion':
            runner.adapters.clear()
            old.retired = True
        if replacement_timing == 'during_execution':
            runner.adapters[Platform.TELEGRAM] = replacement
        response = 'completed answer' + (f'\nMEDIA:{document}' if attachment else '')
        execution_result.get()['result'] = {'final_response': response, 'messages': [], 'completed': True}
        return response
    runner._handle_message = handle
    real_deliver = session_ingress.deliver_settled

    async def replace_after_terminal(authority, admission_id):
        assert admission_row(owner.persistence.admissions.get(admission_id=admission_id))['status'] == 'terminal'
        if replacement_timing in ('at_settlement', 'after_connected_completion'):
            old.retired = True
            runner.adapters[Platform.TELEGRAM] = replacement
            # The reconnect sweep has already happened before this handoff publishes its row.
            assert await runner._redeliver_failed_obligations_for_platform(Platform.TELEGRAM) == 0
        return await real_deliver(authority, admission_id)
    monkeypatch.setattr(session_ingress, 'deliver_settled', replace_after_terminal)
    receipt = await owner.admit_native(MessageEvent(text='question', message_id='replacement', source=source))
    await owner.sessions[receipt.ref.session_id].task
    rows = ledger_rows()
    assert len(rows) == 1 and deferred_payload(rows[0]) is not None, rows
    if replacement_timing == 'after_delivery':
        assert rows[0]['state'] == 'failed' and not replacement.sent
    runner.adapters[Platform.TELEGRAM] = replacement
    await runner._redeliver_failed_obligations_for_platform(Platform.TELEGRAM)
    assert calls == ['question']
    assert not old.sent and not old.documents, 'retired adapter must never own the send'
    assert len(replacement.sent) == 1
    assert len(replacement.documents) == int(attachment)
    assert replacement.sent[0][2]['metadata']['thread_id'] == 'topic'
    if attachment:
        assert replacement.documents[0][0:2] == ('synthetic-chat', str(document))
        assert replacement.documents[0][2]['metadata']['thread_id'] == 'topic'
    assert ledger_rows()[0]['state'] == 'delivered'
    assert await runner._redeliver_failed_obligations_for_platform(Platform.TELEGRAM) == 0
    assert len(replacement.sent) == 1 and len(replacement.documents) == int(attachment)


@pytest.mark.asyncio
@pytest.mark.parametrize('replacement_timing', [
    'after_delivery', 'at_settlement', 'during_execution', 'after_connected_completion',
])
async def test_settled_transport_replacement_rechecks_current_sender(recovery, monkeypatch, replacement_timing):
    from gateway import session_ingress
    from gateway.session_deferred_delivery import deferred_payload
    owner, runner, old, source = recovery
    replacement = Transport()
    replacement.gateway_runner = runner
    calls = []

    async def handle(event):
        calls.append(event.text)
        if replacement_timing != 'after_connected_completion':
            runner.adapters.clear()
            old.retired = True
        if replacement_timing == 'during_execution':
            runner.adapters[Platform.TELEGRAM] = replacement
        execution_result.get()['result'] = {'final_response': 'sensitive answer', 'messages': [], 'completed': True}
        return 'sensitive answer'
    runner._handle_message = handle
    real_deliver = session_ingress.deliver_settled

    async def revoke_after_terminal(authority, admission_id):
        assert admission_row(owner.persistence.admissions.get(admission_id=admission_id))['status'] == 'terminal'
        runner._is_user_authorized_for_source = lambda source, **kw: False
        if replacement_timing in ('at_settlement', 'after_connected_completion'):
            old.retired = True
            runner.adapters[Platform.TELEGRAM] = replacement
        return await real_deliver(authority, admission_id)
    monkeypatch.setattr(session_ingress, 'deliver_settled', revoke_after_terminal)
    receipt = await owner.admit_native(MessageEvent(text='question', message_id='revocation-race', source=source))
    await owner.sessions[receipt.ref.session_id].task
    runner.adapters[Platform.TELEGRAM] = replacement
    assert await runner._redeliver_failed_obligations_for_platform(Platform.TELEGRAM) == 0
    assert calls == ['question']
    assert not replacement.sent and not old.sent
    assert not replacement.documents and not old.documents
    rows = ledger_rows()
    assert len(rows) == 1 and deferred_payload(rows[0]) is not None
    assert rows[0]['state'] == 'failed'
