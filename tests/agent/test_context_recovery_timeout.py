"""Synthetic active backup streams exercise the real host/fence/overflow path."""
import copy
import threading
import time
from types import SimpleNamespace

import pytest

from agent.turn_retry_state import TurnRetryState
from tests.fixtures.storage_read import transcript_rows
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

from tests.agent.test_native_backup_timeout import BackupAgent
from tests.agent.test_context_recovery_core import offline_catalog, recovery_state


@pytest.mark.parametrize('prior_failures', [0, 1])
def test_native_overflow_timeout_is_recoverable_and_cooldown_blocks_reentry(monkeypatch, tmp_path, prior_failures):
    from agent import conversation_compression as cc
    from agent.context_compressor import ContextCompressor
    from hermes_cli import config
    from tools.context import propagate_context_to_thread
    propagate_context_to_thread(lambda: None)()
    monkeypatch.setattr(config, 'load_config', lambda: {'compression':{
        'native_backup_timeout_seconds':.25, 'context_timeout_seconds':.1,
        'context_total_ceiling_seconds':5}})
    monkeypatch.setattr('agent.context_compressor.get_model_context_length', lambda *a, **k: 300000)
    agent = BackupAgent()
    agent._interrupt_requested = False
    agent.context_compressor = ContextCompressor(model='offline', config_context_length=300000, quiet_mode=True)
    agent.context_compressor._consecutive_timeout_failures = prior_failures
    agent.tools = []
    agent.log_prefix = ''
    agent._buffer_diagnostic_status = lambda *a: None
    agent._flush_status_buffer = lambda: None
    agent._vprint = lambda *a, **k: None
    persisted = []
    agent._persist_session = lambda messages, history: persisted.append(copy.deepcopy(messages))
    calls, fences, late_commits = [], [], []
    finished = threading.Event()
    def worker(agent, messages, system, **kwargs):
        if cc._automatic_compression_gate_blocks(agent, kwargs['bypass_cooldown']):
            return messages, system
        calls.append('summary')
        fence = kwargs['commit_fence']
        fences.append(fence)
        while not fence.is_cancelled:
            fence.touch_progress()  # active substantive progress, not an idle timeout
            time.sleep(.005)
        # A delayed stream tries to commit after host cancellation.
        late_commits.append(fence.begin_commit())
        finished.set()
        return messages, system
    monkeypatch.setattr(cc, 'compress_context', worker)
    monkeypatch.setattr(cc, '_retry_compression_on_fallback_chain', lambda **k: pytest.fail('native backup must stay bounded'))
    messages = [{'role':'user','content':'original history'}, {'role':'assistant','content':'old answer'},
                {'role':'user','content':'accepted human input'}]
    before = copy.deepcopy(messages)
    state = recovery_state(agent, messages)
    verdict = state.compress(state.request_tokens(), TurnRetryState(), fail_on_timeout=True)
    assert finished.wait(1)
    assert verdict.action == 'return'
    result = verdict.result
    assert result['failure_reason'] == 'context_compression_timeout'
    assert result['failure_retryable'] is True
    assert not result.get('compression_exhausted')
    assert result['messages'] == before == messages
    assert persisted[-1] == before
    assert late_commits == [False]
    assert fences[0].is_cancelled and not fences[0].extend_deadline(600)
    assert agent.context_compressor.get_active_compression_failure_cooldown()
    # New turn/state, same compressor/session: do not spend a second summary budget.
    second = recovery_state(agent, messages).compress(state.request_tokens(), TurnRetryState(), fail_on_timeout=True)
    assert second.action == 'return'
    assert not second.result.get('compression_exhausted')
    assert calls == ['summary']
    assert messages == before
    persist_actual_timeout_through_gateway(result, tmp_path)


def persist_actual_timeout_through_gateway(result, tmp_path):
    """The exact host-produced result, not a fabricated gateway-only timeout dict."""
    import asyncio
    from gateway.config import GatewayConfig, Platform
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource, SessionStore
    from gateway.session_results import prepare_result, record_terminal_failure, execution_result
    async def check():
        store = SessionStore(tmp_path / 'gateway', GatewayConfig())
        runner = object.__new__(GatewayRunner)
        runner.session_store = store
        runner._session_db = None  # non-persisting core fixture: gateway owns this write
        async def noop(*args, **kwargs):
            return None
        async def forbidden_reset(*args, **kwargs):
            pytest.fail('recoverable timeout must not rotate session')
        runner._refresh_agent_cache_message_count = noop
        runner._hmwa_rotate_exhausted_session = forbidden_reset
        source = SessionSource(platform=Platform.TELEGRAM, chat_id='offline-timeout', user_id='owner')
        entry = store.get_or_create_session(source)
        sid = entry.session_id
        event = MessageEvent(text='accepted human input', source=source, message_id='accepted-id')
        prepared = runner._PreparedTurn(result['messages'][:-1], '', 'accepted human input', None, None, None)
        captured = {}
        token = execution_result.set(captured)
        try:
            assert record_terminal_failure(result) is result
            outcome, compact = prepare_result({'payload':{'text':event.text}}, '', 'completed',
                                               {'result':result, 'usage':{}})
        finally:
            execution_result.reset(token)
        assert captured['terminal_result']['failure_reason'] == 'context_compression_timeout'
        assert outcome == 'failed'
        assert compact['result']['failure_reason'] == 'context_compression_timeout'
        assert compact['result']['failure_retryable']
        flags = runner._hmwa_classify_turn_failure(result, prepared.history, entry)
        assert flags == (True, False, False)
        _, retained_entry = await runner._hmwa_compression_exhaustion_reset(
            result, result['final_response'], entry, entry.session_key, source)
        assert retained_entry.session_id == sid
        await runner._hmwa_persist_turn_transcript(
            event=event, source=source, session_entry=entry, session_key=entry.session_key,
            agent_result=result, agent_messages=result['messages'], prepared=prepared,
            response=result['final_response'], agent_failed_early=flags[0],
            hidden_reasoning_incomplete=flags[1], is_context_overflow_failure=flags[2])
        rows = transcript_rows(store._persistence_for_session_id(sid), sid)
        assert any(m['role'] == 'user' and m['content'] == 'accepted human input' for m in rows)
        assert store.get_or_create_session(source).session_id == sid
        store.close_all_db_handles()
    asyncio.run(check())


def test_turn_start_timeout_retains_accepted_input_in_sqlite(monkeypatch, tmp_path):
    from agent import conversation_compression as cc
    from agent.compression_facade import CompressionFacadeMixin
    from tests.agent.test_context_recovery_core import offline_agent
    from hermes_cli import config
    from tests.fixtures.storage_seed import seed_session
    monkeypatch.setattr(config, 'load_config', lambda: {'compression':{
        'context_timeout_seconds':.15, 'context_total_ceiling_seconds':.3}})
    agent, clients = offline_agent(monkeypatch, lambda request: pytest.fail('known unfit request must not dispatch'))
    agent._compress_context = CompressionFacadeMixin._compress_context.__get__(agent)
    agent._persist_session = type(agent)._persist_session.__get__(agent)
    agent.compression_enabled = True
    agent.codex_responses_native_compaction = False
    compressor = agent.context_compressor
    compressor.protect_first_n = compressor.protect_last_n = 0
    compressor.threshold_tokens = compressor._resolved_context_length = 1
    monkeypatch.setattr(compressor, 'should_defer_preflight_to_real_usage', lambda *a: False)
    db = storage_handle(tmp_path)
    agent._session_db = agent.persistence = db
    agent.session_id = 'preflight-timeout-offline'
    seed_session(db, agent.session_id, source='cli', model=agent.model)
    original = [{'role':'user','content':'previous ask'},{'role':'assistant','content':'previous answer'}]
    attempts = []
    def timed_out(messages, system, **kwargs):
        attempts.append('summary')
        cc.reset_context_compression_timeout_outcome(agent)
        cc.mark_context_compression_timed_out(agent)
        compressor.record_timeout_failure('offline bounded timeout')
        return messages, system
    monkeypatch.setattr(agent, '_compress_context', timed_out)
    first = agent.run_conversation('accepted human input', conversation_history=original)
    assert first['failure_reason'] == 'context_compression_timeout'
    assert first['failure_retryable']
    assert not first.get('compression_exhausted')
    assert any(m.get('content') == 'accepted human input' for m in first['messages'])
    assert any(m['content'] == 'accepted human input' for m in transcript_rows(db, agent.session_id))
    assert first['messages'][first['current_turn_user_idx']]['content'] == 'accepted human input'
    # A later turn still cannot fit. Cooling down must NOT send that unfit payload
    # nor start another summary; retain the next accepted ask too.
    second = agent.run_conversation('next accepted ask', conversation_history=first['messages'])
    assert second['failure_retryable']
    assert not second.get('compression_exhausted')
    assert any(m['content'] == 'next accepted ask' for m in transcript_rows(db, agent.session_id))
    assert clients == []
    assert attempts == ['summary']
    agent.close()


def test_midturn_timeout_is_retryable_not_permanent_exhaustion(monkeypatch):
    from agent import conversation_compression as cc
    from agent.turn_context_compaction import CompactionOutcome
    from tests.agent.test_context_recovery_core import offline_agent
    agent, clients = offline_agent(monkeypatch, lambda request: pytest.fail('timeout must end turn before dispatch'))
    agent.compression_enabled = True
    agent.codex_responses_native_compaction = False
    compressor = agent.context_compressor
    compressor.protect_first_n = compressor.protect_last_n = 0
    compressor.threshold_tokens = compressor._resolved_context_length = 1
    monkeypatch.setattr(compressor, 'should_defer_preflight_to_real_usage', lambda *a: False)
    def skip_turn_start(agent, **kwargs):
        return CompactionOutcome(messages=kwargs['messages'], active_system_prompt=kwargs['active_system_prompt'],
            conversation_history=kwargs['conversation_history'], current_turn_user_idx=kwargs['current_turn_user_idx'])
    monkeypatch.setattr('agent.turn_context_compaction.run_turn_start_compaction', skip_turn_start)
    def timeout(messages, system, **kwargs):
        cc.mark_context_compression_timed_out(agent)
        return messages, system
    monkeypatch.setattr(agent, '_compress_context', timeout)
    result = agent.run_conversation('accepted during turn', conversation_history=[
        {'role':'user','content':'old'}, {'role':'assistant','content':'old answer'}])
    assert result['failure_reason'] == 'context_compression_timeout'
    assert result['failure_retryable']
    assert not result.get('compression_exhausted')
    assert any(m.get('content') == 'accepted during turn' for m in result['messages'])
    assert clients == []
    agent.close()


@pytest.mark.parametrize('native,expired,changed', [
    (True, True, False), (False, True, False),
    (True, False, False), (True, True, True),
])
def test_settled_worker_deadline_marks_timeout_without_enabling_native_fallback(monkeypatch, native, expired, changed):
    """Force worker-first deadline ordering; do not depend on thread scheduling."""
    from agent import conversation_compression as cc

    messages = [{'role': 'user', 'content': 'original'}]
    fence = cc.CompressionCommitFence()
    if native:
        fence.limit_precommit_deadline(60)
    callbacks, fallback_calls = [], []

    def settled(future, active_fence, **kwargs):
        result = future.result(timeout=2)
        if expired:
            active_fence.set_precommit_deadline_monotonic(time.monotonic() - 1)
        return True, result

    def fallback(**kwargs):
        fallback_calls.append(1)
        return None

    monkeypatch.setattr(cc, '_await_worker_within_budget', settled)
    monkeypatch.setattr(cc, '_retry_compression_on_fallback_chain', fallback)
    output = cc.run_compress_context_with_progress_timeout(
        worker=lambda f: ([{'role': 'user', 'content': 'committed summary'}] if changed else messages, 'system'),
        messages=messages, system_prompt_fallback='system',
        idle_timeout_seconds=1, total_ceiling_seconds=60, fence=fence,
        on_timeout=lambda *args: callbacks.append('timeout'),
        on_timeout_cause=lambda total, progress: callbacks.append(('cause', total)),
    )
    timed_out = expired and not changed
    assert callbacks == ([('cause', True), 'timeout'] if timed_out else [])
    assert fallback_calls == ([1] if timed_out and not native else [])
    assert (output[0] is messages) == (not changed)
