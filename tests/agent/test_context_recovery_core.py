"""Offline regressions for bounded, non-destructive context recovery."""
import httpx
import pytest

from agent.turn_retry_state import TurnRetryState
from openai import BadRequestError
from agent.error_classifier import classify_api_error

OFFICIAL = 'https://chatgpt.com/backend-api/codex'


def opaque_error():
    response = httpx.Response(400, request=httpx.Request('POST', OFFICIAL + '/responses'),
                              json={'detail': 'Bad Request'})
    return BadRequestError('Error code: 400 - {"detail":"Bad Request"}',
                           response=response, body={'detail': 'Bad Request'})


@pytest.mark.parametrize('tokens', [100, 205306, 609318])
def test_official_opaque400_is_unknown_not_overflow(tokens):
    verdict = classify_api_error(opaque_error(), provider='openai-codex',
                                base_url=OFFICIAL, approx_tokens=tokens,
                                num_messages=208, context_length=300000)
    assert verdict.reason.value == 'opaque_request_rejection'
    assert not verdict.should_compress
    assert not verdict.should_fallback
    assert not verdict.should_rotate_credential
    assert not verdict.retryable  # only the explicit one-shot transport recovery may retry


@pytest.fixture(autouse=True)
def offline_catalog(monkeypatch):
    """Keep unrelated plugin discovery and catalog refresh out of synthetic SDK turns."""
    monkeypatch.setenv("HERMES_SAFE_MODE", "1")
    monkeypatch.setattr("agent.model_metadata.fetch_model_metadata", lambda *args, **kwargs: {})


def offline_agent(monkeypatch, handler):
    """Real request lifecycle/SDK with a synthetic HTTP transport only."""
    from tests.agent.test_run_agent_codex_responses import _build_agent
    from openai import OpenAI
    agent = _build_agent(monkeypatch)
    agent.provider = 'openai-codex'
    agent._cached_system_prompt = 'system'
    agent.compression_enabled = False
    agent.save_trajectories = False
    clients = []
    def create(kwargs, **unused):
        client = OpenAI(**{**kwargs, 'http_client': httpx.Client(transport=httpx.MockTransport(handler))})
        clients.append(client)
        return client
    monkeypatch.setattr(agent, '_create_openai_client', create)
    monkeypatch.setattr(agent, '_compress_context', lambda *a, **k: pytest.fail('opaque400 must not compress'))
    monkeypatch.setattr('tools.calls.handle_function_call', lambda *a, **k: pytest.fail('completed tools must not rerun'))
    return agent, clients


def response_body():
    return {'id':'resp_offline', 'object':'response', 'created_at':0, 'status':'completed',
            'model':'gpt-5-codex', 'output':[{'id':'msg_offline', 'type':'message',
            'status':'completed', 'role':'assistant',
            'content':[{'type':'output_text', 'text':'Recovered offline.', 'annotations':[]}]}],
            'usage':{'input_tokens':20, 'output_tokens':3, 'total_tokens':23}}


@pytest.mark.parametrize('streaming', [False, True])
@pytest.mark.parametrize('repeated', [False, True])
def test_opaque400_one_fresh_request_retry_without_tool_replay(monkeypatch, streaming, repeated):
    import json
    from copy import deepcopy
    seen = []
    def handler(request):
        seen.append(json.loads(request.content))
        if len(seen) == 1 or repeated:
            return httpx.Response(400, json={'detail':'Bad Request'})
        if seen[-1].get('stream'):
            events = [{'type':'response.output_item.done','item':response_body()['output'][0]},
                      {'type':'response.completed','response':response_body()}]
            return httpx.Response(200, headers={'content-type':'text/event-stream'},
                                  text=''.join('data: '+json.dumps(e)+'\n\n' for e in events))
        return httpx.Response(200, json=response_body())
    agent, clients = offline_agent(monkeypatch, handler)
    agent._disable_streaming = not streaming
    history = [{'role':'user', 'content':'previous task'},
               {'role':'assistant', 'content':None, 'tool_calls':[{'id':'done_call', 'type':'function',
                  'function':{'name':'terminal','arguments':'{}'}}]},
               {'role':'tool', 'tool_call_id':'done_call', 'content':'completed once'},
               {'role':'assistant','content':'previous result'}]
    before = deepcopy(history)
    result = agent.run_conversation('continue accepted input', conversation_history=history)
    assert len(seen) == 2
    assert seen[0] == seen[1]
    assert len({id(c) for c in clients}) == 2  # two request-scoped clients
    assert all(c.max_retries == 0 for c in clients)
    assert history == before
    assert any(m.get('content') == 'continue accepted input' for m in result['messages'])
    assert not result.get('compression_exhausted')
    if repeated:
        assert result['failed']
        assert result['failure_reason'] == 'opaque_request_rejection'
    else:
        assert result['final_response'] == 'Recovered offline.'
    agent.close()


@pytest.mark.parametrize('reason,exhausted,expected', [
    ('opaque_request_rejection', False, False), ('format_error', False, False),
    ('auth', False, False), ('context_compression_timeout', True, False),
    ('context_overflow', False, True), ('payload_too_large', False, True),
])
def test_gateway_typed_verdict_beats_text_and_legacy_exhaustion(reason, exhausted, expected):
    from gateway.run_turn_context_overflow import is_context_overflow_failure_result
    result = {'failed':True, 'error':'HTTP 400: context length exceeded',
              'failure_reason':reason, 'compression_exhausted':exhausted}
    assert is_context_overflow_failure_result(result, 208) is expected


def test_gateway_untyped_bare400_is_not_overflow():
    from gateway.run_turn_context_overflow import is_context_overflow_failure_result
    assert not is_context_overflow_failure_result({'failed':True, 'error':'HTTP 400 Bad Request'}, 208)


def recovery_state(agent, messages):
    from agent.turn_overflow import _Recovery
    return _Recovery(agent=agent, messages=messages, api_messages=[{'role':'system','content':'system'}]+messages,
                     system_message='system', active_system_prompt='system', conversation_history=list(messages),
                     approx_tokens=600000, compression_attempts=1, api_call_count=1,
                     max_compression_attempts=3, effective_task_id='offline')


def test_recovery_uses_native_projected_pressure():
    from tests.agent.test_native_preflight_estimate import _codex_agent, _history_with_checkpoint
    from agent.turn_context import _preflight_request_tokens
    from agent.model_metadata import estimate_request_tokens_rough
    messages = _history_with_checkpoint()
    agent = _codex_agent()
    state = recovery_state(agent, messages)
    expected = _preflight_request_tokens(agent, messages, 'system')
    assert estimate_request_tokens_rough(messages) > expected * 2
    assert state.request_tokens() == expected


def test_recovery_uses_usage_anchor():
    from tests.agent.test_native_preflight_estimate import _codex_agent, _history_with_checkpoint
    from agent.usage_anchor import capture_usage_anchor
    from agent.turn_context import _preflight_request_tokens
    messages = _history_with_checkpoint()
    agent = _codex_agent(_usage_anchor=capture_usage_anchor(205306, 10, messages))
    assert recovery_state(agent, messages).request_tokens() == _preflight_request_tokens(agent, messages, 'system')


def test_recovery_progress_scores_checkpoint_not_archive(monkeypatch):
    from copy import deepcopy
    from tests.agent.test_native_preflight_estimate import _codex_agent, _history_with_checkpoint
    from agent.turn_context import _preflight_request_tokens
    new_messages = _history_with_checkpoint()
    old_messages = deepcopy(new_messages)
    del old_messages[-2]['codex_reasoning_items']
    agent = _codex_agent()
    agent._interrupt_requested = False
    agent._buffer_diagnostic_status = lambda *a: None
    agent._compress_context = lambda *a, **k: (new_messages, 'system')
    state = recovery_state(agent, old_messages)
    before = _preflight_request_tokens(agent, old_messages, 'system')
    verdict, shrank, tokens = state.compress_scored_by_tokens(before, TurnRetryState())
    assert verdict is None
    assert shrank  # archive text and row count did not change; actual request did
    assert tokens == _preflight_request_tokens(agent, new_messages, 'system')


def test_discarding_checkpoint_replaced_archive_is_not_request_progress(monkeypatch):
    from tests.agent.test_native_preflight_estimate import _codex_agent, _history_with_checkpoint
    messages = _history_with_checkpoint()
    reduced_archive = [m for m in messages[:-2] if m['role'] == 'user'] + messages[-2:]
    agent = _codex_agent()
    agent._interrupt_requested = False
    agent._buffer_diagnostic_status = lambda *a: None
    agent._compress_context = lambda *a, **k: (reduced_archive, 'system')
    state = recovery_state(agent, messages)
    before = state.request_tokens()
    _, shrank, after = state.compress_scored_by_tokens(before, TurnRetryState())
    assert before == after
    assert not shrank


def test_classifier_uses_admission_pressure_not_archive(monkeypatch):
    import agent.turn_api_error as errors
    from agent.turn_context import _preflight_request_tokens
    from tests.agent.test_native_preflight_estimate import _history_with_checkpoint
    seen = []
    real = errors.classify_api_error
    def classify(error, **kwargs):
        seen.append(kwargs['approx_tokens'])
        return real(error, **kwargs)
    monkeypatch.setattr(errors, 'classify_api_error', classify)
    def handler(request):
        return httpx.Response(400, json={'error':{'message':'Unsupported parameter: invalid_field'}})
    agent, clients = offline_agent(monkeypatch, handler)
    history = _history_with_checkpoint()
    agent.model = 'gpt-5.6'
    agent.compression_enabled = True
    agent.codex_responses_native_compaction = True
    result = agent.run_conversation('new accepted input', conversation_history=history)
    messages = result['messages']
    assert seen == [_preflight_request_tokens(agent, messages, 'system')]
    agent.close()


@pytest.mark.parametrize('provider,url', [
    ('openai', OFFICIAL), ('openai-codex', 'https://proxy.invalid/backend-api/codex'),
    ('openai-codex', 'https://chatgpt.com.evil.invalid/backend-api/codex'),
    ('openai-codex', 'http://chatgpt.com/backend-api/codex'),
])
def test_opaque_retry_matcher_does_not_expand_to_other_routes(provider, url):
    assert classify_api_error(opaque_error(), provider=provider, base_url=url).reason.value != 'opaque_request_rejection'


@pytest.mark.parametrize('body,expected', [
    ({'error':{'code':'unsupported_parameter','message':'Unsupported parameter: invalid_field'}}, 'format_error'),
    ({'error':{'code':'context_length_exceeded','message':'maximum context length exceeded'}}, 'context_overflow'),
    ({'error':{'code':'invalid_encrypted_content','message':'invalid encrypted content'}}, 'invalid_encrypted_content'),
])
def test_explicit400_rules_remain_authoritative(body, expected):
    error = opaque_error()
    error.body = body
    assert classify_api_error(error, provider='openai-codex', base_url=OFFICIAL,
                              approx_tokens=609318, context_length=300000).reason.value == expected


def test_opaque400_interrupt_does_not_retry(monkeypatch):
    seen = []
    def handler(request):
        seen.append(request)
        agent._interrupt_requested = True
        return httpx.Response(400, json={'detail':'Bad Request'})
    agent, clients = offline_agent(monkeypatch, handler)
    result = agent.run_conversation('accepted before cancellation')
    assert len(seen) == 1
    assert result.get('interrupted')
    assert not result.get('compression_exhausted')
    agent.close()


def test_persisted_native_checkpoint_recovery_pressure_in_fresh_process(tmp_path):
    import json
    import subprocess
    import sys
    from persistence_assembly import open_persistence, profile_scope
    from tests.agent.test_native_preflight_estimate import _history_with_checkpoint
    from tests.fixtures.storage_seed import seed_messages, seed_session
    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, 'restored', source='cli', model='gpt-5.6')
    seed_messages(db, 'restored', *_history_with_checkpoint())
    db.close()
    code = '''import json, sys
from persistence_assembly import open_persistence, profile_scope
from tests.agent.test_native_preflight_estimate import _codex_agent
from tests.agent.test_context_recovery_core import recovery_state
from agent.turn_context import _preflight_request_tokens
from agent.model_metadata import estimate_request_tokens_rough
from agent.codex_responses_adapter import estimate_native_responses_preflight_tokens, native_replay_route, native_responses_replay_items
from pathlib import Path
from tests.fixtures.storage_read import conversation
db = open_persistence(profile_scope(home=Path(sys.argv[1])))
messages = conversation(db, 'restored')
agent = _codex_agent()
wire = native_responses_replay_items(native_replay_route(agent), messages)
print(json.dumps({'checkpoint_count':sum(item.get('type') == 'compaction' for item in wire),
                  'old_tool_output_count':sum(item.get('type') == 'function_call_output' for item in wire),
                  'recovery':recovery_state(agent, messages).request_tokens(),
                  'admission':_preflight_request_tokens(agent, messages, 'system'),
                  'native':estimate_native_responses_preflight_tokens(agent,messages,system_prompt='system'),
                  'archive':estimate_request_tokens_rough(messages)}))
db.close()
'''
    child = subprocess.run([sys.executable, '-B', '-c', code, str(tmp_path)], text=True, capture_output=True)
    assert child.returncode == 0, child.stderr
    measured = json.loads(child.stdout.strip().splitlines()[-1])
    assert measured['checkpoint_count'] == 1
    assert measured['old_tool_output_count'] == 0
    assert measured['recovery'] == measured['admission'] == measured['native']
    assert measured['archive'] > measured['recovery'] * 2
