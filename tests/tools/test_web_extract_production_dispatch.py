"""Stable extraction contracts through the actual public tool, not the retired dispatcher."""
import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tools import web_result_cache as cache
from tools import web_tools as wt
from tools import web_tools_extract as wte

URL = 'https://example.com/start'


@pytest.mark.asyncio
@pytest.mark.parametrize('secondary_configured', [False, True])
async def test_slow_keyless_rescue_is_off_loop_and_bounded(dispatch, monkeypatch, secondary_configured):
    import time
    release = threading.Event()
    secondary = SimpleNamespace(name='secondary', extract=AsyncMock(return_value=[
        {'url': URL, 'error': 'secondary outage'},
    ]))
    monkeypatch.setattr(wt, '_get_secondary_provider', lambda *args: secondary if secondary_configured else None)
    monkeypatch.setattr(wte, '_rescue_eligible', lambda p: True)
    def slow_rescue(provider_name, urls):
        release.wait(.6)
        return [{'url': URL, 'content': 'late rescue'}]
    monkeypatch.setattr('plugins.web.keyless_mcp.extract_with_failover', slow_rescue)
    primary = SimpleNamespace(name='primary', extract=AsyncMock(return_value=[
        {'url': URL, 'error': 'primary outage'},
    ]))
    observed = []
    async def observer():
        await asyncio.sleep(.005)
        observed.append(time.monotonic() - started)
    started = time.monotonic()
    observer_task = asyncio.create_task(observer())
    try:
        result = await dispatch.run(primary)
        elapsed = time.monotonic() - started
    finally:
        release.set()
        await observer_task
    assert observed and observed[0] < .3, 'sync rescue must not pin the event loop'
    assert elapsed < .3, 'positive web.extract_timeout must also bound keyless rescue'
    assert 'timed out' in result['results'][0]['error'].lower()
    assert result['results'][0]['url'] == URL
    dispatch.put.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('timeout', [0, -1])
async def test_keyless_rescue_respects_explicit_timeout_disable(dispatch, monkeypatch, timeout):
    import time
    dispatch.config['extract_timeout'] = timeout
    monkeypatch.setattr(wte, '_rescue_eligible', lambda p: True)
    def rescue(provider_name, urls):
        time.sleep(.04)
        return [{'url': URL, 'content': 'slow rescue retained'}]
    monkeypatch.setattr('plugins.web.keyless_mcp.extract_with_failover', rescue)
    primary = SimpleNamespace(name='primary', extract=AsyncMock(return_value=[{'url': URL, 'error': 'outage'}]))
    result = await dispatch.run(primary)
    assert result['results'][0]['content'] == 'slow rescue retained'
    dispatch.put.assert_not_called()


@pytest.fixture
def dispatch(monkeypatch):
    config = {'extract_timeout': 0.02, 'keyless_fallback': False, 'keyless_rescue': False}
    monkeypatch.setattr(wt, '_load_web_config', lambda: config)
    monkeypatch.setattr(wt, '_get_extract_backend', lambda: 'primary')
    monkeypatch.setattr(wt, '_ensure_web_plugins_loaded', lambda: None)
    monkeypatch.setattr(wt, 'async_is_safe_url', AsyncMock(return_value=True))
    monkeypatch.setattr('utils.url_safety.async_is_safe_url', AsyncMock(return_value=True))
    monkeypatch.setattr(wt, '_get_secondary_provider', lambda *args: None)
    monkeypatch.setattr(wte, '_rescue_eligible', lambda p: False)
    monkeypatch.setattr('tools.website_policy.check_website_access', lambda u: None)
    real_get, real_put = cache.extract_cache_get, cache.extract_cache_put
    monkeypatch.setattr(cache, 'extract_cache_get', lambda *a, **kw: None)
    put = Mock()
    monkeypatch.setattr(cache, 'extract_cache_put', put)
    monkeypatch.setattr(wt._debug, 'log_call', lambda *a, **kw: None)
    monkeypatch.setattr(wt._debug, 'save', lambda: None)

    async def run(provider, urls=None):
        monkeypatch.setattr(wt, '_resolve_extract_provider', lambda b: (provider, None))
        response = await asyncio.wait_for(wt.web_extract_tool(urls or [URL]), timeout=0.5)
        return json.loads(response)

    return SimpleNamespace(run=run, config=config, put=put, real_get=real_get, real_put=real_put)


@pytest.mark.asyncio
@pytest.mark.parametrize('sync', [False, True], ids=['async', 'sync-thread'])
async def test_public_tool_returns_per_url_timeout_without_rescue(dispatch, sync):
    release = threading.Event()

    async def hang(urls, format=None):
        await asyncio.sleep(10)

    def sync_hang(urls, format=None):
        release.wait(2)

    provider = SimpleNamespace(name='primary', extract=sync_hang if sync else hang)
    try:
        result = await dispatch.run(provider)
    finally:
        release.set()
    row = result['results'][0]
    assert row['url'] == URL
    assert 'timed out' in row['error'].lower()
    assert 'primary' in row['error']
    dispatch.put.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('sync', [False, True], ids=['async', 'sync-thread'])
async def test_primary_timeout_reaches_configured_secondary(dispatch, monkeypatch, sync):
    release = threading.Event()

    async def hang(urls, format=None):
        await asyncio.sleep(10)

    def sync_hang(urls, format=None):
        release.wait(2)

    secondary = SimpleNamespace(name='secondary', extract=AsyncMock(return_value=[
        {'url': URL, 'content': 'secondary content'},
    ]))
    monkeypatch.setattr(wt, '_get_secondary_provider', lambda *args: secondary)
    try:
        result = await dispatch.run(SimpleNamespace(name='primary', extract=sync_hang if sync else hang))
    finally:
        release.set()
    row = result['results'][0]
    assert row['content'] == 'secondary content'
    metadata = secondary.extract.return_value[0]['metadata']
    assert metadata['served_by'] == 'secondary'
    assert 'timed out' in metadata['backend_error']
    secondary.extract.assert_awaited_once_with([URL], format=None)
    dispatch.put.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('sync', [False, True], ids=['async', 'sync-thread'])
async def test_secondary_timeout_reaches_keyless_rescue(dispatch, monkeypatch, sync):
    release = threading.Event()

    async def hang(urls, format=None):
        await asyncio.sleep(10)

    def sync_hang(urls, format=None):
        release.wait(2)

    secondary = SimpleNamespace(name='secondary', extract=sync_hang if sync else hang)
    monkeypatch.setattr(wt, '_get_secondary_provider', lambda *args: secondary)
    monkeypatch.setattr(wte, '_rescue_eligible', lambda p: True)
    rescue = Mock(return_value=[{'url': URL, 'content': 'rescued'}])
    monkeypatch.setattr('plugins.web.keyless_mcp.extract_with_failover', rescue)
    primary = SimpleNamespace(name='primary', extract=AsyncMock(return_value=[
        {'url': URL, 'error': 'primary outage'},
    ]))
    try:
        result = await dispatch.run(primary)
    finally:
        release.set()
    assert result['results'][0]['content'] == 'rescued'
    rescue.assert_called_once_with('primary', [URL])
    dispatch.put.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('timeout', [0, -1])
async def test_public_tool_can_disable_provider_timeout(dispatch, timeout):
    dispatch.config['extract_timeout'] = timeout

    async def slower_than_cap(urls, format=None):
        await asyncio.sleep(0.04)
        return [{'url': URL, 'content': 'ok'}]

    result = await dispatch.run(SimpleNamespace(name='primary', extract=slower_than_cap))
    assert result['results'][0]['content'] == 'ok'


DENIED = 'https://denied.example/final'


@pytest.fixture
def redirect_chain(dispatch, monkeypatch):
    dispatch.config['extract_timeout'] = 0
    policy = {'host': 'denied.example', 'rule': 'denied.example', 'source': 'config',
              'message': 'Blocked by website policy after redirect'}
    monkeypatch.setattr('tools.website_policy.check_website_access', lambda u: policy if u == DENIED else None)
    monkeypatch.setattr(wte, '_rescue_eligible', lambda p: True)

    def outage(urls, format=None):
        return [{'url': u, 'error': 'backend outage'} for u in urls]

    primary = SimpleNamespace(name='primary', extract=AsyncMock(side_effect=outage))
    secondary = SimpleNamespace(name='secondary', extract=AsyncMock(side_effect=outage))
    rescue = Mock(side_effect=lambda name, urls: [{'url': u, 'content': 'rescued'} for u in urls])
    monkeypatch.setattr(wt, '_get_secondary_provider', lambda *a: secondary)
    monkeypatch.setattr('plugins.web.keyless_mcp.extract_with_failover', rescue)
    return primary, secondary, rescue


@pytest.mark.asyncio
@pytest.mark.parametrize('lane', ['primary', 'secondary', 'rescue'])
@pytest.mark.parametrize('vendor_source', [True, False], ids=['final-as-source', 'missing-metadata'])
async def test_public_final_only_refusal_is_terminal(dispatch, redirect_chain, lane, vendor_source):
    primary, secondary, rescue = redirect_chain
    page = {'url': DENIED, 'content': 'never serve', 'raw_content': 'never serve'}
    if vendor_source:
        page['metadata'] = {'sourceURL': DENIED}
    report = {'primary': primary.extract, 'secondary': secondary.extract, 'rescue': rescue}[lane]
    report.side_effect = None
    report.return_value = [page]

    result = await dispatch.run(primary)
    primary.extract.assert_awaited_once_with([URL], format=None)
    if lane == 'primary':
        secondary.extract.assert_not_called()
    else:
        secondary.extract.assert_awaited_once_with([URL], format=None)
    if lane == 'rescue':
        rescue.assert_called_once_with('primary', [URL])
    else:
        rescue.assert_not_called()
    row, = result['results']
    assert row['blocked_by_policy']['host'] == 'denied.example'
    assert 'Blocked by website policy' in row['error']
    assert not row['content'] and 'never serve' not in str(result)
    dispatch.put.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('lane', ['primary', 'secondary'])
@pytest.mark.parametrize('exact', [False, True], ids=['ambiguous', 'exact-source'])
async def test_mixed_redirect_refusal_retries_only_proven_unrelated_failure(
    dispatch, redirect_chain, lane, exact,
):
    primary, secondary, rescue = redirect_chain
    other = URL + '/'
    urls = [URL, other, URL]
    # A malformed sibling must neither abort the gate nor mask the later denial.
    rows = [None, {'url': ['invalid']}, {'url': other, 'error': 'ordinary outage'},
            {'url': URL, 'error': 'duplicate outage'},
            {'url': DENIED, 'content': 'never serve', 'metadata': {'sourceURL': URL if exact else DENIED}}]
    report = primary.extract if lane == 'primary' else secondary.extract
    report.side_effect = None
    report.return_value = rows
    result = await dispatch.run(primary, urls)
    primary.extract.assert_awaited_once_with(urls, format=None)
    if lane == 'secondary':
        secondary.extract.assert_awaited_once_with(urls, format=None)
    elif exact:
        secondary.extract.assert_awaited_once_with([other], format=None)
    else:
        secondary.extract.assert_not_called()
    first, second, third = result['results']
    assert first['blocked_by_policy'] and third['blocked_by_policy']
    assert not first['content'] and not third['content']
    assert second['url'] == other
    if exact:
        rescue.assert_called_once_with('primary', [other])
        assert second['content'] == 'rescued'
    else:
        rescue.assert_not_called()
        assert second['blocked_by_policy'] and not second['content']
    dispatch.put.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('source', [URL, DENIED])
async def test_excess_redirect_denial_beats_conflicting_cacheable_row(dispatch, redirect_chain, source):
    primary, secondary, rescue = redirect_chain
    primary.extract.side_effect = None
    primary.extract.return_value = [
        {'url': URL, 'content': 'conflicting page'},
        {'url': DENIED, 'content': 'never serve', 'metadata': {'sourceURL': source}},
    ]
    result = await dispatch.run(primary)
    row, = result['results']
    assert row['blocked_by_policy'] and not row['content']
    secondary.extract.assert_not_called()
    rescue.assert_not_called()
    dispatch.put.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('safety', ['private', 'policy-error'])
async def test_unmapped_redirect_safety_failure_survives_final_merge(dispatch, redirect_chain, monkeypatch, safety):
    primary, secondary, rescue = redirect_chain
    primary.extract.side_effect = None
    primary.extract.return_value = [{'url': DENIED, 'content': 'never serve'}]

    def check(url):
        if url == DENIED and safety == 'policy-error':
            raise RuntimeError('policy unreadable')

    monkeypatch.setattr('tools.website_policy.check_website_access', check)
    monkeypatch.setattr('utils.url_safety.async_is_safe_url', AsyncMock(return_value=False))
    result = await dispatch.run(primary, [None, URL])
    invalid, row = result['results']
    assert invalid['error'] and not row['content']
    expected = 'private or internal' if safety == 'private' else 'policy check failed'
    assert expected in row['error']
    secondary.extract.assert_not_called()
    rescue.assert_not_called()
    dispatch.put.assert_not_called()


@pytest.mark.asyncio
async def test_redirected_primary_is_served_and_cached_under_requested_url(dispatch):
    target = 'https://example.com/end'
    row = {'url': target, 'content': 'redirect content', 'title': 'Redirect',
           'metadata': {'sourceURL': URL}}
    result = await dispatch.run(SimpleNamespace(name='primary', extract=AsyncMock(return_value=[row])))
    assert result['results'][0]['content'] == 'redirect content'
    assert result['results'][0]['url'] == target
    dispatch.put.assert_called_once_with(URL, 'redirect content', 'Redirect', format=None, provider='primary')


@pytest.mark.asyncio
async def test_redirect_cache_readback_never_poisons_target_key(dispatch, monkeypatch, tmp_path):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(cache, 'extract_cache_get', dispatch.real_get)
    monkeypatch.setattr(cache, 'extract_cache_put', dispatch.real_put)
    target = 'https://example.com/end'
    provider = SimpleNamespace(name='primary', extract=AsyncMock(return_value=[
        {'url': target, 'content': 'redirect content', 'metadata': {'sourceURL': URL}},
    ]))
    first = await dispatch.run(provider)
    second = await dispatch.run(provider)
    assert first['results'][0]['content'] == second['results'][0]['content'] == 'redirect content'
    provider.extract.assert_awaited_once_with([URL], format=None)
    assert dispatch.real_get(URL, format=None, provider='primary')['content'] == 'redirect content'
    assert dispatch.real_get(target, format=None, provider='primary') is None


@pytest.mark.asyncio
async def test_redirect_source_wins_over_target_with_duplicate_and_out_of_order_rows(dispatch):
    other = 'https://example.com/other'
    rows = [
        {'url': URL, 'content': 'other content', 'metadata': {'sourceURL': other}},
        {'url': other, 'content': 'first content', 'metadata': {'sourceURL': URL}},
        {'url': other, 'content': 'second content', 'metadata': {'sourceURL': URL}},
    ]
    provider = SimpleNamespace(name='primary', extract=AsyncMock(return_value=rows))
    result = await dispatch.run(provider, [URL, other, URL])
    assert [r['content'] for r in result['results']] == ['first content', 'other content', 'second content']
    assert [(c.args[0], c.args[1]) for c in dispatch.put.call_args_list] == [
        (other, 'other content'), (URL, 'first content'), (URL, 'second content'),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize('metadata', [{}, {'sourceURL': 'https://unknown.example/'}, {'sourceURL': []}, []])
async def test_unassociated_redirect_rows_are_not_positional_or_cached(dispatch, metadata):
    row = {'url': 'https://example.com/unrequested', 'content': 'wrong page', 'metadata': metadata}
    result = await dispatch.run(SimpleNamespace(name='primary', extract=AsyncMock(return_value=[row])))
    assert result['results'][0]['url'] == URL
    assert result['results'][0]['error']
    assert not result['results'][0]['content']
    dispatch.put.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('lane', ['secondary', 'rescue'])
async def test_redirect_fallback_and_rescue_stay_one_shot_uncached(dispatch, monkeypatch, lane):
    redirected = {'url': 'https://example.com/end', 'content': 'fallback content', 'metadata': {'sourceURL': URL}}
    if lane == 'secondary':
        secondary = SimpleNamespace(name='secondary', extract=AsyncMock(return_value=[redirected]))
        monkeypatch.setattr(wt, '_get_secondary_provider', lambda *a: secondary)
    else:
        monkeypatch.setattr(wte, '_rescue_eligible', lambda p: True)
        monkeypatch.setattr('plugins.web.keyless_mcp.extract_with_failover', lambda *a: [redirected])
    primary = SimpleNamespace(name='primary', extract=AsyncMock(return_value=[{'url': URL, 'error': 'outage'}]))
    result = await dispatch.run(primary)
    assert result['results'][0]['content'] == 'fallback content'
    dispatch.put.assert_not_called()


@pytest.mark.asyncio
async def test_redirect_source_cannot_replace_an_ineligible_policy_occurrence(dispatch, monkeypatch):
    blocked = 'https://example.com/blocked'
    primary = SimpleNamespace(name='primary', extract=AsyncMock(return_value=[
        {'url': blocked, 'error': 'website policy denied', 'blocked_by_policy': True},
        {'url': URL, 'error': 'outage'},
    ]))
    secondary = SimpleNamespace(name='secondary', extract=AsyncMock(return_value=[
        # The target is retried, but the claimed source is policy-blocked.
        {'url': URL, 'content': 'must not replace either', 'metadata': {'sourceURL': blocked}},
    ]))
    monkeypatch.setattr(wt, '_get_secondary_provider', lambda *a: secondary)
    result = await dispatch.run(primary, [blocked, URL])
    assert result['results'][0]['error'] == 'website policy denied'
    assert result['results'][1]['error'] == 'outage'
    secondary.extract.assert_awaited_once_with([URL], format=None)
    dispatch.put.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('errors', [
    ['HTTP 404 from origin'],
    ['HTTP 429 from origin'],
    ['HTTP 410 from origin', 'backend outage'],
])
async def test_public_tool_does_not_retry_origin_answers(dispatch, monkeypatch, errors):
    urls = [URL + str(i) for i in range(len(errors))]
    secondary = SimpleNamespace(name='secondary', extract=AsyncMock(return_value=[]))
    monkeypatch.setattr(wt, '_get_secondary_provider', lambda *args: secondary)
    monkeypatch.setattr(wte, '_rescue_eligible', lambda p: True)
    rescue = Mock(return_value=[])
    monkeypatch.setattr(wt, '_rescue_extract', rescue)
    primary = SimpleNamespace(name='primary', extract=AsyncMock(return_value=[
        {'url': u, 'content': '', 'error': e} for u, e in zip(urls, errors, strict=True)
    ]))
    result = await dispatch.run(primary, urls)
    assert [r['error'] for r in result['results']] == errors
    secondary.extract.assert_not_awaited()
    rescue.assert_not_called()
    dispatch.put.assert_not_called()


@pytest.fixture
def secondary_origin_case(dispatch, monkeypatch):
    """Mock provider boundaries only; exercise the real public-tool dispatch/merge."""
    def setup(urls, rows, primary_exception, rescue_enabled):
        primary = SimpleNamespace(name='primary', extract=AsyncMock(
            side_effect=RuntimeError('primary outage') if primary_exception else None,
            return_value=[{'url': u, 'error': 'primary outage'} for u in urls],
        ))
        secondary = SimpleNamespace(name='secondary', extract=AsyncMock(return_value=rows))
        monkeypatch.setattr(wt, '_get_secondary_provider', lambda *a: secondary)
        monkeypatch.setattr(wte, '_rescue_eligible', lambda p: rescue_enabled)
        rescue = Mock(side_effect=lambda name, requested: [
            {'url': u, 'content': 'rescued backend'} for u in requested
        ])
        monkeypatch.setattr('plugins.web.keyless_mcp.extract_with_failover', rescue)
        return primary, secondary, rescue
    return setup


@pytest.mark.asyncio
@pytest.mark.parametrize('status', [403, 404, 429])
@pytest.mark.parametrize('primary_exception', [False, True], ids=['outage-row', 'exception'])
@pytest.mark.parametrize('rescue_enabled', [False, True], ids=['rescue-off', 'rescue-on'])
async def test_secondary_origin_is_terminal_and_uncached(
    dispatch, secondary_origin_case, status, primary_exception, rescue_enabled,
):
    error = f'HTTP {status} from origin: terminal answer'
    primary, secondary, rescue = secondary_origin_case(
        [URL], [{'url': URL, 'error': error}], primary_exception, rescue_enabled,
    )
    for _ in range(2):
        result = await dispatch.run(primary)
        assert 'results' in result, result
        assert result['results'][0]['error'] == error
        assert result['results'][0]['url'] == URL
        assert not result['results'][0]['content']
    assert primary.extract.await_count == secondary.extract.await_count == 2
    rescue.assert_not_called()
    dispatch.put.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('status', [403, 404, 429])
@pytest.mark.parametrize('primary_exception', [False, True], ids=['outage-row', 'exception'])
@pytest.mark.parametrize('rescue_enabled', [False, True], ids=['rescue-off', 'rescue-on'])
@pytest.mark.parametrize('other_succeeds', [False, True], ids=['origin-backend', 'origin-success'])
async def test_secondary_origin_mixed_batch_retains_whole_batch_rules(
    dispatch, secondary_origin_case, status, primary_exception, rescue_enabled, other_succeeds,
):
    other = URL + '/'
    error = f'HTTP {status} from origin: terminal answer'
    # Reordered response and near-equal URLs must not be merged positionally.
    rows = [
        {'url': other, **({'content': 'secondary success'} if other_succeeds else {'error': 'secondary outage'})},
        {'url': URL, 'error': error},
    ]
    primary, secondary, rescue = secondary_origin_case(
        [URL, other], rows, primary_exception, rescue_enabled,
    )
    result = await dispatch.run(primary, [URL, other])
    assert 'results' in result, result
    first, second = result['results']
    assert first['url'] == URL and first['error'] == error and not first['content']
    assert second['url'] == other
    if other_succeeds:
        assert second['content'] == 'secondary success'
        rescue.assert_not_called()
    elif rescue_enabled:
        assert second['content'] == 'rescued backend'
        rescue.assert_called_once_with('primary', [other])
    else:
        assert second['error'] == 'primary outage'
        rescue.assert_not_called()
    secondary.extract.assert_awaited_once_with([URL, other], format=None)
    dispatch.put.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('primary_exception', [False, True], ids=['outage-row', 'exception'])
@pytest.mark.parametrize('rescue_enabled', [False, True], ids=['rescue-off', 'rescue-on'])
async def test_secondary_origin_duplicate_occurrences_use_exact_source_url(
    dispatch, secondary_origin_case, primary_exception, rescue_enabled,
):
    other = URL + '/'
    target = 'https://example.com/final'
    error = 'HTTP 403 from origin: first duplicate answered'
    rows = [
        {'url': URL, 'error': 'HTTP 429 from origin: distinct URL answered', 'metadata': {'sourceURL': other}},
        {'url': target, 'error': error, 'metadata': {'sourceURL': URL}},
        {'url': URL, 'error': 'secondary outage'},
        {'url': URL, 'content': 'excess duplicate must be ignored'},
        {'url': URL + '?unknown', 'content': 'unknown must be ignored'},
    ]
    primary, secondary, rescue = secondary_origin_case(
        [URL, other, URL], rows, primary_exception, rescue_enabled,
    )
    result = await dispatch.run(primary, [URL, other, URL])
    assert 'results' in result, result
    first, second, third = result['results']
    assert first['url'] == target and first['error'] == error
    assert second['url'] == URL and second['error'] == 'HTTP 429 from origin: distinct URL answered'
    assert not first['content'] and not second['content']
    assert third['url'] == URL
    if rescue_enabled:
        assert third['content'] == 'rescued backend'
        rescue.assert_called_once_with('primary', [URL])
    else:
        assert third['error'] == 'primary outage'
        rescue.assert_not_called()
    secondary.extract.assert_awaited_once_with([URL, other, URL], format=None)
    dispatch.put.assert_not_called()


@pytest.mark.asyncio
async def test_secondary_origin_survives_distinct_backend_rescue_timeout(
    dispatch, secondary_origin_case, monkeypatch,
):
    other = URL + '/'
    error = 'HTTP 404 from origin: terminal answer'
    primary, _, _ = secondary_origin_case(
        [URL, other], [{'url': URL, 'error': error}, {'url': other, 'error': 'outage'}], False, True,
    )
    release = threading.Event()
    rescue_calls = []
    def slow_rescue(name, urls):
        rescue_calls.append(list(urls))
        release.wait(.6)
        return []
    monkeypatch.setattr('plugins.web.keyless_mcp.extract_with_failover', slow_rescue)
    try:
        result = await dispatch.run(primary, [URL, other])
    finally:
        release.set()
    assert rescue_calls == [[other]], 'origin occurrence must not reach rescue'
    assert result['results'][0]['error'] == error
    assert 'timed out' in result['results'][1]['error'].lower()
    dispatch.put.assert_not_called()
