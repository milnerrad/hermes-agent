"""Conservative production delivery boundary regressions."""
import inspect
from unittest.mock import Mock
from types import SimpleNamespace

from agent.lsp import deferred
from terminal_backends.local import LocalEnvironment
from tests.agent.lsp.test_write_never_waits_on_lsp import mock_workspace, _patch
from tools.builtin.files.models import ExecuteResult
from tools.builtin.files.operations import ShellFileOperations


def _local_ops(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_NATIVE_FILE_READ', '1')
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    assert ops.shell.native_read_enabled()
    return ops


def test_safe_shell_writer_even_on_local_backend(tmp_path, monkeypatch):
    ops = _local_ops(tmp_path, monkeypatch)
    ops._exec = Mock(return_value=ExecuteResult(stdout='', exit_code=0))
    ops._atomic_write(str(tmp_path / 'conservative.ts'), 'new bytes')
    assert ops._exec.called, 'write must use original safe shell transport'
    assert 'mktemp' in ops._exec.call_args.args[0]


def test_safe_probe_and_hash_stay_shell_based():
    assert '_native_io' not in inspect.getsource(ShellFileOperations._probe_write_target)
    assert '_native_io' not in inspect.getsource(ShellFileOperations._verify_written_hash)


def test_local_shell_write_preserves_target_and_verifies_bytes(tmp_path, monkeypatch):
    ops = _local_ops(tmp_path, monkeypatch)
    monkeypatch.setattr('agent.lsp.get_service', lambda: None)
    target = tmp_path / 'actual file.txt'
    target.write_bytes(b'\xef\xbb\xbfold\r\n')
    target.chmod(0o640)
    link = tmp_path / 'link.txt'
    link.symlink_to(target)
    ops.shell.run = Mock(wraps=ops.shell.run)
    result = ops.write_file(str(link), 'new\n')
    assert result.error is None and result.verified is True
    assert link.is_symlink() and target.read_bytes() == b'\xef\xbb\xbfnew\r\n'
    assert target.stat().st_mode & 0o777 == 0o640
    commands = [call.args[0] for call in ops.shell.run.call_args_list]
    assert any('mktemp' in cmd for cmd in commands)
    assert any('sha256sum' in cmd for cmd in commands)
    verified, error = ops._verify_written_hash(str(link), b'not the bytes written')
    assert verified is False and 'hash differs' in error.error
    assert ops._atomic_write(str(target / 'impossible'), 'fail').exit_code != 0
    assert target.read_bytes() == b'\xef\xbb\xbfnew\r\n'
    assert not list(tmp_path.glob('.hermes-tmp.*'))


def test_shell_writer_refuses_directory_and_directory_link_without_leaking_bytes(tmp_path, monkeypatch):
    ops = _local_ops(tmp_path, monkeypatch)
    directory = tmp_path / 'not a file'
    directory.mkdir()
    link = tmp_path / 'linked directory'
    link.symlink_to(directory, target_is_directory=True)
    for target in (directory, link):
        result = ops._atomic_write(str(target), 'must never land inside a directory')
        assert not list(directory.iterdir())
        assert result.exit_code != 0
        assert not list(tmp_path.glob('.hermes-tmp.*'))
        assert link.is_symlink() and directory.is_dir()


def test_async_write_respects_active_cooldown(mock_workspace):
    repo, _gate = mock_workspace('by_content')
    import agent.lsp
    svc = agent.lsp.get_service()
    path = repo / 'cooldown.py'
    path.write_text('x = 1\n')
    svc._degrade_diagnostics(str(path))
    value, _ = _patch(path, 'x = 1', 'x = bad', session='cooldown-new')
    assert value['success'] and path.read_text() == 'x = bad\n'
    notes = deferred.settle_for_agent(SimpleNamespace(session_id='cooldown-new'), timeout=.1)
    assert not deferred._PENDING.get('cooldown-new'), 'cooldown must not enqueue server work'
    assert 'unavailable' in (str(notes) + str(value)).lower()
    assert not svc._clients


def test_expired_pending_is_unknown_exactly_once():
    owner = 'expired-conservative'
    token = deferred.track_pending(owner, '/expired.ts', timeout=0)
    try:
        notes = deferred.settle_for_agent(SimpleNamespace(session_id=owner))
        assert 'NOT verified clean' in str(notes)
        assert deferred.settle_for_agent(SimpleNamespace(session_id=owner)) == []
    finally:
        deferred.settled(owner, token)


def test_cold_final_budget_is_fifteen_not_five(monkeypatch):
    owner = 'cold-budget-conservative'
    token = deferred.track_pending(owner, '/cold.ts', timeout=15)
    observed = []
    monkeypatch.setattr(deferred._SETTLED, 'wait_for', lambda predicate, timeout: observed.append(timeout))
    try:
        deferred.settle_for_agent(SimpleNamespace(session_id=owner))
        assert 14 < observed[0] <= 15
    finally:
        deferred.settled(owner, token)


def test_cap_still_discloses_without_model_continuation(monkeypatch):
    from agent.turn_stop_gates import apply_stop_gates
    agent = SimpleNamespace(session_id='cap-conservative', _lsp_turn_end_notes=3)
    downstream = []
    monkeypatch.setattr('agent.turn_stop_gates._verify_on_stop_nudge', lambda _: downstream.append('verified'))
    monkeypatch.setattr('agent.turn_stop_gates._pre_verify_nudge', lambda *a: None)
    monkeypatch.setattr('agent.turn_stop_gates._kanban_stop_nudge', lambda *a: None)
    deferred.post(agent.session_id, '/unresolved.ts', 'diagnostics unavailable; NOT verified clean', None)
    final = {'role': 'assistant', 'content': 'done'}
    verdict = apply_stop_gates(agent, final, final_response='done', messages=[], conversation_history=[],
                              pending_verification_response=None, pending_verification_response_previewed=False)
    assert not verdict.continue_turn
    assert 'NOT verified clean' in verdict.final_response
    assert final['content'] == verdict.final_response
    assert downstream == ['verified'], 'LSP cap cannot bypass independent stop gates'


def test_cancelled_check_is_unknown_not_clean():
    from concurrent.futures import Future
    from agent.lsp.check import _post_deferred
    owner = 'cancel-conservative'
    future = Future(); future.cancel()
    token = deferred.track_pending(owner)
    _post_deferred(owner, '/cancelled.ts', future, (), token)
    assert 'NOT verified clean' in str(deferred.settle_for_agent(SimpleNamespace(session_id=owner)))


def test_async_cooldown_probe_recovers_without_suppressing_healthy_checks(mock_workspace, monkeypatch):
    from unittest.mock import AsyncMock
    import agent.lsp
    import time
    repo, _ = mock_workspace('by_content')
    svc = agent.lsp.get_service()
    path = str(repo / 'recovery.py')
    check = AsyncMock(return_value=[])
    monkeypatch.setattr('agent.lsp.edit_check._check', check)
    assert svc.start_edit_check(path, pre_text=None, post_text='x=1', owner='probe').result(2).diagnostics == []
    assert check.await_count == 1
    svc._degrade_diagnostics(path)
    assert svc.start_edit_check(path, pre_text=None, post_text='x=2', owner='probe').result(2).diagnostics is None
    assert check.await_count == 1
    key = next(iter(svc._diagnostics_degraded_until))
    svc._diagnostics_degraded_until[key] = time.monotonic() - 1
    assert svc.start_edit_check(path, pre_text=None, post_text='x=3', owner='probe').result(2).diagnostics == []
    assert check.await_count == 2
    assert not svc._diagnostics_degraded_until and not svc._diagnostics_probe_inflight


def test_older_healthy_check_cannot_close_new_timeout_circuit(mock_workspace):
    import agent.lsp
    repo, _ = mock_workspace('by_content')
    svc = agent.lsp.get_service()
    path = str(repo / 'race.py')
    epoch = svc._begin_edit_diagnostics(path, svc.resolve_server(path).server)
    assert epoch is not None and epoch[0] is not None
    svc._degrade_diagnostics(path)
    expected = dict(svc._diagnostics_degraded_until)
    assert expected
    svc._finish_edit_diagnostics(epoch, True)
    assert svc._diagnostics_degraded_until == expected
