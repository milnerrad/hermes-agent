"""Integration test: LSP layer is skipped on non-local backends.

The host-side LSP server can't see files inside a Docker/Modal/SSH
sandbox.  When the agent's terminal env isn't ``LocalEnvironment``,
the file_operations layer must not query the service at all — falling back to the in-process
syntax check exactly as if LSP were disabled.
"""
from unittest.mock import MagicMock

import pytest

from agent.lsp import eventlog
from agent.lsp.manager import ResolveResult
from agent.lsp.servers import SERVERS


@pytest.fixture(autouse=True)
def _reset():
    eventlog.reset_announce_caches()


def test_maybe_lsp_diagnostics_returns_empty_for_non_local(monkeypatch):
    from tools.builtin.files.operations import ShellFileOperations

    fake_env = MagicMock()
    fake_env.execute = MagicMock(return_value=MagicMock(exit_code=0, stdout=""))
    fake_env.cwd = "/sandbox"
    fops = ShellFileOperations(fake_env)

    called = []

    class FakeService:
        def resolve_server(self, path):
            called.append(("resolve_server", path))
            raise AssertionError("service must not be queried for non-local backends")

        def start_edit_check(self, path, **kw):
            called.append(("start_edit_check", path))

    monkeypatch.setattr("agent.lsp.get_service", lambda: FakeService())

    result = fops.linter.lsp_diagnostics("/sandbox/x.py")
    assert result == ""
    assert called == [], "service must not be queried for non-local backends"


def test_edit_check_started_for_local_env(tmp_path, monkeypatch):
    """The local backend hands the written file and its pre-/post-edit text to the service's edit check."""
    from terminal_backends.local import LocalEnvironment
    from tools.builtin.files.operations import ShellFileOperations

    fops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)))
    started = []

    class FakeService:
        def resolve_server(self, path):
            return ResolveResult(SERVERS[0], str(tmp_path))

        def start_edit_check(self, path, *, pre_text, post_text=None, owner=None, carry=(), resolved=None):
            assert resolved is not None and resolved.runnable
            started.append((path, pre_text, post_text))

    monkeypatch.setattr("agent.lsp.get_service", lambda: FakeService())

    text = fops.linter.lsp_diagnostics(str(tmp_path / "x.py"), pre_content="x = 1\n", post_content="x = 2\n")
    assert "NOT verified clean" in text
    assert started == [(str(tmp_path / "x.py"), "x = 1\n", "x = 2\n")]


def test_late_local_verdict_is_owned_and_stale_filtered(tmp_path, monkeypatch):
    from concurrent.futures import Future
    from types import SimpleNamespace
    from agent.lsp import check, deferred
    from agent.lsp.edit_check import CheckResult

    future = Future()
    service = SimpleNamespace(start_edit_check=lambda *a, **kw: future)
    monkeypatch.setattr(check, "_service", lambda: service)
    monkeypatch.setattr(check, "inline_wait", lambda _: 0)
    route = ResolveResult(SERVERS[0], str(tmp_path))
    target = tmp_path / "checked.py"
    target.write_text("changed")
    path = str(target)
    owner = SimpleNamespace(session_id=path)
    deferred.record_write(path, "changed")
    with deferred.bind_owner(owner.session_id):
        assert not check.check_edit(path, post_content="changed", resolved=route)
    assert not deferred.settle_for_agent(SimpleNamespace(session_id="other"), timeout=0)
    assert "NOT verified clean" in str(deferred.settle_for_agent(owner, timeout=0))
    assert not deferred.settle_for_agent(owner, timeout=0)
    future.set_result(CheckResult(None, "before"))
    assert "NOT verified clean" in str(deferred.settle_for_agent(owner, timeout=0))
    deferred.post(owner.session_id, path, "stale diagnostic", "before")
    target.write_text("replaced externally")
    assert not deferred.settle_for_agent(owner, timeout=0)
