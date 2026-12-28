"""A plain local start can proceed without relaxing other lifecycle checks."""

from types import SimpleNamespace

import pytest

from cron.lifecycle_guard import check_gateway_lifecycle, GatewayLifecycleBlocked
from gateway import systemd_scope
from tools.terminal_tool_guards import gateway_lifecycle_block, trailing_amp_background_command


@pytest.fixture
def verdict(monkeypatch, tmp_path):
    monkeypatch.setattr(systemd_scope, "_is_supervised_gateway_process", lambda: True)
    monkeypatch.setattr("tools.terminal_tool.get_session_cwd", lambda _key: None)
    monkeypatch.setattr("terminal_backends.hosted_scope.hosted_scope", lambda: None)
    cmd_env = SimpleNamespace(cwd=str(tmp_path))

    def check(command, backend="local"):
        return gateway_lifecycle_block(
            command=command, env=cmd_env, env_type=backend,
            cwd=str(tmp_path), workdir=None, session_key="test-start-guard",
        )

    return check


@pytest.mark.parametrize("command", [
    "systemctl start hermes-gateway.service",
    "systemctl --user start hermes-gateway-engineering-director.service",
    "/usr/bin/systemctl --system start hermes-gateway-risk-director.service",
])
def test_plain_local_start_can_proceed(verdict, command):
    assert verdict(command) is None


@pytest.mark.parametrize("command", [
    "systemctl restart hermes-gateway.service",
    "systemctl stop hermes-gateway.service",
    "systemctl --job-mode=replace start hermes-gateway.service",
    "systemctl start hermes-gateway.service another.service",
    "systemctl start hermes-gateway.service; systemctl stop hermes-gateway.service",
    "ssh example.invalid 'systemctl restart hermes-gateway.service'",
])
def test_destructive_and_non_plain_paths_still_blocked(verdict, command):
    assert verdict(command) is not None


def test_remote_backend_start_remains_blocked(verdict):
    assert verdict("systemctl start hermes-gateway.service", backend="ssh") is not None


def test_trailing_amp_cannot_be_rewritten_to_plain_start(verdict):
    command = "systemctl --user start hermes-gateway.service &"
    assert trailing_amp_background_command(command) is None
    assert verdict(command) is not None


def test_cron_terminal_start_still_blocked(verdict, monkeypatch):
    monkeypatch.setattr("approval.context._is_cron_approval_context", lambda: True)
    assert verdict("systemctl start hermes-gateway.service") is not None


def test_cron_start_policy_is_unchanged():
    with pytest.raises(GatewayLifecycleBlocked):
        check_gateway_lifecycle("systemctl start hermes-gateway.service")
