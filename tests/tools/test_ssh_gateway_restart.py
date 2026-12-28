"""Exercise the terminal tool/guards and a real subprocess, never real SSH."""
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from approval import context as approval_context, gate as approval
from gateway import systemd_scope
from hermes_cli import process_identity
from terminal_backends import environment_foreground as foreground
from terminal_backends.terminal_scope import TerminalPolicyRefusal, reset_terminal_scope, set_terminal_scope
from tools import ssh_gateway_restart, terminal_tool as terminal
from tools.context import set_interrupt

pytestmark = pytest.mark.skipif(sys.platform != 'linux', reason='Linux direct OpenSSH path')


@pytest.fixture
def boundary(monkeypatch, tmp_path):
    monkeypatch.setattr(systemd_scope, "_is_supervised_gateway_process", lambda: True)
    # Start at epoch zero and never sweep another test's children or shell hooks.
    monkeypatch.setattr(foreground, "_live_foreground", {})
    monkeypatch.setattr(foreground, "_spawns_in_flight", 0)
    monkeypatch.setattr(foreground, "_cleanup_epoch", 0)
    monkeypatch.setattr(foreground, "_cleanup_waiters", 0)
    monkeypatch.setattr(foreground, "_exit_fenced", False)
    monkeypatch.setattr(foreground, "stop_shell_hook_runs", lambda **kw: None)
    monkeypatch.setattr(process_identity, "_supervisor", None)
    monkeypatch.setattr(process_identity, "_spawn_supervisor", lambda: None)
    monkeypatch.setattr(process_identity, "_supervised_pgids", set())
    monkeypatch.setattr(terminal, "get_session_cwd", lambda *_: None)
    monkeypatch.setattr(terminal, "_ensure_terminal_env_bridged", lambda: None)
    fallback = []
    launches = []

    def refuse_shell(*args, **kwargs):
        pytest.fail("ordinary shell executor was reached")

    def acquire(plan, task_id):
        if plan.env_type != "local":
            pytest.fail("a remote environment was acquired")
        return SimpleNamespace(cwd=str(tmp_path), execute=refuse_shell)

    # Remote backends now guard before creation. Count shell-path entry even
    # when the guard correctly precludes acquiring a backend.
    before_consent = terminal._env_before_consent

    def track_fallback(plan, task_id):
        env = before_consent(plan, task_id)
        fallback.append(plan.env_type)
        return env

    monkeypatch.setattr(terminal, "_active_environments", {})
    monkeypatch.setattr(terminal, "_env_before_consent", track_fallback)
    monkeypatch.setattr(terminal, "_acquire_env", acquire)
    monkeypatch.setattr(terminal, "spawn_background_process", refuse_shell)
    fake = tmp_path / "fixture.py"
    fake.write_text(
        "import json, os, sys, time\n"
        "from pathlib import Path\n"
        "args = json.loads(Path(sys.argv[1]).read_text())\n"
        "print(json.dumps(dict(args=args, env=dict(os.environ), cwd=os.getcwd(), stdin=sys.stdin.read())), flush=True)\n"
        "if 'slow.example' in args: time.sleep(30)\n"
        "sys.exit(255 if 'bad-key.example' in args else 0)\n"
    )
    real_popen = subprocess.Popen

    def popen(argv, *args, **kwargs):
        if not isinstance(argv, list) or argv[:1] != ["/usr/bin/ssh"]:
            pytest.fail(f"unexpected subprocess: {argv!r}")
        launches.append((argv, kwargs))
        assert not args and not kwargs.get("shell") and "executable" not in kwargs
        assert kwargs["start_new_session"] is True
        if "spawn-failure.example" in argv:
            raise OSError("synthetic spawn failure")
        # The fixture receives test data, not a lifecycle command line.
        arg_file = tmp_path / 'ssh-argv.json'
        arg_file.write_text(json.dumps(argv[1:]))
        return real_popen([sys.executable, '-I', str(fake), str(arg_file)], *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", popen)
    token = set_terminal_scope({"TERMINAL_ENV": "local", "TERMINAL_SSH_GATEWAY_RESTART": "true"})
    try:
        yield launches, fallback
    finally:
        reset_terminal_scope(token)
        assert foreground._spawns_in_flight == 0
        assert foreground._live_foreground == {}


@pytest.mark.parametrize(('command', 'endpoint', 'payload'), [
    ('ssh client-production hermes gateway restart', 'client-production', 'hermes gateway restart'),
    ("ssh ops@other.example 'systemctl --user restart hermes-gateway-blue.service'",
     'ops@other.example', 'systemctl --user restart hermes-gateway-blue.service'),
    ('ssh 192.0.2.14 "systemctl --system restart hermes-gateway.service"',
     '192.0.2.14', 'systemctl --system restart hermes-gateway.service'),
    ('ssh ops@2001:db8::14 hermes gateway restart', 'ops@2001:db8::14', 'hermes gateway restart'),
])
def test_restart_launches_directly(boundary, monkeypatch, command, endpoint, payload):
    launches, fallback = boundary
    monkeypatch.setenv('BASH_ENV', '/must-not-read')
    monkeypatch.setenv('SSH_AUTH_SOCK', '/must-not-inherit')
    monkeypatch.setenv('LD_PRELOAD', '/must-not-inherit')
    monkeypatch.setenv('PATH', '/must-not-search')
    result = json.loads(terminal.terminal_tool(command))
    assert result['exit_code'] == 0, result
    assert not fallback
    assert len(launches) == 1
    argv, kwargs = launches[0]
    assert argv[1:3] == ['-F', '/dev/null']
    assert '-oStrictHostKeyChecking=yes' in argv
    assert '-oUpdateHostKeys=no' in argv
    assert '-oVerifyHostKeyDNS=no' in argv
    assert '-oControlPath=none' in argv
    assert '-oClearAllForwardings=yes' in argv
    assert argv[-3:] == ['--', endpoint, payload]
    assert set(kwargs['env']) == {'LANG'}
    child = json.loads(result['output'])
    assert child['args'] == argv[1:]
    assert child['cwd'] == '/'
    assert child['stdin'] == ''


@pytest.mark.parametrize('command', [
    'ssh host.example "hermes gateway restart; echo NO"',
    'ssh host.example "hermes gateway restart" &',
    'ssh host.example "hermes gateway restart"\n',
    'ssh host.example "systemctl restart hermes-gateway.service another.service"',
    'ssh host.example "systemctl stop hermes-gateway.service"',
    'ssh -o StrictHostKeyChecking=no host.example hermes gateway restart',
    'ssh host.example "hermes gateway restart" >output',
    'ssh $(printf host.example) hermes gateway restart',
    'ssh ops@2001:db8::::14 hermes gateway restart',
    'hermes gateway restart',
    'systemctl restart hermes-gateway.service',
])
def test_other_commands_still_reach_unmodified_lifecycle_guard(boundary, command):
    launches, fallback = boundary
    result = json.loads(terminal.terminal_tool(command, force=True))
    assert result['error'] and 'gateway process' in result['error'], result
    assert not launches and len(fallback) == 1


@pytest.mark.parametrize('scope', [
    {'TERMINAL_ENV': 'local'},
    {'TERMINAL_ENV': 'ssh', 'TERMINAL_SSH_GATEWAY_RESTART': 'true'},
    {'TERMINAL_ENV': 'docker', 'TERMINAL_SSH_GATEWAY_RESTART': 'true'},
])
def test_scope_does_not_inherit_opt_in_or_cross_backends(boundary, scope, monkeypatch):
    launches, fallback = boundary
    # An unscoped opt-in must not bleed into a bound profile that lacks it.
    monkeypatch.setenv('TERMINAL_SSH_GATEWAY_RESTART', 'true')
    token = set_terminal_scope(scope)
    try:
        result = json.loads(terminal.terminal_tool('ssh host.example hermes gateway restart'))
    finally:
        reset_terminal_scope(token)
    assert result['error'] and 'gateway process' in result['error'], result
    assert not launches and fallback == [scope['TERMINAL_ENV']]


def test_refusal_scope_blocks_before_any_launch(boundary):
    token = set_terminal_scope(TerminalPolicyRefusal('synthetic profile policy failure'))
    try:
        result = json.loads(terminal.terminal_tool('ssh host.example hermes gateway restart', force=True))
    finally:
        reset_terminal_scope(token)
    assert 'terminal policy unavailable' in result['error'], result
    assert not any(boundary)


def test_hosted_scope_cannot_use_direct_host_ssh(boundary, monkeypatch):
    from terminal_backends import hosted_scope as sandbox_scope
    from terminal_backends.conformance import hosted_scope_for

    def refuse_host_backend(*args):
        raise sandbox_scope.HostedSandboxRequired('synthetic hosted scope refuses built-in local')

    monkeypatch.setattr(sandbox_scope, 'hosted_scope', lambda: hosted_scope_for('test-agent'))
    monkeypatch.setattr(terminal, '_acquire_env', refuse_host_backend)
    result = json.loads(terminal.terminal_tool('ssh host.example hermes gateway restart', force=True))
    assert 'hosted scope refuses' in result['error'], result
    assert not any(boundary)


@pytest.mark.parametrize('kwargs', [
    {'pty': True}, {'workdir': '/tmp'}, {'background': True}, {'timeout': terminal.FOREGROUND_MAX_TIMEOUT + 1},
])
def test_direct_action_refuses_shell_execution_options(boundary, kwargs):
    result = json.loads(terminal.terminal_tool('ssh host.example hermes gateway restart', **kwargs))
    assert result['status'] == 'blocked' and 'foreground' in result['error'], result
    assert not any(boundary)


def test_denied_even_with_force(boundary, monkeypatch):
    monkeypatch.setattr(approval_context, '_get_approval_config', lambda: {
        'mode': 'off', 'deny': ['ssh blocked.example *'],
    })
    result = json.loads(terminal.terminal_tool('ssh blocked.example hermes gateway restart', force=True))
    assert result['status'] == 'blocked' and 'user-defined deny' in result['error'], result
    assert not any(boundary)


@pytest.mark.parametrize(('decision', 'expected'), [('deny', 'blocked'), ('once', 'ran')])
def test_real_manual_approval_sees_the_literal_command(boundary, monkeypatch, decision, expected):
    command = 'ssh ops@other.example "systemctl --user restart hermes-gateway-blue.service"'
    seen = []
    monkeypatch.setattr(approval, '_session_approved', {})
    monkeypatch.setattr(approval, '_permanent_approved', set())
    monkeypatch.setattr(approval_context, '_get_approval_config', lambda: {'mode': 'manual'})
    monkeypatch.setattr(approval_context, '_get_approval_mode', lambda: 'manual')
    monkeypatch.setenv('HERMES_INTERACTIVE', '1')

    def approve(display, description, **_kwargs):
        assert not any(boundary)
        seen.append((display, description))
        return decision

    monkeypatch.setattr(terminal, '_get_approval_callback', lambda: approve)
    result = json.loads(terminal.terminal_tool(command))
    assert len(seen) == 1 and seen[0][0] == command
    launches, fallback = boundary
    assert not fallback
    if expected == 'ran':
        assert result['exit_code'] == 0 and result.get('approval'), result
        assert len(launches) == 1
    else:
        assert result['status'] == expected and not launches, result


def test_cron_context_still_uses_lifecycle_guard(boundary, monkeypatch):
    monkeypatch.setattr(approval_context, '_is_cron_approval_context', lambda: True)
    result = json.loads(terminal.terminal_tool('ssh host.example hermes gateway restart', force=True))
    launches, fallback = boundary
    assert result['error'] and 'gateway process' in result['error'], result
    assert not launches and len(fallback) == 1


def test_host_local_still_uses_lifecycle_guard(boundary):
    result = json.loads(terminal.terminal_tool('ssh host.example hermes gateway restart', _host_local=True))
    assert 'gateway process' in result['error'], result
    assert boundary == ([], ['local'])


def test_failed_spawn_leaves_window_without_retry(boundary):
    result = json.loads(terminal.terminal_tool('ssh spawn-failure.example hermes gateway restart'))
    assert result['exit_code'] == -1 and 'synthetic spawn failure' in result['error'], result
    launches, fallback = boundary
    assert len(launches) == 1 and not fallback


@pytest.mark.parametrize('hard', [False, True])
def test_late_spawn_is_registered_until_cleanup(boundary, monkeypatch, hard):
    # Finish a sweep in the spawn window without depending on thread timing.
    monkeypatch.setattr(foreground, '_GRACEFUL_SPAWN_WAIT_S', 0)
    monkeypatch.setattr(foreground, '_HARD_KILL_BUDGET_S', 0)
    spawn = process_identity.spawn_owned
    kills = []

    def late_spawn(*args, **kwargs):
        assert foreground._spawns_in_flight == 1
        assert foreground.kill_live_foreground_processes(now=hard) == 0
        return spawn(*args, **kwargs)

    def record_kill(mode, waiter, proc):
        kills.append(mode)
        assert foreground._live_foreground[id(proc)] == (waiter, proc)
        proc.kill()

    monkeypatch.setattr(process_identity, 'spawn_owned', late_spawn)
    waiter = ssh_gateway_restart._DirectSSHWaiter
    monkeypatch.setattr(waiter, '_kill_process', lambda self, p: record_kill('graceful', self, p))
    monkeypatch.setattr(waiter, '_force_kill_process', lambda self, p: record_kill('force', self, p))
    result = json.loads(terminal.terminal_tool('ssh host.example hermes gateway restart'))
    assert result['exit_code'] == 130 and 'Check the remote gateway before retrying.' in result['output'], result
    assert kills == ['force' if hard else 'graceful']
    launches, fallback = boundary
    assert len(launches) == 1 and not fallback


def test_host_exiting_does_not_launch_ssh(boundary):
    launches, fallback = boundary
    assert foreground.kill_live_foreground_processes(now=True) == 0
    result = json.loads(terminal.terminal_tool("ssh maintenance.example hermes gateway restart"))
    assert launches == [] and fallback == []
    assert result["exit_code"] == 130
    assert "host is exiting" in result["output"]


def test_interrupted_request_does_not_launch(boundary):
    set_interrupt(True)
    try:
        result = json.loads(terminal.terminal_tool('ssh host.example hermes gateway restart'))
    finally:
        set_interrupt(False)
    assert result['exit_code'] == 130, result
    assert not any(boundary)


@pytest.mark.parametrize(('host', 'timeout', 'expected'), [
    ('bad-key.example', 10, 255), ('slow.example', 1, 124),
])
def test_failure_is_not_retried_or_sent_to_the_shell(boundary, host, timeout, expected):
    launches, fallback = boundary
    result = json.loads(terminal.terminal_tool(f'ssh {host} hermes gateway restart', timeout=timeout))
    assert result['exit_code'] == expected, result
    assert 'Check the remote gateway before retrying.' in result['output']
    assert len(launches) == 1 and not fallback
