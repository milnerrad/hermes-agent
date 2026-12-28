"""Direct, non-interactive OpenSSH transport for one gateway restart.

Never feed a match back into a local shell. OpenSSH itself checks the host
key on the connection that carries the fixed remote command.
"""

import re
import subprocess
from ipaddress import IPv6Address

from terminal_backends.environment import BaseEnvironment
from terminal_backends.environment_foreground import (
    _enter_foreground_spawn,
    _leave_foreground_spawn,
    _unregister_foreground_spawn,
)
from tools.context import is_interrupted

_LABEL = r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?"
_USER = r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,63}"
_HOST = rf"{_LABEL}(?:\.{_LABEL})*\.?|[0-9a-fA-F:.]*:[0-9a-fA-F:.]+"
_COMMAND = re.compile(
    rf"[ \t]*ssh[ \t]+(?P<destination>(?:{_USER}@)?(?P<host>{_HOST}))[ \t]+(?P<quote>['\"]?)"
    r"(?P<payload>hermes[ \t]+gateway[ \t]+restart|"
    r"systemctl[ \t]+(?:(?:--user|--system)[ \t]+)?restart[ \t]+"
    r"hermes-gateway(?:-[a-z0-9][a-z0-9-]{0,63})?\.service)(?P=quote)[ \t]*"
)


def restart_argv(command: str) -> list[str] | None:
    """Recognize the complete single-line form; words are all literal."""
    if len(command) > 512 or not (match := _COMMAND.fullmatch(command)):
        return None
    if ':' in match['host']:
        try:
            IPv6Address(match['host'])
        except ValueError:
            return None
    return [
        "/usr/bin/ssh", "-F", "/dev/null", "-nT",
        "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oUpdateHostKeys=no", "-oVerifyHostKeyDNS=no",
        "-oControlMaster=no", "-oControlPath=none", "-oClearAllForwardings=yes",
        "-oPermitLocalCommand=no", "-oIdentityAgent=none", "-oConnectTimeout=10",
        "--", match["destination"], " ".join(match["payload"].split()),
    ]


class _DirectSSHWaiter(BaseEnvironment):
    """Reuse the foreground terminal's bounded output, activity and interrupt wait."""

    def cleanup(self):
        pass  # no shell session or remote environment to clean up


def run_restart(argv: list[str], timeout: int) -> dict:
    from hermes_cli.process_identity import release_process_group_once_empty, spawn_owned

    if is_interrupted():
        return {"output": "[Command interrupted] SSH was not launched.", "returncode": 130}
    waiter = _DirectSSHWaiter(cwd="/", timeout=timeout, persist_env=False)
    # Don't consult shell startup, persistent env, PATH, cwd or SSH config. In
    # particular, no ProxyCommand, Match exec, multiplexed session or askpass.
    entered_epoch = _enter_foreground_spawn()
    if entered_epoch is None:
        return {"output": "[host is exiting: command not started]", "returncode": 130}
    proc = None
    try:
        proc = spawn_owned(
            argv, purpose="ssh-gateway-restart", shell=False,
            cwd="/", env={"LANG": "C.UTF-8"}, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
        )
    finally:
        kill_mode = _leave_foreground_spawn(waiter, proc, entered_epoch)
    assert proc is not None  # spawn_owned returns a process or raises
    try:
        with proc:
            try:
                if kill_mode:  # A shutdown sweep stopped waiting before we registered.
                    if kill_mode == "graceful":
                        waiter._kill_process(proc)
                    else:
                        waiter._force_kill_process(proc)
                    return {
                        "output": "[host is exiting] SSH did not confirm completion. Check the remote gateway before retrying.",
                        "returncode": 130,
                    }
                result = waiter._wait_for_process(proc, timeout, bounded_capture=True)
                if (result.get("hermes_timed_out") or result.get("hermes_interrupted")
                        or result["returncode"] == 255 or result["returncode"] < 0):
                    result["output"] += "\nSSH did not confirm completion. Check the remote gateway before retrying."
                return result
            finally:
                # Do not leave SSH running or retry an unconfirmed remote request.
                if proc.poll() is None:
                    proc.kill()
                release_process_group_once_empty(proc.pid, proc=proc)
    finally:
        _unregister_foreground_spawn(proc)
