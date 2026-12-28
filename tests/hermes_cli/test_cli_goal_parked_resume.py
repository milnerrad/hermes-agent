"""A parked /goal resumes from the idle hook once its barrier lifts, without waiting for another turn."""
import queue
import time
from unittest.mock import patch

import pytest

from hermes_cli.goals import manager as goals
from hermes_cli.cli_loops_mixin import CLILoopsMixin


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    from pathlib import Path
    home = tmp_path / ".hermes"; home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    goals._DB_CACHE.clear()
    yield home
    goals._DB_CACHE.clear()


class _Cli(CLILoopsMixin):
    def __init__(self, mgr):
        self._pending_input = queue.Queue()
        self._mgr = mgr

    def _get_goal_manager(self):
        return self._mgr


def test_idle_hook_queues_the_continuation_when_a_timed_barrier_has_elapsed(hermes_home):
    mgr = goals.GoalManager(session_id="resume-idle")
    mgr.set("finish the thing")
    cli = _Cli(mgr)
    # A cold cli import can outlast the whole wait. Advance only the goal
    # manager's clock, keeping the persisted deadline and real idle hook intact.
    with (
        patch("cli._cprint"), patch("cli._DIM", ""), patch("cli._RST", ""),
        patch.object(goals, "time", wraps=time) as clock,
    ):
        start = time.time()
        clock.time.return_value = start
        parked = mgr.wait_for_seconds(1, reason="cooldown")
        assert parked.waiting_until == start + 1
        cli._maybe_resume_parked_goal()
        assert cli._pending_input.empty()            # still parked
        clock.time.return_value = start + 2
        with patch.object(goals, "count_active_delegations", return_value=1):
            cli._last_goal_barrier_check = 0.0
            cli._maybe_resume_parked_goal()
            assert cli._pending_input.empty()  # the timer elapsed, but the child still owes a result
        cli._last_goal_barrier_check = 0.0
        cli._maybe_resume_parked_goal()
    assert not cli._pending_input.empty()            # continuation queued
    assert "finish the thing" in cli._pending_input.get()
    assert mgr.state.waiting_until == 0.0            # barrier cleared


def test_idle_hook_is_a_no_op_for_an_unparked_or_inactive_goal(hermes_home):
    mgr = goals.GoalManager(session_id="resume-noop")
    mgr.set("g")
    cli = _Cli(mgr)
    cli._maybe_resume_parked_goal()
    assert cli._pending_input.empty()
    mgr.clear()
    cli._last_goal_barrier_check = 0.0
    cli._maybe_resume_parked_goal()
    assert cli._pending_input.empty()


def test_idle_hook_does_not_resume_replacement_goal(hermes_home, monkeypatch):
    mgr = goals.GoalManager(session_id="resume-replaced")
    mgr.set("Original catalogue")
    mgr.wait_on_session("proc_fixture")
    cli = _Cli(mgr)

    def liveness(_sid):
        goals.GoalManager(mgr.session_id).set("Replacement catalogue")
        return False

    monkeypatch.setattr(goals, "_session_waiting", liveness)
    cli._maybe_resume_parked_goal()
    assert cli._pending_input.empty()
    persisted = goals.load_goal(mgr.session_id)
    assert persisted is not None and persisted.goal == "Replacement catalogue"
