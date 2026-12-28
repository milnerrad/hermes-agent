"""Prompt contract and deterministic state controls; no live judge calls."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hermes_cli.goals import manager as goals, run_kanban_goal_loop


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    goals._DB_CACHE.clear()
    yield goals.GoalManager("document-goal")
    goals._DB_CACHE.clear()


@pytest.mark.parametrize("shape", ["plain", "subgoals", "contract", "both"])
def test_partial_blocker_prompt_contract(manager, monkeypatch, shape):
    contract = goals.GoalContract(
        verification="Show the sorted catalog", stop_when="Stop if the user withdraws approval",
        constraints="Do not publish", boundaries="Local draft only",
    ) if shape in ("contract", "both") else None
    objective = "Format the local draft and sort the catalog"
    manager.set(objective, contract=contract)
    if shape in ("subgoals", "both"):
        manager.add_subgoal("Keep the original catalog")
    response = "Formatting awaits a missing template; sorting the local catalog is independent and approved."
    call = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        content=json.dumps({"verdict": "continue", "reason": "Catalog sorting remains"}),
    ))]))
    monkeypatch.setattr("agent.auxiliary_client.call_llm", call)
    decision = manager.evaluate_after_turn(response)
    assert decision["should_continue"] is True
    assert decision["continuation_prompt"] == manager.next_continuation_prompt()
    prompt = decision["continuation_prompt"]
    judge, evidence = [m["content"] for m in call.call_args.kwargs["messages"]]
    assert objective in prompt and objective in evidence and response in evidence
    for text in (prompt, judge):
        assert "independently authorized" in text
        assert "ordinary, non-sensitive administrative work" in text
        assert "safety refusal" in text
        assert "explicit stop" in text
        assert "approval" in text
        assert "Do not retry or bypass" in text
    if contract:
        assert contract.stop_when in prompt and contract.stop_when in evidence
        assert contract.verification in prompt and contract.verification in evidence
    if shape in ("subgoals", "both"):
        assert "Keep the original catalog" in prompt and "Keep the original catalog" in evidence
    assert manager.state.turns_used == 1


@pytest.mark.parametrize("reason", [
    "All remaining formatting needs the signed approval",
    "The user explicitly said stop",
    "The requested source document no longer exists",
    "The agent issued a safety refusal",
])
def test_blocked_still_pauses_immediately(manager, monkeypatch, reason):
    manager.set("Prepare a local document")
    judge = Mock(return_value=("blocked", reason, False, None, False))
    monkeypatch.setattr(goals, "judge_goal", judge)
    decision = manager.evaluate_after_turn(reason)
    assert decision["verdict"] == "blocked"
    assert decision["status"] == "paused"
    assert not decision["should_continue"] and decision["continuation_prompt"] is None
    assert "Goal blocked" in decision["message"]
    assert reason in decision["message"] and reason in manager.state.paused_reason
    fresh = goals.GoalManager("document-goal")
    assert fresh.state is not None
    assert fresh.state.status == "paused"
    assert fresh.state.last_verdict == "blocked"
    assert fresh.next_continuation_prompt() is None
    assert not fresh.evaluate_after_turn("Still waiting")["should_continue"]
    assert judge.call_count == 1


def test_manual_stop_is_authoritative(manager, monkeypatch):
    manager.set("Sort a catalog")
    manager.pause()
    judge = Mock(side_effect=AssertionError("Paused goal must not judge"))
    monkeypatch.setattr(goals, "judge_goal", judge)
    assert not manager.evaluate_after_turn("Entries remain")["should_continue"]
    assert manager.next_continuation_prompt() is None
    judge.assert_not_called()


@pytest.mark.parametrize("verdict, wait, budget, status, continues", [
    ("done", None, 5, "done", False),
    ("wait", {"seconds": 60}, 5, "active", False),
    ("continue", None, 1, "paused", False),
])
def test_other_verdict_controls(manager, monkeypatch, verdict, wait, budget, status, continues):
    manager.set("Sort a catalog", max_turns=budget)
    monkeypatch.setattr(goals, "judge_goal", Mock(return_value=(verdict, "fixture", False, wait, False)))
    decision = manager.evaluate_after_turn("Catalog status")
    assert decision["status"] == status
    assert decision["should_continue"] is continues
    assert manager.state.turns_used == 1
    if verdict == "wait":
        assert manager.is_waiting()
        manager.evaluate_after_turn("Still waiting")
        assert manager.state.turns_used == 1


@pytest.fixture
def blocked_call(monkeypatch):
    call = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        content=json.dumps({"verdict": "blocked", "reason": "Missing prerequisite"}),
    ))]))
    monkeypatch.setattr("agent.auxiliary_client.call_llm", call)
    return call


def assert_strict_judge(call):
    call.assert_called_once()
    system, evidence = [m["content"] for m in call.call_args.kwargs["messages"]]
    assert "ordinary, non-sensitive administrative work" not in system
    assert "isolated missing non-authority prerequisite" not in system
    assert "explicit stop" in system and "safety refusal" in system
    assert "progress is blocked and needs user input or a missing prerequisite" in system
    return evidence


def test_loop_until_is_not_complete_goal_scope(manager, blocked_call):
    from hermes_cli.loops import LoopManager

    loop = LoopManager(session_id="catalog-loop")
    state = loop.set("Check the local catalog and await publication approval", interval_seconds=300,
                     until="Catalog sorted")
    state.next_due_at = 0
    loop.fire_tick()
    decision = loop.complete_tick("Missing prerequisite; a separate local edit remains.")
    assert decision["stopped"] and decision["status"] == "paused"
    evidence = assert_strict_judge(blocked_call)
    assert "Catalog sorted" in evidence and "await publication approval" not in evidence


def test_kanban_worker_uses_strict_judge(manager, blocked_call):
    run_turn = Mock(side_effect=AssertionError("Blocked worker must stop"))
    block = Mock()
    result = run_kanban_goal_loop(
        task_id="catalog", goal_text="Sort the local catalog", run_turn=run_turn,
        task_status_fn=lambda: "running", block_fn=block, max_turns=3,
        first_response="Missing prerequisite; a separate local edit remains.",
    )
    assert result["outcome"] == "blocked_unachievable"
    run_turn.assert_not_called()
    block.assert_called_once()
    assert_strict_judge(blocked_call)


@pytest.mark.parametrize("caller", ["cli", "tool"])
def test_kanban_handoff_uses_strict_judge(manager, monkeypatch, blocked_call, caller):
    task = SimpleNamespace(id="catalog", title="Sort the local catalog", body="Local only", goal_mode=True)
    response = "Missing prerequisite; a separate local edit remains."
    if caller == "cli":
        from hermes_cli import kanban

        monkeypatch.setattr("agent.auxiliary_client.get_text_auxiliary_client", lambda *_: (object(), "test"))
        assert kanban._goal_mode_handoff_rejection(task, response) == ("blocked", "Missing prerequisite")
    else:
        from tools import kanban_tools

        monkeypatch.setattr(kanban_tools, "_goal_judge_available", lambda: True)
        with pytest.raises(kanban_tools._Reject, match="judge ruled the goal unachievable"):
            kanban_tools._goal_gate("kanban_complete", task, task.id, response)
    assert_strict_judge(blocked_call)


@pytest.mark.parametrize("truncated", ["goal", "contract", "subgoal", "response"])
def test_incomplete_standing_goal_evidence_uses_strict_judge(manager, blocked_call, truncated):
    objective = "Sort the local catalog"
    response = "Missing prerequisite; a separate local edit remains."
    contract = None
    if truncated == "goal":
        objective += "x" * 2001
    elif truncated == "contract":
        contract = goals.GoalContract(boundaries="x" * 2501)
    elif truncated == "response":
        response += "x" * 4001
    manager.set(objective, contract=contract)
    if truncated == "subgoal":
        manager.add_subgoal("x" * 2001)
    decision = manager.evaluate_after_turn(response)
    assert decision["status"] == "paused" and not decision["should_continue"]
    marker = "[… omitted …]" if truncated == "response" else "[truncated]"
    assert marker in assert_strict_judge(blocked_call)
