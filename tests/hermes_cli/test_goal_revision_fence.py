"""Diagnostic regressions for ordinary goal scheduling; no real worker or provider."""
import pytest

from hermes_cli.goals import manager as goals


@pytest.fixture
def manager(tmp_path, monkeypatch):
    db = goals._acquire_session_db(str(tmp_path))
    monkeypatch.setattr(goals, '_get_session_db', lambda: db)
    mgr = goals.GoalManager('catalogue-fixture', default_max_turns=4)
    mgr.set('Catalogue sample colours')
    yield mgr
    db.close()


def gateway_evaluate(mgr, response, **kwargs):
    return mgr.evaluate_after_turn(response, **kwargs)


@pytest.mark.parametrize('control', ['pause', 'clear', 'replace'])
def test_control_during_judge_must_not_be_overwritten(manager, monkeypatch, control):
    def judge(*args, **kwargs):
        other = goals.GoalManager(manager.session_id)
        if control == 'replace':
            other.set('Replacement catalogue')
        else:
            getattr(other, control)()
        return 'wait', 'catalogue worker running', False, {'session_id': 'proc_catalogue'}, False

    monkeypatch.setattr(goals, 'judge_goal', judge)
    from terminal_backends import process_registry as pr
    registry = pr.ProcessRegistry()
    monkeypatch.setattr(pr, 'process_registry', registry)
    registry._running['proc_catalogue'] = pr.ProcessSession(
        id='proc_catalogue', command='fixture', owner_task_id=manager.session_id,
        task_id=manager.session_id, notify_on_complete=True)
    result = gateway_evaluate(manager, 'Waiting for catalogue', background_processes=[{
        'session_id': 'proc_catalogue', 'status': 'running', 'owner_task_id': manager.session_id,
        'pid': 123, 'notify_on_complete': True,
    }])
    assert not result['should_continue']
    assert result['verdict'] == 'stale'
    assert goals.load_goal(manager.session_id).status == {'pause': 'paused', 'clear': 'cleared', 'replace': 'active'}[control]
    if control == 'replace':
        assert goals.load_goal(manager.session_id).goal == 'Replacement catalogue'


@pytest.mark.parametrize('control', ['pause', 'clear'])
def test_control_during_parked_turn_must_not_be_overwritten(manager, monkeypatch, control):
    manager.wait_on_session('proc_catalogue')

    def liveness(sid):
        assert sid == 'proc_catalogue'
        getattr(goals.GoalManager(manager.session_id), control)()
        return True

    monkeypatch.setattr(goals, '_session_waiting', liveness)
    result = gateway_evaluate(manager, 'Unrelated catalogue update')
    assert not result['should_continue']
    assert goals.load_goal(manager.session_id).status == {'pause': 'paused', 'clear': 'cleared'}[control]



@pytest.mark.parametrize("race", ["exit", "match", "ownership", "unknown", "notifier_removed"])
def test_invalidated_wait_target_is_not_parked(manager, monkeypatch, race):
    from terminal_backends import process_registry as pr
    registry = pr.ProcessRegistry()
    monkeypatch.setattr(pr, "process_registry", registry)
    worker = pr.ProcessSession(id="proc_catalogue", command="fixture", task_id=manager.session_id,
                               owner_task_id=manager.session_id, notify_on_complete=True)
    registry._running[worker.id] = worker
    snapshot = goals.gather_background_processes(owner_task_id=manager.session_id)
    def judge(*args, **kwargs):
        if race == "exit":
            worker.exited = True
        elif race == "match":
            worker.watch_patterns = ["READY"]
            worker._watch_hits = 1
        elif race == "ownership":
            worker.owner_task_id = "other"
        elif race == "notifier_removed":
            worker.notify_on_complete = False
            worker.watch_patterns = ["READY"]
        else:
            registry._running.clear()
        return "wait", "fixture", False, {"session_id": worker.id}, False
    monkeypatch.setattr(goals, "judge_goal", judge)
    result = manager.evaluate_after_turn("required result", background_processes=snapshot)
    assert result["should_continue"]
    assert goals.load_goal(manager.session_id).waiting_on_session is None


@pytest.mark.parametrize("verdict, expected", [("wait", "paused"), ("done", "done"), ("blocked", "paused")])
def test_last_budget_turn_retains_terminal_controls(manager, monkeypatch, verdict, expected):
    manager.set("Catalogue sample colours", max_turns=1)
    monkeypatch.setattr(goals, "judge_goal", lambda *a, **k: (verdict, "fixture", False, {"seconds": 60}, False))
    decision = manager.evaluate_after_turn("fixture")
    assert not decision["should_continue"]
    assert goals.load_goal(manager.session_id).status == expected
    assert goals.load_goal(manager.session_id).turns_used == 1


@pytest.mark.parametrize("pid_target", [False, True])
def test_pattern_only_worker_is_not_an_automatic_wait_target(manager, monkeypatch, pid_target):
    from terminal_backends import process_registry as pr
    registry = pr.ProcessRegistry()
    monkeypatch.setattr(pr, "process_registry", registry)
    worker = pr.ProcessSession(id="proc_pattern", command="fixture", task_id=manager.session_id,
                               owner_task_id=manager.session_id, watch_patterns=["READY"])
    if pid_target:
        worker.pid = 12345
        monkeypatch.setattr(goals, "_pid_alive", lambda _pid: True)
    registry._running[worker.id] = worker
    snapshot = goals.gather_background_processes(owner_task_id=manager.session_id)
    target = {"pid": worker.pid} if pid_target else {"session_id": worker.id}
    monkeypatch.setattr(goals, "judge_goal", lambda *a, **k: ("wait", "fixture", False, target, False))
    decision = manager.evaluate_after_turn("Required result", background_processes=snapshot)
    assert decision["should_continue"]
    persisted = goals.load_goal(manager.session_id)
    assert persisted is not None
    assert persisted.waiting_on_session is None
    assert persisted.waiting_on_pid is None
    assert worker.id not in goals._render_background_block(snapshot)
    # Explicit manual waits retain their existing trigger semantics.
    manager.wait_on_session(worker.id)
    assert manager.is_waiting()
    worker.exited = True
    assert not manager.is_waiting()


@pytest.mark.parametrize("control, expected_status, blocks", [
    ("refusal", "paused", False), ("pause", "paused", False),
    ("clear", "cleared", False), ("replace", "active", True),
    ("replace_wait", "active", False),
])
def test_loop_tick_observes_current_goal_after_wait_check(manager, monkeypatch, control, expected_status, blocks):
    from hermes_cli.loops import goal_blocks_loop_tick
    manager.wait_on_session("proc_catalogue")

    def liveness(_sid):
        other = goals.GoalManager(manager.session_id)
        if control == "refusal":
            assert goals.pause_refused_worker_wait(manager.session_id, "proc_catalogue")
        elif control.startswith("replace"):
            other.set("Replacement catalogue")
            if control == "replace_wait":
                other.wait_for_seconds(60)
        else:
            getattr(other, control)()
        return False

    monkeypatch.setattr(goals, "_session_waiting", liveness)
    assert goal_blocks_loop_tick(manager.session_id) is blocks
    persisted = goals.load_goal(manager.session_id)
    assert persisted is not None
    assert persisted.status == expected_status
    if control.startswith("replace"):
        assert persisted.goal == "Replacement catalogue"
        assert bool(persisted.waiting_until) == (control == "replace_wait")


@pytest.mark.parametrize("notify, owner, verdict", [(True, "self", "wait"), (False, "self", "continue"),
                                                      (True, "foreign", "continue")])
def test_only_notifying_owned_session_is_offered_and_accepted(manager, monkeypatch, notify, owner, verdict):
    from terminal_backends import process_registry as pr
    registry = pr.ProcessRegistry()
    monkeypatch.setattr(pr, "process_registry", registry)
    worker = pr.ProcessSession(id="proc_catalogue", command="fixture", task_id=manager.session_id,
                               owner_task_id=manager.session_id if owner == "self" else owner,
                               notify_on_complete=notify)
    registry._running[worker.id] = worker
    prompts = []

    def judge(_call, _system, prompt, _timeout):
        prompts.append(prompt)
        return '{"verdict":"wait","wait_on_session":"proc_catalogue","reason":"required; no independent work"}'

    monkeypatch.setattr(goals, "_call_goal_judge_llm", judge)
    decision = manager.evaluate_after_turn("Need catalogue result", background_processes=registry.list_sessions())
    assert ("session proc_catalogue" in prompts[0]) is (verdict == "wait")
    assert decision["verdict"] == verdict
    assert manager.evaluation_is_current()
    assert goals.load_goal(manager.session_id).waiting_on_session == (worker.id if verdict == "wait" else None)
    goals.GoalManager(manager.session_id).pause()
    assert not manager.evaluation_is_current()


def test_idle_viewer_cannot_release_replacement_barrier(manager, monkeypatch):
    observed = manager.wait_on_session("proc_catalogue").revision
    other = goals.GoalManager(manager.session_id)
    replacement = other.wait_on_session("proc_catalogue").revision
    assert observed != replacement
    monkeypatch.setattr(goals, "_session_waiting", lambda _sid: False)
    assert other.is_waiting(resuming=True, expected_revision=observed)
    assert goals.load_goal(manager.session_id).revision == replacement
    assert not other.is_waiting(resuming=True, expected_revision=replacement)
    assert goals.load_goal(manager.session_id).waiting_on_session is None
