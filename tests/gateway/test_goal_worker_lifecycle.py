"""Diagnostic only: ordinary catalogue dependency, no real model/worker/transport."""
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock
import asyncio
import pytest
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.run import GatewayRunner
from gateway.session import SessionEntry, build_session_key
from gateway import run_notifications as rn
from hermes_cli.goals import manager as goals
from terminal_backends import process_registry as pr
from tests.gateway.test_goal_continuation_drain import _DrainProbeAdapter, _slack_thread_source


@pytest.mark.asyncio
async def test_parked_goal_pauses_after_bounded_refusal(tmp_path, monkeypatch):
    db = goals._acquire_session_db(str(tmp_path))
    monkeypatch.setattr(goals, '_get_session_db', lambda: db)
    src = _slack_thread_source()
    key = build_session_key(src)
    sid = 'catalogue-fixture'
    entry = SessionEntry(session_key=key, session_id=sid, created_at=datetime.now(),
                         updated_at=datetime.now(), platform=Platform.SLACK, chat_type='channel')
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.SLACK: PlatformConfig(enabled=True, token='fixture')})
    runner.session_store = MagicMock()
    runner.session_store.get_or_create_session.return_value = entry
    runner.session_store._generate_session_key.return_value = key
    adapter = _DrainProbeAdapter()
    runner.adapters = {Platform.SLACK: adapter}
    runner._defer_goal_status_notice_after_delivery = AsyncMock()
    runner._load_background_notifications_mode = lambda: 'concise'
    runner._send_watcher_message = AsyncMock()
    runner._enqueue_process_completion_notification = AsyncMock(return_value=False)
    runner._launching_turn_active = AsyncMock(return_value=False)
    registry = pr.ProcessRegistry()
    monkeypatch.setattr(pr, 'process_registry', registry)
    worker = pr.ProcessSession(id='proc_catalogue', command='catalogue fixture',
                               owner_task_id=sid, task_id=sid, session_key=key,
                               notify_on_complete=True, parent_session_id=sid)
    registry._running[worker.id] = worker
    seen = []
    def judge(_goal, response, **kwargs):
        seen.append(response)
        if response == 'Need catalogue worker result before proceeding':
            assert any(x['session_id'] == worker.id for x in kwargs['background_processes'])
            return 'wait', 'explicit dependency', False, {'session_id': worker.id}, False
        return 'done', 'catalogue result reviewed', False, None, False
    monkeypatch.setattr(goals, 'judge_goal', judge)
    try:
        goals.GoalManager(sid).set('Catalogue sample colours')
        assert registry.is_session_waiting(worker.id)
        await runner._post_turn_goal_continuation(session_entry=entry, source=src,
            final_response='Need catalogue worker result before proceeding')
        assert goals.load_goal(sid).waiting_on_session == worker.id
        assert key not in adapter._pending_messages
        # Deterministic exit at the registry boundary; no real process spawned.
        worker.exited = True
        worker.exit_code = 0
        worker.output_buffer = 'Catalogue ready'
        registry._running.pop(worker.id)
        registry._finished[worker.id] = worker
        assert not registry.is_session_waiting(worker.id)
        async def no_sleep(*args, **kwargs):
            pass
        monkeypatch.setattr(asyncio, 'sleep', no_sleep)
        await runner._watch_process({'session_id': worker.id, 'check_interval': 1,
            'platform': 'slack', 'chat_id': src.chat_id, 'session_key': key,
            'notify_on_complete': True, 'parent_session_id': sid})
        # Existing policy: finite retry and human notice rather than authorisation bypass.
        assert runner._enqueue_process_completion_notification.await_count == rn._MAX_COMPLETION_INJECTION_ATTEMPTS
        runner._send_watcher_message.assert_awaited_once()
        assert key not in adapter._pending_messages
        persisted = goals.load_goal(sid)
        print(f'worker exited; admission refusals={runner._enqueue_process_completion_notification.await_count}; '
              f'notices={runner._send_watcher_message.await_count}; judge_calls={len(seen)}; '
              f'goal={persisted.status}; wait={persisted.waiting_on_session}; turns={persisted.turns_used}')
        # Fails if no recovery owner can resume the parked work without a new human event.
        assert persisted.status == 'paused'
        assert persisted.waiting_on_session is None
        assert 'refused' in persisted.paused_reason
    finally:
        db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario, expected", [("required", 0), ("independent", 2), ("foreign", 2)])
async def test_required_worker_avoids_redundant_continuations(tmp_path, monkeypatch, scenario, expected):
    import json
    from gateway.platforms.event import MessageEvent
    from tests.gateway.test_completion_admission import drain
    db = goals._acquire_session_db(str(tmp_path))
    monkeypatch.setattr(goals, "_get_session_db", lambda: db)
    src = _slack_thread_source()
    key = build_session_key(src)
    sid = "catalogue-fixture"
    entry = SessionEntry(session_key=key, session_id=sid, created_at=datetime.now(),
                         updated_at=datetime.now(), platform=Platform.SLACK, chat_type="channel")
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.SLACK: PlatformConfig(enabled=True, token="fixture")})
    runner.session_store = MagicMock()
    runner.session_store.get_or_create_session.return_value = entry
    runner.session_store._generate_session_key.return_value = key
    adapter = _DrainProbeAdapter()
    runner.adapters = {Platform.SLACK: adapter}
    runner._defer_goal_status_notice_after_delivery = AsyncMock()
    registry = pr.ProcessRegistry()
    monkeypatch.setattr(pr, "process_registry", registry)
    worker = pr.ProcessSession(id="proc_catalogue", command="catalogue fixture", owner_task_id=sid if scenario != "foreign" else "foreign",
                               task_id=sid, session_key=key, notify_on_complete=True, parent_session_id=sid)
    registry._running[worker.id] = worker
    completed = False
    continuations = []
    def reply(_call, _system, prompt, _timeout):
        if completed or len(continuations) >= 2:
            return json.dumps({"verdict": "done", "reason": "catalogue reviewed"})
        if scenario == "required" and "session proc_catalogue" in prompt:
            return json.dumps({"verdict": "wait", "wait_on_session": worker.id, "reason": "required result; no independent work"})
        return json.dumps({"verdict": "continue", "reason": "next step"})
    monkeypatch.setattr(goals, "_call_goal_judge_llm", reply)
    async def handler(event):
        if event.text.startswith("[Continuing toward your standing goal]"):
            continuations.append(event.text)
        await runner._post_turn_goal_continuation(session_entry=entry, source=src,
            final_response="Need catalogue worker result before proceeding" if scenario == "required" else "Independent work remains")
        return "fixture reply"
    adapter.set_message_handler(handler)
    try:
        goals.GoalManager(sid).set("Catalogue sample colours")
        await adapter.handle_message(MessageEvent(text="start fixture", source=src))
        await drain(adapter)
        # On the installed base the missing PID hides the required target, so two actual
        # adapter-dispatched synthetic continuations run before the stub returns DONE.
        assert len(continuations) == expected
        if scenario == "required":
            assert goals.load_goal(sid).waiting_on_session == worker.id
            worker.exited = True
            worker.exit_code = 0
            worker.output_buffer = "Catalogue ready"
            registry._running.pop(worker.id)
            registry._finished[worker.id] = worker
            completed = True
            # Existing result-turn adapter path; no second goal-generated wake.
            await adapter.handle_message(MessageEvent(text="Catalogue result", source=src, internal=True))
            await drain(adapter)
        assert goals.load_goal(sid).status == "done"
    finally:
        await drain(adapter)
        db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["success", "lost_ack", "paused", "continue"])
async def test_worker_completion_native_receipt(tmp_path, monkeypatch, scenario):
    """Real native FIFO/receipt and drain, synthetic worker exit and model replies only."""
    from gateway.platforms.event import MessageEvent
    from gateway.session_automation import completion_admission
    from tests.gateway.test_native_redelivery_after_restart import _gateway, _restart, _settled
    from tests.waiting import async_wait_until

    runner, adapter, sent, calls = await _gateway(tmp_path, monkeypatch)
    authority = await _restart(runner)
    monkeypatch.setattr(goals, "_get_session_db", lambda: authority.persistence)
    source = adapter.build_source(chat_id="42", chat_type="dm", user_id="42", thread_id="T1")
    await adapter.handle_message(MessageEvent(text="Catalogue", source=source, message_id="human"))
    await _settled(adapter, sent, calls, want=lambda: "the answer" in sent)
    key = runner.session_store._generate_session_key(source)
    sid = runner.session_store.peek_session_id(key)
    registry = pr.ProcessRegistry()
    monkeypatch.setattr(pr, "process_registry", registry)
    worker = pr.ProcessSession(id="proc_catalogue", command="catalogue fixture", owner_task_id=sid,
                               task_id=sid, session_key=key, notify_on_complete=True, parent_session_id=sid)
    registry._running[worker.id] = worker
    judged = []

    def judge(_goal, response, **kwargs):
        judged.append(response)
        if len(judged) == 1:
            return "wait", "required result", False, {"session_id": worker.id}, False
        if scenario == "continue" and len(judged) < 4:
            return "continue", "catalogue has remaining entries", False, None, False
        return "done", "reviewed catalogue", False, None, False

    monkeypatch.setattr(goals, "judge_goal", judge)
    mgr = goals.GoalManager(sid)
    mgr.set("Catalogue sample colours")
    assert not mgr.evaluate_after_turn("Need catalogue", background_processes=goals.gather_background_processes(
        owner_task_id=sid))["should_continue"]
    assert goals.load_goal(sid).waiting_on_session == worker.id
    if scenario == "paused":
        mgr.pause()
    worker.exited, worker.exit_code, worker.output_buffer = True, 0, "Catalogue ready"
    registry._running.pop(worker.id)
    registry._finished[worker.id] = worker
    watcher = {"session_id": worker.id, "check_interval": 0, "platform": "telegram", "chat_id": source.chat_id,
               "thread_id": source.thread_id, "chat_type": source.chat_type, "session_key": key,
               "notify_on_complete": True, "parent_session_id": sid}
    event = runner._build_process_completion_event(watcher, worker, worker.id)
    monkeypatch.setattr(rn, "jittered_backoff", lambda *a, **k: 0)
    runner._completion_notification_batch_window = 0
    runner._send_watcher_message = AsyncMock()
    real_enqueue = runner._enqueue_process_completion_notification
    attempts = []

    async def enqueue(text, evt):
        result = await real_enqueue(text, evt)
        attempts.append(result)
        return False if scenario == "lost_ack" else result

    monkeypatch.setattr(runner, "_enqueue_process_completion_notification", enqueue)
    calls.clear()
    try:
        await asyncio.wait_for(runner._watch_process(watcher), 10)
        await async_wait_until(lambda: (completion_admission(runner, event) or {}).get("status") == "terminal")
        drain_task = next(iter(authority.sessions.values())).task
        if drain_task is not None:
            await asyncio.wait_for(asyncio.shield(drain_task), 10)
        row = completion_admission(runner, event)
        assert row is not None and row["status"] == "terminal"
        expected_calls = 3 if scenario == "continue" else 1
        assert len(calls) == expected_calls and "Catalogue ready" in calls[0]
        if scenario == "continue":
            assert all("Continuing toward your standing goal" in call for call in calls[1:])
            assert not adapter._pending_messages
        assert attempts[0] is True
        assert len(attempts) == (rn._MAX_COMPLETION_INJECTION_ATTEMPTS if scenario == "lost_ack" else 1)
        runner._send_watcher_message.assert_not_awaited()
        runner._completion_deliveries_delivered.clear()
        await real_enqueue("Catalogue ready", event)
        assert completion_admission(runner, event)["admission_id"] == row["admission_id"]
        assert len(authority.persistence.admissions.list(session_id=sid, pending_only=False)) == expected_calls + 1
        assert len(calls) == expected_calls
        persisted = goals.load_goal(sid)
        assert persisted is not None
        assert persisted.status == ("paused" if scenario == "paused" else "done")
        assert len(judged) == (1 if scenario == "paused" else expected_calls + 1)
    finally:
        await runner._cancel_process_completion_batch_tasks()
        for session in list(authority.sessions.values()):
            if session.task is not None and not session.task.done():
                await asyncio.wait_for(asyncio.shield(session.task), 10)
        runner.session_store.close_all_db_handles()
