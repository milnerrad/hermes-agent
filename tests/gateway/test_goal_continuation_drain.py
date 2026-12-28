"""Regression: /goal continuations enqueued via the adapter FIFO are drained
automatically — no extra user message required (#47699).

Issue #47699 reported that a Slack ``/goal`` continuation could be enqueued by
``_post_turn_goal_continuation`` → ``_enqueue_fifo`` (adapter pending slot) but
never consumed until the next real inbound message woke the session.

On the current tree the continuation is enqueued while the adapter's
``_process_message_background`` frame is still live (the runner hook runs
inside ``self._message_handler(event)``), so the adapter's in-band pending
drain — and, for late arrivals, the finally-block late-arrival drain — spawns
the follow-up turn without user input.  These tests pin that contract from the
adapter dispatch layer down, so a future refactor that moves the goal hook
after the drain (or changes FIFO key derivation) fails loudly instead of
silently stalling goal loops on messaging gateways.
"""

from __future__ import annotations

import asyncio

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource, build_session_key


class _DrainProbeAdapter(BasePlatformAdapter):
    """Minimal concrete adapter that records deliveries."""

    def __init__(self) -> None:
        super().__init__(PlatformConfig(enabled=True, token="x"), Platform.SLACK)
        self.sent: list[str] = []

    async def start(self):  # pragma: no cover - unused
        pass

    async def stop(self):  # pragma: no cover - unused
        pass

    async def connect(self):  # pragma: no cover - unused
        pass

    async def disconnect(self):  # pragma: no cover - unused
        pass

    async def get_chat_info(self, chat_id):  # pragma: no cover - unused
        return {}

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent.append(content)

        class _R:
            success = True
            message_id = "m1"

        return _R()

    async def send_typing(self, chat_id, metadata=None):
        pass


def _slack_thread_source() -> SessionSource:
    return SessionSource(
        platform=Platform.SLACK,
        user_id="U1",
        chat_id="C1",
        user_name="tester",
        chat_type="channel",
        thread_id="1718600000.000100",
    )


CONTINUATION_TEXT = "[Continuing toward your standing goal]\nGoal: ship it"


@pytest.fixture()
def hermes_home(tmp_path, monkeypatch):
    from pathlib import Path

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))

    from hermes_cli.goals import manager as goals
    goals._DB_CACHE.clear()
    # Pre-warm the SessionDB cache from this sync (non-loop) context so the
    # async tests' GoalManager.set() never races the bounded loop-thread
    # bootstrap window on loaded CI runners (goal silently not persisted →
    # continuation never enqueued; flaked on main run 33455779041).
    goals._get_session_db()
    yield home
    goals._DB_CACHE.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize('change', ['edit', 'revert', 'pause-resume', 'replace', 'wait', 'none'])
async def test_goal_revision_during_notice(tmp_path, monkeypatch, change):
    """An edit between commit and enqueue needs a current successor, not a stale pin."""
    from unittest.mock import AsyncMock

    from hermes_cli.goals import manager as goals
    from tests.gateway.test_native_redelivery_after_restart import _gateway, _restart, _settled

    runner, adapter, sent, calls = await _gateway(tmp_path, monkeypatch)
    authority = await _restart(runner)
    monkeypatch.setattr(goals, '_get_session_db', lambda: authority.persistence)
    source = adapter.build_source(chat_id='42', chat_type='dm', user_id='42', thread_id='T1')
    try:
        await adapter.handle_message(MessageEvent(text='Catalogue', source=source, message_id='human'))
        await _settled(adapter, sent, calls, want=lambda: 'the answer' in sent)
        key = runner.session_store._generate_session_key(source)
        entry = runner.session_store.lookup_by_session_key(key)
        sid = entry.session_id
        goals.GoalManager(sid).set('Original')
        monkeypatch.setattr(goals, 'judge_goal', lambda *a, **k: ('continue', 'more', False, None, False))
        observed = []

        async def change_at_notice(*args, **kwargs):
            other = goals.GoalManager(sid)
            observed.append(other.state.revision)
            if change in ('edit', 'revert'):
                other.edit('Updated', expected_title='Original')
                if change == 'revert':
                    other.edit('Original', expected_title='Updated')
            elif change == 'pause-resume':
                other.pause()
                other.resume()
            elif change == 'replace':
                other.set('Original')
            elif change == 'wait':
                other.wait_for_seconds(60)

        monkeypatch.setattr(runner, '_defer_goal_status_notice_after_delivery', change_at_notice)
        await runner._post_turn_goal_continuation(session_entry=entry, source=source, final_response='partial')
        assert len(observed) == 1
        state = goals.load_goal(sid)
        assert (state.revision == observed[0]) == (change == 'none')
        if change in ('pause-resume', 'replace', 'wait'):
            assert key not in adapter._pending_messages
            return
        wake = adapter._pending_messages[key]
        assert wake._goal_continuation_pin == (key, sid, state.revision)
        assert state.turns_used == 1
        assert f'Goal: {state.goal}\n' in wake.text
        # A second judgment refreshes the same waiting slot instead of stacking prompts.
        monkeypatch.setattr(runner, '_defer_goal_status_notice_after_delivery', AsyncMock())
        await runner._post_turn_goal_continuation(session_entry=entry, source=source, final_response='more')
        latest = goals.load_goal(sid)
        assert latest.turns_used == 2 and latest.revision != state.revision
        assert adapter._pending_messages[key] is wake and not runner._overflow_queue(key)
        assert wake._goal_continuation_pin == (key, sid, latest.revision)
    finally:
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize("edit,expected", [
    ("add check tags", ["check dates", "check titles", "check tags"]),
    ("remove 1", ["check titles"]),
    ("remove all", []),
])
async def test_goal_add_replaces_only_the_exact_waiting_decision(tmp_path, monkeypatch, edit, expected):
    from gateway.session_authority import admission_row
    from gateway.session_automation import goal_wake_pin
    from gateway.session_ingress import executing_admission
    from hermes_cli.goals import manager as goals
    from tests.gateway.test_native_redelivery_after_restart import _gateway, _restart, _settled

    runner, adapter, sent, calls = await _gateway(tmp_path, monkeypatch)
    authority = await _restart(runner)
    monkeypatch.setattr(goals, '_get_session_db', lambda: authority.persistence)
    source = adapter.build_source(chat_id='42', chat_type='dm', user_id='42', thread_id='T1')
    try:
        await adapter.handle_message(MessageEvent(text='Catalogue', source=source, message_id='human'))
        await _settled(adapter, sent, calls, want=lambda: 'the answer' in sent)
        key = runner._session_key_for_source(source)
        entry = runner.session_store.lookup_by_session_key(key)
        sid = entry.session_id
        manager = goals.GoalManager(sid)
        manager.set('Original')
        manager.add_subgoal('check dates')
        manager.add_subgoal('check titles')
        monkeypatch.setattr(goals, 'judge_goal', lambda *a, **k: ('continue', 'more', False, None, False))
        monkeypatch.setattr(authority, '_schedule', lambda ref: None)  # inspect before claim
        admissions = authority.persistence.admissions
        token = executing_admission.set(True)
        try:
            await runner._post_turn_goal_continuation(session_entry=entry, source=source, final_response='partial')
        finally:
            executing_admission.reset(token)
        old, = admissions.list(session_id=sid)
        assert goal_wake_pin(admission_row(old)) == (key, sid, goals.load_goal(sid).revision)
        await runner._handle_goal_command(MessageEvent(text=f'/goal {edit}', source=source))
        current = goals.load_goal(sid)
        assert current is not None
        successor, = admissions.list(session_id=sid)
        assert goal_wake_pin(admission_row(successor)) == (key, sid, current.revision)
        assert admissions.get(admission_id=old.admission_id).outcome == 'cancelled'
        assert current.subgoals == expected
        for criterion in ('check dates', 'check titles', 'check tags'):
            assert (criterion in successor.payload['text']) == (criterion in expected)
        assert current.turns_used == 1 and key not in adapter._pending_messages

        # Same round, but a different intervening write: never revive that stale decision.
        goals.GoalManager(sid).wait_for_seconds(60)
        await runner._handle_goal_command(MessageEvent(text='/goal add check page count', source=source))
        remaining, = admissions.list(session_id=sid)
        assert remaining.admission_id == successor.admission_id
        updated = goals.load_goal(sid)
        assert updated is not None and updated.subgoals[-1] == 'check page count'

        # A different owner can replace the goal while removal is in flight.
        # Refuse the stale edit; don't acknowledge it or clobber the new goal.
        remove = goals.GoalManager.remove_subgoal

        def replace_before_save(stale, index):
            goals.GoalManager(sid).set('Replacement')
            return remove(stale, index)

        monkeypatch.setattr(goals.GoalManager, 'remove_subgoal', replace_before_save)
        answer = await runner._handle_goal_command(MessageEvent(text='/goal remove 1', source=source))
        fresh = goals.load_goal(sid)
        assert fresh is not None and fresh.goal == 'Replacement'
        assert 'Goal changed' in answer
        assert [r.admission_id for r in admissions.list(session_id=sid)] == [successor.admission_id]
    finally:
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_fifo_enqueued_continuation_is_drained_without_new_user_message():
    """A continuation placed in the adapter pending slot during the handler
    frame (exactly what _post_turn_goal_continuation does via _enqueue_fifo)
    must start a second turn automatically."""
    adapter = _DrainProbeAdapter()
    src = _slack_thread_source()
    key = build_session_key(src)
    handled: list[str] = []

    async def handler(event):
        handled.append(event.text)
        if len(handled) == 1:
            # Mirror the runner's goal hook: enqueue the synthetic
            # continuation into the adapter FIFO while this frame is live.
            cont = MessageEvent(
                text=CONTINUATION_TEXT,
                message_type=MessageType.TEXT,
                source=src,
            )
            adapter._pending_messages[key] = cont
        return f"reply-{len(handled)}"

    adapter.set_message_handler(handler)
    event = MessageEvent(text="do the thing", message_type=MessageType.TEXT, source=src)

    await adapter._process_message_background(event, key)
    # The in-band drain hands off to a fresh task (#17758); let it run.
    for _ in range(40):
        # Wait for the SENDS, not just the handler calls: the delivery
        # ledger hops to worker threads around each send, so the handler
        # can return while reply-2's send is still in flight.
        if len(adapter.sent) >= 2:
            break
        await asyncio.sleep(0.05)

    assert handled == ["do the thing", CONTINUATION_TEXT], (
        "goal continuation was enqueued but never drained — "
        "a user nudge would be required (#47699)"
    )
    assert adapter.sent == ["reply-1", "reply-2"]
    # The drain task must have released the session guard when the chain ended.
    for _ in range(40):
        if key not in adapter._active_sessions:
            break
        await asyncio.sleep(0.05)
    assert key not in adapter._active_sessions
