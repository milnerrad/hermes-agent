"""Offline provider-boundary contract, NOT evidence of real-model obedience.

Run the real notification/admission/TurnRunner/conversation/egress path. Only
provider outputs, tool implementation and external environment are fixtures.
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gateway.config import Platform
from gateway.run_notifications import INTERNAL_NOTIFICATION_FOOTER, _mark_internal_notification
from gateway.run_turn_runner import TurnRunner
from gateway.turn_context import TurnContext
from tests.agent.test_notification_turn_empty_reply import (
    _text_response,
    loop_agent,  # shared real-agent fixture
)
from tests.gateway.test_gateway_silence_tokens import _runner
from tests.gateway.test_notification_silence_wrapper import RecordingPlatform
from agent.completion_notices.rendering import format_process_notification


async def _completion(monkeypatch, tmp_path, agent):
    runner = _runner(monkeypatch, tmp_path)
    platform = RecordingPlatform()
    runner.adapters = {Platform.TELEGRAM: platform}
    runner._delivery_adapter_for = lambda _source: platform
    runner._resolve_session_agent_runtime = lambda **_kw: ("test/model", {"api_key": "fake"})
    runner._resolve_session_reasoning_config = lambda **_kw: None
    runner._resolve_session_service_tier = lambda **_kw: None
    runner._refresh_fallback_model = lambda: None
    runner._resolve_turn_agent_config = lambda _msg, model, runtime, *, tier: {
        "model": model, "runtime": runtime, "service_tier": tier,
    }
    runner._consume_pending_native_image_paths = lambda _key: []
    runner._consume_pending_turn_sidecar_notes = lambda _key: []
    runner._get_system_prompt_for_channel = lambda *_a, **_kw: None
    runner.config.streaming = None
    runner._session_db = None
    # Test fixture deliberately leaves the production reply-anchor selector intact.
    del runner._reply_anchor_for_event
    entry = runner.session_store.get_or_create_session.return_value
    from gateway.session import SessionSource
    entry.origin = SessionSource(platform=Platform.TELEGRAM, chat_id="-1001", chat_type="group",
                                 thread_id="12345", user_id="12345", message_id="stale-human-id")
    runner.session_store._entries = {entry.session_key: entry}
    runner.session_store.has_input_owner.return_value = False
    history = [
        {"role": "user", "content": "Verify the build and report completion or a real blocker. Do not deploy."},
        {"role": "assistant", "content": "The build is running in the background."},
    ]
    runner.session_store.load_transcript.return_value = history
    events, projected = [], []

    def build_agent(**kwargs):
        agent.session_id = kwargs["session_id"]
        return agent

    async def run_agent(**kwargs):
        kwargs.pop("message_type", None)
        ctx = TurnContext(**kwargs, user_config={}, AIAgent=build_agent,
                          resolve_display_setting=lambda *_a: False, _run_still_current=lambda: True,
                          _hooks_ref=SimpleNamespace(loaded_hooks=False))
        result = TurnRunner(runner, ctx).run_sync()
        projected.append(result)
        return result

    runner._run_agent = run_agent

    async def handle(event):
        events.append(event)
        return await runner._handle_message_with_agent(event, event.source, entry.session_key, 1)

    platform.set_message_handler(handle)
    event = {"type": "completion", "session_id": "build-fixture", "session_key": entry.session_key,
             "exit_code": 1, "output": "build blocked: dependency unavailable", "command": "build",
             "message_id": "stale-human-id", "thread_id": "12345"}
    text = format_process_notification(event)
    assert text.startswith("[IMPORTANT:")
    assert await runner._inject_watch_notification(text, event) is True
    tasks = list(platform._background_tasks)
    assert tasks, "real BasePlatformAdapter admission must start the turn"
    await asyncio.wait_for(asyncio.gather(*tasks), timeout=30)
    assert len(events) == len(projected) == 1
    injected = events[0]
    assert injected.internal is True
    assert injected.text.startswith(text)
    assert injected.message_id is None and injected.source.message_id is None
    assert injected.metadata["original_trigger_message_id"] == "stale-human-id"
    assert runner._reply_anchor_for_event(injected) is None
    assert injected.source.thread_id == "12345"
    assert injected.text.count(INTERNAL_NOTIFICATION_FOOTER) == 1
    assert _mark_internal_notification(injected.text + "\n") == injected.text
    assert injected.metadata["notification_origin"] == "process_registry_synthetic"
    return platform, projected[0], agent.client.chat.completions.create


@pytest.mark.asyncio
async def test_scoped_reporting_contract_reaches_real_provider_boundary(monkeypatch, tmp_path, loop_agent):
    """RED on old footer; fixed outputs establish routing, not model compliance."""
    tool = _text_response("")
    tool.choices[0].finish_reason = "tool_calls"
    tool.choices[0].message.tool_calls = [SimpleNamespace(
        id="verify-result", type="function", function=SimpleNamespace(name="terminal", arguments='{"command":"verify fixture"}'))]
    loop_agent.valid_tool_names.add("terminal")
    loop_agent.tools.append({"type": "function", "function": {"name": "terminal", "parameters": {}}})
    dispatched = MagicMock(return_value='{"exit_code":1,"output":"dependency unavailable"}')
    monkeypatch.setattr("tools.calls.handle_function_call", dispatched)
    report = "The build is blocked: dependency unavailable. Nothing was deployed."
    loop_agent.client.chat.completions.create.side_effect = [tool, _text_response(report)]
    platform, result, api = await _completion(monkeypatch, tmp_path, loop_agent)
    dispatched.assert_called_once()
    assert api.call_count == 2
    assert platform.sent == [report]
    assert result["final_response"] == report
    wire = api.call_args_list[0].kwargs["messages"]
    notification = next(row for row in reversed(wire) if row["role"] == "user")["content"]
    assert "dependency unavailable" in notification
    assert INTERNAL_NOTIFICATION_FOOTER in notification
    assert "do not reply to any earlier chat message because of it" not in notification.lower()
    for clause in (
        "not human input, a new request, or approval", "grants no new permissions",
        "originating background task", "reconcile and verify the result",
        "continue or report already-authorized work", "unrelated earlier chat messages",
        "stale quote/reply anchors", "explicit user quiet policy", "cancellation",
        "consumed/duplicate events", "missing owner", "delivery prohibition", "NO_REPLY",
    ):
        assert clause in notification, clause
    assert "Do not deploy" in str(wire)


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", ["[SILENT]", "NO_REPLY", ""])
async def test_existing_intentional_quiet_remains_terminal(monkeypatch, tmp_path, loop_agent, reply):
    """Explicit silence is not an empty-final bug and must not be overridden."""
    loop_agent.client.chat.completions.create.side_effect = [_text_response(reply)]
    platform, result, api = await _completion(monkeypatch, tmp_path, loop_agent)
    assert api.call_count == 1
    assert platform.sent == []
    assert result["final_response"] == reply
    if not reply:
        assert result["turn_exit_reason"] == "notification_no_reply"
    assert result["messages"][-1]["content"] in {"[SILENT]", "NO_REPLY"}
