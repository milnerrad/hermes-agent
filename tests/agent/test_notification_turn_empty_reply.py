"""Regression tests for the machinery-turn empty-reply quiet exit (#139299).

Empty responses on machinery turns (``internal_notification``, ``process_complete``,
``async_delegation_complete`` display kind) end the turn quietly: no nudge, no
paid retries, no provider switch, no ``(empty)`` sentinel; the turn is closed with
the ``[SILENT]`` row so the next human prompt is not merged into the notice.
Ordinary turns and machinery turns where the model already ran a tool keep the
full ladder.
"""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import turn_empty_response as ter


def _agent():
    a = MagicMock()
    a.model = "test/model"
    a.provider = "test"
    a._current_streamed_assistant_text = ""
    a._has_content_after_think_block.return_value = False
    a._strip_think_blocks.side_effect = lambda t: t or ""
    a._last_content_with_tools = None
    a._thinking_prefill_retries = 2
    a._fallback_chain = None
    a._empty_content_retries = 0
    a._emit_diagnostic_status = MagicMock()
    a._buffer_diagnostic_status = MagicMock()
    a._flush_status_buffer = MagicMock()
    a._build_assistant_message = MagicMock(return_value={"role": "assistant", "content": ""})
    # MagicMock.getattr(foo, "bar", False) returns a truthy child mock unless
    # the attribute is explicitly set to a falsy value.  The real AIAgent
    # object never auto-creates these attributes.
    a._post_tool_empty_retried = False
    a._response_was_previewed = False
    return a


def _assistant_msg():
    return SimpleNamespace(reasoning=None, reasoning_content=None, reasoning_details=None)


def _empty_response():
    choice = SimpleNamespace(message=_assistant_msg(), finish_reason="stop")
    choice.message.content = ""
    choice.message.tool_calls = None
    return SimpleNamespace(choices=[choice], model="test/model", usage=None)


def _text_response(text):
    response = _empty_response()
    response.choices[0].message.content = text
    return response


@pytest.fixture
def loop_agent(monkeypatch):
    from run_agent import AIAgent

    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
    agent.client = MagicMock()
    agent.client.chat.completions.create.side_effect = lambda **_kwargs: _empty_response()
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.tool_delay = 0
    agent.compression_enabled = False
    agent.save_trajectories = False
    monkeypatch.setattr("tools.calls.handle_function_call", MagicMock(return_value="unused"))
    monkeypatch.setattr("agent.retry_utils.jittered_backoff", lambda *_args, **_kwargs: 0)
    monkeypatch.setattr("agent.turn_empty_response.interruptible_backoff_sleep", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(agent, "_persist_session", MagicMock())
    monkeypatch.setattr(agent, "_save_trajectory", MagicMock())
    monkeypatch.setattr(agent, "_cleanup_task_resources", MagicMock())
    return agent


def _recover(agent, messages, **kwargs):
    return ter.recover_empty_response(
        agent,
        _assistant_msg(),
        None,
        "stop",
        final_response="",
        messages=messages,
        api_messages=[],
        conversation_history=[],
        active_system_prompt="sys",
        api_call_count=1,
        turn_exit_reason=None,
        preflight_compression_blocked=False,
        **kwargs,
    )


def _completed_tool_round():
    return [
        {"role": "user", "content": "Run the background task."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "terminal", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "content": "Process exited successfully.", "tool_call_id": "call_1"},
    ]


class TestNotificationTurnLoop:
    def test_review_record_update_empty_gets_notification_recovery_instruction(self, loop_agent, monkeypatch):
        """Doctor sequence: human answer, internal review, record update, empty final.

        Scripted provider outputs verify routing/instructions, not real model obedience.
        """
        loop_agent.valid_tool_names.add("patch")
        loop_agent.tools.append({"type": "function", "function": {"name": "patch", "parameters": {}}})
        tool_response = _empty_response()
        tool_response.choices[0].finish_reason = "tool_calls"
        tool_response.choices[0].message.tool_calls = [SimpleNamespace(
            id="review_record", type="function",
            function=SimpleNamespace(name="patch", arguments='{"path":"review.md","old_string":"pending","new_string":"reviewed"}'),
        )]
        update = MagicMock(return_value='{"success":true,"verified":true}')
        monkeypatch.setattr("tools.calls.handle_function_call", update)
        loop_agent.client.chat.completions.create.side_effect = [
            tool_response, _empty_response(), _text_response("[SILENT]"),
        ]
        result = loop_agent.run_conversation(
            "Async review complete; update the review record.",
            conversation_history=[
                {"role": "user", "content": "Review my Doctor report."},
                {"role": "assistant", "content": "The Doctor report is healthy."},
            ],
            persist_user_display_kind="internal_notification",
        )
        update.assert_called_once()
        assert loop_agent.client.chat.completions.create.call_count == 3
        recovery_wire = loop_agent.client.chat.completions.create.call_args_list[2].kwargs["messages"]
        tool_result, separator, instruction = recovery_wire[-1]["content"].partition("\n\n")
        assert tool_result == '{"success":true,"verified":true}'
        assert separator
        assert "[SILENT]" in instruction
        assert "completed successfully" in instruction
        assert "nothing user-visible" in instruction
        assert "Do not apologize" in instruction
        assert "not delivered to the user" in instruction
        assert "failure" in instruction and "unfinished" in instruction
        assert "meaningful new information" in instruction
        assert [row["role"] for row in recovery_wire[-3:]] == ["user", "assistant", "tool"]
        assert recovery_wire[-2]["tool_calls"][0]["id"] == recovery_wire[-1]["tool_call_id"]
        assert result["final_response"] == "[SILENT]"
        assert result["turn_exit_reason"] != ter.NOTIFICATION_NO_REPLY_EXIT
        rows = result["messages"]
        assert [row["role"] for row in rows] == ["user", "assistant", "user", "assistant", "tool", "assistant"]
        assert rows[-2]["content"] == tool_result
        assert loop_agent._empty_response_retry_hint is None

        loop_agent.client.chat.completions.create.side_effect = [_text_response("No new findings.")]
        next_result = loop_agent.run_conversation("Any new findings?", conversation_history=rows)
        next_wire = loop_agent.client.chat.completions.create.call_args.kwargs["messages"]
        assert next_wire[-1]["content"] == "Any new findings?"
        assert all(instruction not in str(row.get("content")) for row in next_wire)
        assert next_result["final_response"] == "No new findings."

    @pytest.mark.parametrize(
        ("display_kind", "prompt"),
        [
            ("process_complete", "[process completed] Background task finished."),
            ("internal_notification", "[kanban] Board updated."),
        ],
    )
    def test_machinery_empty_reply_exits_without_nudge(self, loop_agent, display_kind, prompt):
        result = loop_agent.run_conversation(
            prompt,
            conversation_history=_completed_tool_round(),
            persist_user_display_kind=display_kind,
        )

        assert loop_agent.client.chat.completions.create.call_count == 1
        assert result["final_response"] == ""
        assert result["turn_exit_reason"] == "notification_no_reply"
        provider_messages = loop_agent.client.chat.completions.create.call_args.kwargs["messages"]
        assert all(
            "You just executed tool calls but returned an empty response."
            not in str(message.get("content") or "")
            for message in provider_messages
        )

    def test_announced_tool_call_without_payload_is_recovered_not_silenced(self, loop_agent):
        """finish_reason="tool_calls" with no tool calls is a dropped action, not "nothing to add":
        the turn keeps the recovery ladder and the model's follow-up is delivered."""
        def respond(**_kwargs):
            if loop_agent.client.chat.completions.create.call_count == 1:
                dropped = _empty_response()
                dropped.choices[0].finish_reason = "tool_calls"
                return dropped
            return _text_response("did the thing")

        loop_agent.client.chat.completions.create.side_effect = respond
        result = loop_agent.run_conversation(
            "[process completed] Background task finished.",
            conversation_history=_completed_tool_round(),
            persist_user_display_kind="process_complete",
        )

        assert loop_agent.client.chat.completions.create.call_count == 2
        assert result["final_response"] == "did the thing"
        assert result.get("turn_exit_reason") != "notification_no_reply"

    def test_human_turn_empty_reply_still_retries(self, loop_agent):
        loop_agent.run_conversation(
            "What happened?",
            conversation_history=_completed_tool_round(),
        )

        assert loop_agent.client.chat.completions.create.call_count > 1

    def test_next_human_turn_is_not_merged_into_the_quiet_notice(self, loop_agent):
        notice = "[process completed] Background task finished."
        first = loop_agent.run_conversation(
            notice,
            conversation_history=_completed_tool_round(),
            persist_user_display_kind="process_complete",
        )
        assert first["turn_exit_reason"] == "notification_no_reply"

        # The quiet exit must leave the notice answered in the transcript; otherwise the
        # pre-call repair merges the next human prompt into the notice row.
        loop_agent.client.chat.completions.create.side_effect = lambda **_kwargs: _text_response("Sure.")
        second = loop_agent.run_conversation("now do X", conversation_history=first["messages"])

        wire = loop_agent.client.chat.completions.create.call_args.kwargs["messages"]
        assert wire[-1]["role"] == "user"
        assert wire[-1]["content"] == "now do X"
        assert [m["role"] for m in wire[-3:]] == ["user", "assistant", "user"]
        assert wire[-3]["content"] == notice

        rows = [m for m in second["messages"] if m.get("role") == "user"]
        assert rows[-1]["content"] == "now do X"
        assert rows[-1].get("display_kind") is None
        assert rows[-2]["content"] == notice
        assert rows[-2].get("display_kind") == "process_complete"


class TestNotificationRecoveryProvenance:
    def test_legacy_projected_notification_nudge_is_not_human_compaction_intent(self):
        from agent.context_compressor import ContextCompressor
        from agent.conversation_compression import _is_real_user_message

        # Older releases appended a synthetic user row; SessionDB could drop its private flag.
        projected = {"role": "user", "content": ter._EMPTY_NOTIFICATION_TOOL_RESPONSE_NUDGE}
        assert ContextCompressor._is_synthetic_compression_user_turn(projected)
        assert not _is_real_user_message(projected)

    @pytest.mark.parametrize("suffix", [" please explain", "\nHuman follow-up"])
    def test_notification_nudge_prefix_is_not_compaction_scaffolding(self, suffix):
        from agent.context_compressor import ContextCompressor
        from agent.conversation_compression import _is_real_user_message

        row = {"role": "user", "content": ter._EMPTY_NOTIFICATION_TOOL_RESPONSE_NUDGE + suffix}
        assert not ContextCompressor._is_synthetic_compression_user_turn(row)
        assert _is_real_user_message(row)

    @pytest.mark.parametrize("kind", ["internal_notification", "process_complete", "async_delegation_complete"])
    def test_post_tool_notification_requires_model_decision_not_auto_quiet_exit(self, kind, monkeypatch):
        monkeypatch.setattr(ter, "interruptible_backoff_sleep", lambda *_args, **_kwargs: None)
        agent = _agent()
        messages = [
            {"role": "user", "content": "review", "display_kind": kind},
            {"role": "tool", "content": "record updated"},
        ]
        original = deepcopy(messages)
        assert not ter._notification_turn_without_tool_round(messages)
        verdict = _recover(agent, messages)
        assert verdict.action == "continue"
        assert verdict.turn_exit_reason != ter.NOTIFICATION_NO_REPLY_EXIT
        assert agent._empty_response_retry_hint == ter._EMPTY_NOTIFICATION_TOOL_RESPONSE_NUDGE
        assert messages == original
        assert verdict.final_response is None
        assert agent._post_tool_empty_retried is True
        # A second empty keeps retries/fallback, not an implicit success or second nudge.
        agent._empty_response_retry_hint = None  # Response intake consumed the first hint.
        verdict = _recover(agent, messages)
        assert verdict.action == "continue"
        assert verdict.turn_exit_reason != ter.NOTIFICATION_NO_REPLY_EXIT
        assert agent._empty_content_retries == 1
        assert messages == original
        assert agent._empty_response_retry_hint is None

    @pytest.mark.parametrize("kind", [None, "background_result", "human"])
    @pytest.mark.parametrize("text", [
        "[internal_notification] Review complete.",
        "[process completed] Update records.",
        None,
    ])
    def test_human_or_unknown_kind_keeps_exact_legacy_nudge(self, kind, text):
        from agent.conversation_loop import _EMPTY_TOOL_RESPONSE_NUDGE

        if text is None:
            text = ter._EMPTY_NOTIFICATION_TOOL_RESPONSE_NUDGE
        messages = [
            {"role": "user", "content": "earlier notice", "display_kind": "internal_notification"},
            {"role": "assistant", "content": "[SILENT]"},
            {"role": "user", "content": text, "display_kind": kind},
            {"role": "tool", "content": "result"},
        ]
        agent = _agent()
        original = deepcopy(messages)
        verdict = _recover(agent, messages)
        assert verdict.action == "continue"
        assert messages == original
        assert agent._empty_response_retry_hint == _EMPTY_TOOL_RESPONSE_NUDGE == (
            "You just executed tool calls but returned an empty response. Please process the tool "
            "results above and continue with the task."
        )


class TestNotificationTurnDetection:
    def test_notification_with_nudge_row_as_user_injection_is_not_detected(self):
        """The model replied with text, then the user sent a follow-up message:
        that follow-up is the message the next turn answers, not a notification."""
        messages = [
            {"role": "user", "content": "[process completed]", "display_kind": "process_complete"},
            {"role": "assistant", "content": "got it"},
            {"role": "user", "content": "now do X"},
        ]
        assert ter._notification_turn_without_tool_round(messages) is False


class TestNotificationQuietExit:
    @pytest.mark.parametrize(
        "display_kind", ["internal_notification", "process_complete", "async_delegation_complete"]
    )
    def test_quiet_exit_closes_the_turn_with_the_silence_row(self, display_kind):
        agent = _agent()
        messages = [{"role": "user", "content": "[notice]", "display_kind": display_kind}]
        verdict = _recover(agent, messages)
        assert verdict.action == "break"
        assert verdict.turn_exit_reason == ter.NOTIFICATION_NO_REPLY_EXIT
        # One closing assistant row, the same marker a deliberate no-reply leaves on a human
        # turn; never the "(empty)" failure sentinel.
        assert [m["role"] for m in messages] == ["user", "assistant"]
        assert messages[-1]["content"] == ter.MACHINERY_NO_REPLY_ROW == "[SILENT]"
        assert messages[-1]["display_kind"] == "hidden"
        assert not messages[-1].get("_empty_terminal_sentinel")
        assert not messages[-1].get("_empty_recovery_synthetic")

    def test_notification_turn_with_tool_mid_task_not_quiet_exit(self):
        """A model that acted on a notification with a tool call is mid-task;
        _notification_turn_without_tool_round is False, so the quiet exit path
        is skipped. The post-tool nudge fires instead (verdict is 'continue'
        with the nudge queued as a request-only hint; the transcript is untouched)."""
        agent = _agent()
        agent._last_content_with_tools = "mid-task reply"
        agent._last_content_tools_all_housekeeping = False
        messages = [
            {"role": "user", "content": "[process completed]", "display_kind": "process_complete"},
            {
                "role": "assistant",
                "content": "mid-task reply",
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "x", "arguments": "{}"}}],
            },
            {"role": "tool", "content": "result", "tool_call_id": "call_1"},
        ]
        verdict = _recover(agent, messages)
        # Should not exit via notification_no_reply.
        assert verdict.turn_exit_reason != ter.NOTIFICATION_NO_REPLY_EXIT
        # Post-tool nudge fired: verdict is "continue" and the nudge rides the next request only.
        assert verdict.action == "continue"
        assert agent._empty_response_retry_hint == ter._EMPTY_NOTIFICATION_TOOL_RESPONSE_NUDGE
        assert len(messages) == 3


class TestNotificationNoReplyExitConstant:
    def test_constant_is_importable_and_stable(self):
        assert ter.NOTIFICATION_NO_REPLY_EXIT == "notification_no_reply"


class TestResponseFiltersNotificationNoReply:
    def test_notification_no_reply_with_empty_text_is_intentional_silence(self):
        from gateway.response_filters import is_intentional_silence_agent_result

        agent_result = {"failed": False, "turn_exit_reason": ter.NOTIFICATION_NO_REPLY_EXIT}
        assert is_intentional_silence_agent_result(agent_result, "") is True
        assert is_intentional_silence_agent_result(agent_result, " ") is True

    def test_notification_no_reply_with_non_empty_text_is_not_silence(self):
        from gateway.response_filters import is_intentional_silence_agent_result

        agent_result = {"failed": False, "turn_exit_reason": ter.NOTIFICATION_NO_REPLY_EXIT}
        assert is_intentional_silence_agent_result(agent_result, "got it") is False

    def test_notification_no_reply_failed_turn_is_not_silence(self):
        from gateway.response_filters import is_intentional_silence_agent_result

        agent_result = {"failed": True, "turn_exit_reason": ter.NOTIFICATION_NO_REPLY_EXIT}
        assert is_intentional_silence_agent_result(agent_result, "") is False

    def test_ordinary_empty_response_exhausted_is_not_notification_silence(self):
        """An empty_response_exhausted turn with no text and no silence
        marker is not intentional silence -- it falls through to normal
        delivery."""
        from gateway.response_filters import is_intentional_silence_agent_result

        agent_result = {"failed": False, "turn_exit_reason": "empty_response_exhausted"}
        # "(empty)" is not a LIVE_GATEWAY_SILENT_MARKERS entry; it reaches
        # delivery through the empty-response path, not silence.
        assert is_intentional_silence_agent_result(agent_result, "(empty)") is False
        # But with the [SILENT] marker it IS silence (unrelated to notification path).
        assert is_intentional_silence_agent_result(agent_result, "[SILENT]") is True

    def test_notification_no_reply_none_result_is_not_silence(self):
        from gateway.response_filters import is_intentional_silence_agent_result

        assert is_intentional_silence_agent_result(None, "") is False
