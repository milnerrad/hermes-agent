"""Actual conversation lifecycle -> first provider request after compaction."""
from types import SimpleNamespace
from unittest.mock import MagicMock

from tests.agent.test_governing_skill_recovery import (
    recovery, history, prune,
)
from tests.agent.test_notification_turn_empty_reply import (
    loop_agent, _text_response,
)


def test_turn_start_pruning_recovers_before_first_provider_request(loop_agent, recovery, monkeypatch):
    module, dispatch, unrelated, body, _manager = recovery
    from agent import turn_context_compaction as tcc

    def compact(_agent, out, *_args):
        # Only the expensive compressor result is synthetic. Keep the real
        # compression admission, commit and recovery lifecycle in the path.
        _agent._compression_feasibility_checked = True
        _agent.context_compressor.compress = MagicMock(side_effect=lambda messages, **kwargs: prune(messages))
        out.messages, out.active_system_prompt = _agent._compress_context(
            out.messages, out.active_system_prompt, force=True, task_id="same-task",
        )
        out.compressed = True

    monkeypatch.setattr(tcc, "_preflight_compression", compact)
    loop_agent.client.chat.completions.create.side_effect = lambda **kw: _text_response("done")
    result = loop_agent.run_conversation("Continue delivery.", conversation_history=history(), task_id="same-task")
    assert result["final_response"] == "done"
    assert loop_agent.client.chat.completions.create.call_count == 1
    sent = loop_agent.client.chat.completions.create.call_args.kwargs["messages"]
    assert any(body in str(m.get("content")) for m in sent), "first post-compression request lost governing skill"
    assert dispatch.call_count == 1
    assert dispatch.call_args.kwargs["task_id"] is None
    assert unrelated.call_count == 1, "unrelated turn-start hooks must not rerun per request"
    assert all("api_content" not in m for m in sent)
    assert module.SENTINEL in str(sent)



def test_midturn_pruning_recovers_before_next_provider_request(loop_agent, recovery, monkeypatch):
    module, dispatch, unrelated, body, _manager = recovery
    agent = loop_agent
    agent.valid_tool_names = {"read_file"}
    agent._compression_feasibility_checked = True
    agent.context_compressor.should_compress = lambda _tokens: True

    def compressed(messages, **kwargs):
        agent.compression_enabled = False  # one actual post-tool boundary
        return prune(messages)

    agent.context_compressor.compress = MagicMock(side_effect=compressed)
    compress_call = MagicMock(wraps=agent._compress_context)
    monkeypatch.setattr(agent, "_compress_context", compress_call)

    def tool(*args, **kwargs):
        agent.compression_enabled = True  # no turn-start/pre-API compression
        return "synthetic tool result"

    tool_dispatch = MagicMock(side_effect=tool)
    monkeypatch.setattr("tools.calls.handle_function_call", tool_dispatch)
    response = _text_response("")
    response.choices[0].message.tool_calls = [SimpleNamespace(
        id="work-1", type="function", function=SimpleNamespace(
            name="read_file", arguments='{"path":"synthetic"}',
        ),
    )]
    response.choices[0].finish_reason = "tool_calls"
    agent.client.chat.completions.create.side_effect = [response, _text_response("done")]
    result = agent.run_conversation("Continue delivery.", conversation_history=history(), task_id="same-task")
    assert result["final_response"] == "done"
    assert tool_dispatch.call_count == 1
    assert compress_call.call_count == 1
    assert compress_call.call_args.kwargs["trigger"] == "post_tool"
    requests = agent.client.chat.completions.create.call_args_list
    assert len(requests) == 2
    assert body not in str(requests[0].kwargs["messages"])
    assert body in str(requests[1].kwargs["messages"]), "first post-tool compression request lost governing skill"
    assert module.SENTINEL in str(requests[1].kwargs["messages"])
    assert dispatch.call_count == 1
    assert dispatch.call_args.kwargs["task_id"] is None
    assert unrelated.call_count == 1
