"""Networkless lifecycle -> real request assembly with a copied profile plugin.

Only compression output and the provider response are synthetic; lifecycle dispatch,
plugin registration/validation and the turn/request code are the installed paths.
"""
from contextlib import closing
import importlib.util
import json
from copy import deepcopy
from pathlib import Path
from threading import Event, Thread, current_thread
from unittest.mock import MagicMock

import pytest

from persistence.conversation.messages import ConversationRequest, TranscriptView
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session

from tests.agent.test_notification_turn_empty_reply import loop_agent


@pytest.fixture(autouse=True)
def recovery(monkeypatch, tmp_path):
    from hermes_cli import plugins

    monkeypatch.setattr("agent.model_metadata.fetch_model_metadata", lambda *args, **kwargs: {})
    path = Path(__file__).parents[1] / "fixtures/engineering_delivery_rehydrator.py"
    spec = importlib.util.spec_from_file_location("engineering_recovery_copy", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = tmp_path / "skills/software-development/engineering-delivery/SKILL.md"
    source.parent.mkdir(parents=True)
    body = "GOVERNING_TEST_POLICY: verify before reporting done."
    source.write_text(body)
    monkeypatch.setattr(module, "EXPECTED_SOURCE", source)
    manager = plugins.PluginManager()
    # Install only the synthetic subscriber before loop_agent initializes.
    manager._discovered = manager._sweep_finished = True
    manifest = plugins.PluginManifest(name="engineering-recovery-test", version="1.0.2")
    ctx = plugins.PluginContext(manifest, manager)
    dispatch = MagicMock(return_value=json.dumps({
        "success": True, "name": module.TARGET_SKILL, "content": body,
        "_source_path": str(source),
    }))
    monkeypatch.setattr(ctx, "dispatch_tool", dispatch)
    module.register(ctx)
    unrelated = MagicMock()
    ctx.register_hook("pre_llm_call", unrelated)
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
    yield module, dispatch, unrelated, body, manager
    manager.unload()


def history():
    return [
        {"role": "user", "content": "Use the governing delivery skill."},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "skill-1", "type": "function", "function": {
                "name": "skill_view", "arguments": '{"name":"engineering-delivery"}',
            },
        }]},
        {"role": "tool", "tool_call_id": "skill-1", "tool_name": "skill_view",
         "content": json.dumps({"success": True, "name": "engineering-delivery",
                                "content": "original governing skill " * 100})},
        {"role": "assistant", "content": "Continuing the task."},
    ]


def prune(messages):
    from agent.context_compressor import ContextCompressor

    out = deepcopy(messages)
    assert ContextCompressor._demote_tool_result_at(
        out, 2, {"skill-1": ("skill_view", '{"name":"engineering-delivery"}')}, 1,
    )
    assert "[SKILL_PRUNED:" in out[2]["content"]
    return out


def wire(agent, messages, idx=-1):
    from agent.turn_context import build_api_messages

    return build_api_messages(
        agent, messages, current_turn_user_idx=idx, ext_prefetch_cache="",
        plugin_user_context="", active_system_prompt="fixed-system",
    )[0]




@pytest.mark.parametrize("in_place", [True, False])
def test_real_compaction_persists_recovery_before_request(recovery, tmp_path, in_place):
    from tests.agent.test_compression_rotation_state import _build_agent_with_db, _seed_bulk_head
    from agent.context_compressor import _skill_pruned_marker, SUMMARY_PREFIX

    module, dispatch, _unrelated, body, _manager = recovery
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, "recovery-parent", source="cli")
        _seed_bulk_head(db, "recovery-parent")
        agent = _build_agent_with_db(db, "recovery-parent")
        agent._current_turn_timestamp = 0.0
        agent._cached_system_prompt = "fixed-system"
        agent._compression_feasibility_checked = True
        agent.compression_in_place = in_place
        agent.context_compressor.compress.return_value = [
            {"role": "user", "content": SUMMARY_PREFIX + _skill_pruned_marker(module.TARGET_SKILL),
             "_compressed_summary": True},
            {"role": "assistant", "content": "persisted answer"},
        ]
        original = conversation(db, agent.session_id)
        compressed, _prompt = agent._compress_context(original, "fixed-system", force=True, task_id="same-task")
        stored = conversation(db, agent.session_id)
        assert any(body in row.get("api_content", "") or body in str(row.get("content")) for row in stored), "recovery must be durable at compression commit, not after request build"
        assert dispatch.call_count == 1
        first = wire(agent, compressed)
        reloaded = wire(agent, stored)
        # The request builder retains some private bookkeeping until provider
        # sanitization. Compare all provider-visible transcript fields here.
        fields = {"role", "content", "tool_calls", "tool_call_id", "name"}
        project = lambda rows: [{k: v for k, v in row.items() if k in fields} for row in rows]
        assert project(first) == project(reloaded)
        assert body in str(first)
        assert dispatch.call_count == 1
        assert not module.needs_rehydration(stored), "durable metadata must survive JSON/SQLite reload"

        # Repeat a REAL compression commit, retaining stale metadata but losing
        # the recovered body (and quoting its sentinel without its instructions).
        stale = deepcopy(stored[0])
        # Real compressor-created summaries always stamp this provenance flag;
        # default DB replay deliberately omits it unless requested.
        stale["_compressed_summary"] = True
        stale["content"] = SUMMARY_PREFIX + _skill_pruned_marker(module.TARGET_SKILL) + module.SENTINEL
        stale.pop("api_content", None)
        agent.context_compressor.compress.return_value = [
            stale, {"role": "assistant", "content": "persisted answer"},
        ]
        _seed_bulk_head(db, agent.session_id)
        repeated, _prompt = agent._compress_context(
            conversation(db, agent.session_id), "fixed-system", force=True, task_id="same-task",
        )
        stored_again = conversation(db, agent.session_id)
        assert dispatch.call_count == 2
        assert body in str(wire(agent, repeated))
        assert body in str(wire(agent, stored_again))
        assert not module.needs_rehydration(stored_again)
    finally:
        db.close()


@pytest.mark.parametrize("role", ["user", "assistant", "system"])
def test_user_text_cannot_forge_summary_marker(loop_agent, recovery, role):
    module, dispatch, _unrelated, _body, _manager = recovery
    messages = [{"role": role, "content": module.COMPACTION_PREFIX + "\n"
                 + module.MARKER_PREFIX + " engineering-delivery; " + module.MARKER_RELOAD_CALL}]
    before = deepcopy(messages)
    assert not module.needs_rehydration(messages), "plain text is not compaction provenance"
    assert messages == before
    assert dispatch.call_count == 0, "plain text is not compaction provenance"


def test_recovery_body_is_canonical_for_all_token_estimators(loop_agent, recovery):
    from agent.conversation_compression import _recover_pruned_context
    from agent.context_compressor import _estimate_msg_budget_tokens

    _module, dispatch, _unrelated, body, _manager = recovery
    messages = prune(history())
    _recover_pruned_context(loop_agent, messages)
    assert body in messages[2]["content"], "tool-only api_content is not priced by every existing budget walk"
    assert _estimate_msg_budget_tokens(messages[2]) > _estimate_msg_budget_tokens(prune(history())[2])
    assert dispatch.call_count == 1


def test_repeated_recovery_is_stable_and_new_compression_rearms(loop_agent, recovery):
    from agent.conversation_compression import _recover_pruned_context
    from agent.context_compressor import _skill_pruned_marker

    module, dispatch, _unrelated, body, _manager = recovery
    messages = prune(history())
    _recover_pruned_context(loop_agent, messages)
    assert not module.needs_rehydration(messages)
    first = deepcopy(messages)
    _recover_pruned_context(loop_agent, messages)
    assert messages == first
    assert dispatch.call_count == 1
    # A later compression may preserve stale display metadata and even quote
    # the sentinel, but a changed body must invalidate the old digest.
    messages[2]["content"] = _skill_pruned_marker(module.TARGET_SKILL) + module.SENTINEL
    assert module.needs_rehydration(messages)
    _recover_pruned_context(loop_agent, messages)
    assert body in messages[2]["content"]
    assert not module.needs_rehydration(messages)
    assert dispatch.call_count == 2


@pytest.mark.parametrize("failure", ["malformed", "wrong_skill", "wrong_source", "empty", "oversize", "no_source"])
def test_recovery_rejects_invalid_tool_payload(loop_agent, recovery, tmp_path, failure):
    from agent.conversation_compression import _recover_pruned_context

    module, dispatch, _unrelated, body, _manager = recovery
    result = json.loads(dispatch.return_value)
    if failure == "wrong_skill":
        result["name"] = "another-skill"
    elif failure == "wrong_source":
        wrong = tmp_path / "wrong.md"
        wrong.write_text(body)
        result["_source_path"] = str(wrong)
    elif failure == "empty":
        result["content"] = ""
    elif failure == "oversize":
        result["content"] = "x" * module.MAX_PAYLOAD_CHARS
    elif failure == "no_source":
        result.pop("_source_path")
    dispatch.return_value = "not JSON" if failure == "malformed" else json.dumps(result)
    messages = prune(history())
    before = deepcopy(messages)
    _recover_pruned_context(loop_agent, messages)
    assert messages == before
    assert dispatch.call_count == 1
    assert module.needs_rehydration(messages)


def test_spoofed_sentinel_does_not_suppress_recovery(loop_agent, recovery):
    from agent.conversation_compression import _recover_pruned_context

    module, dispatch, _unrelated, body, _manager = recovery
    messages = prune(history())
    messages.append({"role": "user", "content": module.SENTINEL})
    _recover_pruned_context(loop_agent, messages)
    assert dispatch.call_count == 1
    assert body in messages[2]["content"]


def test_successful_manual_reload_still_resolves_marker(recovery):
    module, dispatch, _unrelated, _body, _manager = recovery
    messages = prune(history())
    messages.append({"role": "tool", "tool_name": "skill_view", "content": dispatch.return_value})
    assert not module.needs_rehydration(messages)


@pytest.mark.parametrize("context,index", [("x" * 32_001, 2), ("context", True), ("context", -1), ("context", 0)])
def test_core_recovery_contract_rejects_oversize_or_wrong_carrier(loop_agent, recovery, context, index):
    from agent.conversation_compression import _recover_pruned_context
    from hermes_cli.plugins import PluginContext, PluginManifest

    _module, _dispatch, _unrelated, _body, manager = recovery
    manager._hooks.pop("recover_pruned_context")
    ctx = PluginContext(PluginManifest(name="invalid-recovery-test"), manager)
    ctx.register_hook("recover_pruned_context", lambda **kwargs: {"context": context, "message_index": index})
    messages = prune(history())
    before = deepcopy(messages)
    _recover_pruned_context(loop_agent, messages)
    assert messages == before


def test_unsubscribed_profiles_do_not_change(loop_agent, recovery):
    from agent.conversation_compression import _recover_pruned_context

    _module, dispatch, unrelated, _body, manager = recovery
    manager._hooks.pop("recover_pruned_context")
    messages = prune(history())
    before = deepcopy(messages)
    _recover_pruned_context(loop_agent, messages)
    assert messages == before
    assert dispatch.call_count == 0
    assert unrelated.call_count == 0


@pytest.mark.parametrize("same_session", [False, True])
def test_overlapping_recovery_is_gated_per_session(recovery, same_session):
    from types import SimpleNamespace

    from agent.conversation_compression import _recover_pruned_context

    _module, dispatch, _unrelated, body, _manager = recovery
    entered, release = Event(), Event()
    result = dispatch.return_value

    def blocked_first_dispatch(*args, **kwargs):
        if kwargs["session_id"] == "session-a":
            entered.set()
            assert release.wait(5), "test must release the first subscriber"
        return result

    dispatch.side_effect = blocked_first_dispatch
    first, second = prune(history()), prune(history())
    worker = Thread(target=_recover_pruned_context, args=(
        SimpleNamespace(session_id="session-a", _persist_disabled=False), first,
    ))
    worker.start()
    try:
        assert entered.wait(5), "first subscriber did not enter"
        _recover_pruned_context(SimpleNamespace(
            session_id="session-a" if same_session else "session-b",
            _persist_disabled=False,
        ), second)
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    assert body in first[2]["content"]
    assert (body in second[2]["content"]) is not same_session
    assert dispatch.call_count == (1 if same_session else 2)


@pytest.mark.parametrize("configured_timeout", [None, 0], ids=["default", "zero"])
def test_blocked_recovery_cannot_hold_compaction_or_mutate_its_result(
    recovery, tmp_path, monkeypatch, configured_timeout,
):
    from agent.context_compressor import SUMMARY_PREFIX, _skill_pruned_marker
    from agent.conversation_compression import CompressionCommitFence
    from agent import model_metadata
    from hermes_cli import plugins
    from tests.agent.test_compression_rotation_state import _build_agent_with_db, _seed_bulk_head

    module, _dispatch, unrelated, _body, manager = recovery
    manager._hooks.pop("recover_pruned_context")
    config = {"plugins": {"hook_callback_timeout": configured_timeout}} if configured_timeout is not None else {}
    monkeypatch.setattr(plugins, "load_config_readonly", lambda: config)
    monkeypatch.setattr(model_metadata, "get_model_context_length", lambda *args, **kwargs: 128_000)
    ctx = plugins.PluginContext(plugins.PluginManifest(name="blocked-recovery-test"), manager)
    fence = CompressionCommitFence()
    entered, release, mutated, finished = Event(), Event(), Event(), Event()
    admitted_at_entry = []
    second_entered = Event()

    def blocked(conversation_history):
        admitted_at_entry.append(fence.commit_in_flight)
        entered.set()
        if release.wait(8):
            conversation_history[0]["display_metadata"]["nested"]["value"] = "late mutation"
            mutated.set()
            return {"message_index": 0, "context": "late recovery"}

    def second():
        second_entered.set()
        return {"message_index": 0, "context": "second recovery"}

    ctx.register_hook("recover_pruned_context", blocked)
    ctx.register_hook("recover_pruned_context", second)

    with closing(open_persistence(profile_scope(home=tmp_path))) as db:
        seed_session(db, "blocked-recovery-parent", source="cli")
        _seed_bulk_head(db, "blocked-recovery-parent")
        agent = _build_agent_with_db(db, "blocked-recovery-parent")
        agent._current_turn_timestamp = 0.0
        agent._cached_system_prompt = "fixed-system"
        agent._compression_feasibility_checked = True
        agent.compression_in_place = True
        summary = SUMMARY_PREFIX + _skill_pruned_marker(module.TARGET_SKILL)
        agent.context_compressor.compress.return_value = [
            {"role": "user", "content": summary, "_compressed_summary": True,
             "display_metadata": {"nested": {"value": "original"}}},
            {"role": "assistant", "content": "persisted answer"},
        ]
        original = conversation(db, agent.session_id)
        outcomes = []

        def compact():
            try:
                outcomes.append(agent._compress_context(
                    original, "fixed-system", force=True, commit_fence=fence,
                ))
            finally:
                finished.set()

        worker = Thread(target=compact)
        worker.start()
        try:
            assert entered.wait(5), "recovery subscriber did not run"
            assert finished.wait(3), "a blocked recovery subscriber held the commit"
            assert admitted_at_entry == [False]
            assert not second_entered.is_set(), "later subscribers must not get a fresh budget"
        finally:
            release.set()
            worker.join(8)
        assert not worker.is_alive()
        assert mutated.wait(5), "the abandoned subscriber did not exercise its late write"
        (compressed, _prompt), = outcomes
        for rows in (compressed, conversation(db, agent.session_id)):
            assert rows[0]["content"].startswith(summary)
            assert "late recovery" not in rows[0]["content"] and "second recovery" not in rows[0]["content"]
            assert rows[0]["display_metadata"]["nested"]["value"] == "original"
        unrelated.assert_not_called()

    # Recovery's mandatory limit must not change the global zero opt-out.
    unrelated.return_value = None
    ctx.register_hook("pre_llm_call", current_thread)
    [hook_thread] = plugins.invoke_hook("pre_llm_call")
    assert (hook_thread is current_thread()) is (configured_timeout == 0)


@pytest.mark.parametrize("cancel", [True, False], ids=["cancel", "commit"])
def test_precommit_todo_fold_does_not_mutate_retained_user_row(recovery, tmp_path, monkeypatch, cancel):
    from agent import model_metadata
    from agent.context_compressor import SUMMARY_PREFIX
    from agent.conversation_compression import CompressionCommitFence
    from hermes_cli import plugins
    from tests.agent.test_compression_rotation_state import _build_agent_with_db, _seed_bulk_head

    _, _, _, _, manager = recovery
    manager._hooks.pop("recover_pruned_context")
    monkeypatch.setattr(model_metadata, "get_model_context_length", lambda *args, **kwargs: 128_000)
    ctx = plugins.PluginContext(plugins.PluginManifest(name="precommit-alias-test"), manager)
    fence = CompressionCommitFence()
    entered, release = Event(), Event()
    candidate_todo = []
    todo = "- [ ] retained todo"

    def blocked(conversation_history):
        candidate_todo.append(conversation_history[-1]["content"])
        entered.set()
        release.wait(5)
        return {"message_index": 0, "context": "recovered context"}

    ctx.register_hook("recover_pruned_context", blocked)
    with closing(open_persistence(profile_scope(home=tmp_path))) as db:
        sid = "precommit-alias-parent"
        seed_session(db, sid, source="cli")
        _seed_bulk_head(db, sid)
        seed_messages(db, sid, {"role": "user", "content": "Next question"})
        agent = _build_agent_with_db(db, sid)
        agent._current_turn_timestamp = 0.0
        agent._cached_system_prompt = "fixed-system"
        agent._compression_feasibility_checked = True
        agent.compression_in_place = True
        monkeypatch.setattr(agent._todo_store, "format_for_injection", lambda: todo)
        messages = conversation(db, sid, ConversationRequest(include_row_ids=True))
        original = deepcopy(messages)
        reply, held_user = messages[-2:]
        summary = {"role": "user", "content": SUMMARY_PREFIX + "earlier turns", "_compressed_summary": True}
        # Reuse the real user dict (including its durable metadata), but let the
        # last-reply anchor reinsert and carry the assistant row into the commit.
        agent.context_compressor.compress.side_effect = lambda rows, **kw: [summary, rows[-1]]
        outcomes = []
        worker = Thread(target=lambda: outcomes.append(agent._compress_context(
            messages, "fixed-system", force=True, commit_fence=fence,
        )), daemon=True)
        worker.start()
        try:
            assert entered.wait(5), "recovery subscriber did not run"
            assert not fence.commit_in_flight
            if cancel:
                assert fence.try_cancel_before_commit()
            held_while_blocked = deepcopy(held_user)
        finally:
            release.set()
            worker.join(8)
        assert not worker.is_alive()
        (result, prompt), = outcomes
        stored = conversation(db, sid, ConversationRequest(include_row_ids=True))
        assert candidate_todo == [f"Next question\n\n{todo}\n[End of preserved task list]"]
        assert held_while_blocked == held_user == original[-1], "todo fold leaked onto the retained input row"
        assert agent.session_id == sid
        if cancel:
            assert result is messages and messages[-1] is held_user
            assert result == stored == original
            assert prompt == "fixed-system"
        else:
            assert len(stored) == 3 and "recovered context" in stored[0]["content"]
            assert stored[-1]["content"] == result[-1]["content"] == candidate_todo[0]
            # Compaction re-sequences carried rows to new physical IDs, so test
            # the old ID's resolution and single display instead of ID equality.
            assert db.messages.resolve_active_row_id(sid, reply["_row_id"]) == stored[-2]["_row_id"]
            assert stored[-2]["timestamp"] == reply["timestamp"]
            all_rows = conversation(db, sid, ConversationRequest(view=TranscriptView.DISPLAY))
            assert sum(row["content"] == reply["content"] for row in all_rows) == 1
