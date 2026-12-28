"""Recovered busy-image inputs execute exactly once through the real follow-up consumer."""
import asyncio
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from gateway.turn_context import TurnContext
from tests.gateway import test_busy_images as image_fixtures
from tests.gateway import test_native_fifo_context_exhaustion as fifo

setup_images = image_fixtures.setup_images


@pytest.mark.asyncio
@pytest.mark.parametrize("caption", ["use these instead", ""])
async def test_unconsumed_image_drain_can_execute_followup(setup_images, caption):
    runner, agent, event, _ = setup_images
    generation = runner._begin_session_run_generation("key")
    event.text = caption
    assert (await runner._resolve_busy_steer_or_redirect(event, "key", "interrupt", agent)).redirected
    result = {"final_response": "finished first", "messages": [],
              "pending_steer": agent._drain_leftover_steer()}
    adapter = runner._delivery_adapter_for(event.source)
    from gateway.platforms.base import BasePlatformAdapter
    adapter.get_pending_message = BasePlatformAdapter.get_pending_message.__get__(adapter)
    pending_event, pending = await runner._run_agent_drain_pending(
        result, adapter, event.source, "key", run_generation=generation,
    )
    assert pending_event is event and pending is None
    ctx = TurnContext(
        source=event.source, session_id="session", session_key="key",
        run_generation=generation, history=[], _status_thread_metadata={},
        result_holder=[result], context_prompt="",
    )
    runner._run_agent_deliver_first_response = AsyncMock()
    runner._decide_image_input_mode = lambda **kwargs: "native"
    runner._session_key_for_source = lambda source: "key"
    runner._pinned_channel_inputs = lambda *args, **kwargs: (None, event.source)
    runner._persist_prompt_pins = AsyncMock()
    runner._intake_adapter_for = lambda source: None
    runner._refresh_agent_cache_message_count = AsyncMock()
    runner._run_agent = AsyncMock(return_value={"final_response": "saw original pixels", "messages": []})
    followup = await runner._run_agent_queued_followup(ctx, adapter, pending, pending_event, result, result, None)
    assert followup["final_response"] == "saw original pixels"
    assert runner._run_agent.await_count == 1
    from gateway.run_turn_runner import TurnRunner
    call = runner._run_agent.await_args.kwargs
    assert call["inbound_message_id"] == event.message_id
    assert call["message_type"] == event.message_type
    assert call["session_key"] == "key" and call["run_generation"] == generation
    ctx.message = call["message"]
    turn = TurnRunner(runner, ctx)
    parts = turn._native_image_run_message()
    assert image_fixtures.pixel_colors(parts) == [(255, 0, 0), (0, 0, 255)]
    assert "the old reference" in ctx.message
    if caption:
        assert caption in ctx.message
    else:
        assert "use these instead" not in ctx.message
    assert turn._native_image_run_message() == ctx.message
    assert not adapter._pending_messages and not runner._session_state("key").conversation.queued_events


@pytest.mark.asyncio
async def test_unconsumed_request_burst_recovers_only_original_events(setup_images):
    runner, agent, first, _ = setup_images
    second = replace(first, text="second photo", message_id="second-photo")
    agent._executing_tools = False
    agent._model_request_active.set()
    assert (await runner._resolve_busy_steer_or_redirect(first, "key", "interrupt", agent)).redirected
    assert (await runner._resolve_busy_steer_or_redirect(second, "key", "interrupt", agent)).redirected
    result = {"final_response": "fatal request error", "failed": True,
              "pending_steer": agent._drain_leftover_steer()}
    adapter = runner._delivery_adapter_for(first.source)
    from gateway.platforms.base import BasePlatformAdapter
    adapter.get_pending_message = BasePlatformAdapter.get_pending_message.__get__(adapter)
    pending_event, _ = await runner._run_agent_drain_pending(result, adapter, first.source, "key")
    recovered = [pending_event]
    next_up = adapter._pending_messages.get("key")
    if next_up is not None:
        recovered.append(next_up)
    recovered.extend(runner._session_state("key").conversation.queued_events)
    assert len(recovered) == 2, [(item.message_id, item.text) for item in recovered]
    assert recovered[0] is first and recovered[1] is second


@pytest.mark.asyncio
@pytest.mark.parametrize("exhausted", [False, True])
async def test_render_metadata_is_not_input_but_identical_authored_text_survives(setup_images, exhausted):
    from gateway.platforms.base import BasePlatformAdapter
    from gateway.platforms.event import MessageEvent

    runner, agent, first, _ = setup_images
    second = replace(first, text="second photo", message_id="second-photo")
    authored = "[Additional user correction]"
    agent._executing_tools = False
    agent._model_request_active.set()
    assert (await runner._resolve_busy_steer_or_redirect(first, "key", "interrupt", agent)).redirected
    assert agent.redirect(authored)
    assert (await runner._resolve_busy_steer_or_redirect(second, "key", "interrupt", agent)).redirected
    leftover = agent._drain_leftover_steer()
    assert any(authored in part.get("text", "") for part in leftover.content())
    result = {"final_response": "finished", "pending_steer": leftover}
    adapter = runner._delivery_adapter_for(first.source)
    adapter.get_pending_message = BasePlatformAdapter.get_pending_message.__get__(adapter)
    if exhausted:
        anchor = MessageEvent(text="already queued", source=first.source, message_id="anchor")
        runner._defer_past_exhaustion_reset(result, adapter, first.source, "key", anchor)
        assert adapter._pending_messages["key"] is anchor
        recovered = list(runner._session_state("key").conversation.queued_events)
    else:
        event, _ = await runner._run_agent_drain_pending(result, adapter, first.source, "key")
        recovered = [event]
        next_up = adapter._pending_messages.get("key")
        if next_up is not None:
            recovered.append(next_up)
        recovered.extend(runner._session_state("key").conversation.queued_events)
    assert len(recovered) == 3
    assert recovered[0] is first and recovered[2] is second
    assert recovered[1].text == authored
    assert not recovered[1].allow_gateway_control  # literal steer, never interpreted as a command


@pytest.mark.asyncio
@pytest.mark.parametrize("settlement", ["exhausted", "evicted"])
async def test_image_burst_survives_failed_settlement_without_a_pending_head(setup_images, settlement):
    from gateway.platforms.base import BasePlatformAdapter

    runner, agent, first, _ = setup_images
    second = replace(first, text="", message_id="second-photo")
    adapter = runner._delivery_adapter_for(first.source)
    adapter.get_pending_message = BasePlatformAdapter.get_pending_message.__get__(adapter)
    for event in (first, second):
        assert (await runner._resolve_busy_steer_or_redirect(event, "key", "interrupt", agent)).redirected
    if settlement == "exhausted":
        result = {"compression_exhausted": True, "pending_steer": agent._drain_leftover_steer()}
        assert await runner._run_agent_drain_pending(result, adapter, first.source, "key") == (None, None)
    else:
        # The agent accepted the images too late even for its final drain.
        runner._agent_cache["key"] = (agent, None)
        steer = runner._take_steer_before_eviction("key", first.source)
        runner._queue_steer_after_eviction("key", first.source, steer)
    assert adapter._pending_messages["key"] is first
    overflow = runner._session_state("key").conversation.queued_events
    assert len(overflow) == 1 and overflow[0] is second
    assert agent._drain_leftover_steer() is None


@pytest.mark.asyncio
async def test_refusal_requeues_existing_fifo_before_late_album(setup_images):
    from gateway.platforms.base import BasePlatformAdapter
    from gateway.platforms.event import MessageEvent

    runner, agent, album, _ = setup_images
    adapter = runner._delivery_adapter_for(album.source)
    adapter.get_pending_message = BasePlatformAdapter.get_pending_message.__get__(adapter)
    head = MessageEvent(text="first", source=album.source)
    tail = MessageEvent(text="next", source=album.source)
    runner._enqueue_fifo("key", head, adapter)
    runner._enqueue_fifo("key", tail, adapter)
    assert (await runner._resolve_busy_steer_or_redirect(album, "key", "interrupt", agent)).redirected
    result = {"failure_reason": "content_policy_blocked", "pending_steer": agent._drain_leftover_steer()}
    assert await runner._run_agent_drain_pending(result, adapter, album.source, "key") == (None, None)
    assert adapter._pending_messages["key"] is head
    overflow = runner._session_state("key").conversation.queued_events
    assert len(overflow) == 2 and overflow[0] is tail and overflow[1] is album


native_fifo = fifo.native


def _late_burst(source):
    from gateway.platforms.base import get_image_cache_dir
    from gateway.platforms.event import MessageEvent, MessageType
    from PIL import Image

    photos = []
    for color, caption in (("red", "first caption"), ("blue", "")):
        path = get_image_cache_dir() / f"{color}.png"
        Image.new("RGB", (3, 2), color).save(path)
        photos.append(MessageEvent(source=source, message_type=MessageType.PHOTO, text=caption,
                                   media_urls=[str(path)], media_types=["image/png"], message_id=color))
    authored = MessageEvent(source=source, text="[Additional user correction]", message_id="typed")
    return [photos[0], authored, photos[1]]


def _input(event):
    return (event.message_id, event.text, event.message_type, tuple(event.media_types),
            tuple(Path(path).read_bytes() for path in event.media_urls))


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["interrupt", "steer"])
@pytest.mark.parametrize("settlement", ["exhausted", "refused", "evicted", "live"])
async def test_busy_burst_needs_an_executable_owner(native_fifo, monkeypatch, mode, settlement):
    """An independent inbound task cannot infer the running admission's waiter from its own context."""
    from gateway.run_runtime import recover_profile_native_sessions
    from gateway.session_authority import SessionAuthority, initialize_session_authority
    from gateway.session_ingress import admit_message, busy_acceptance, executing_admission
    from gateway.session_ingress_context import native_callback
    from gateway.session_results import admission_result, execution_result
    from hermes_constants import get_hermes_home
    from tests.fixtures.storage_seed import seed_messages

    runner, adapter, source = native_fifo.runner, native_fifo.adapter, native_fifo.source
    opener, receipt = await fifo._admit(native_fifo, "opening")  # only the old owner parks scheduling
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="replacement")
    monkeypatch.setattr(SessionAuthority, "_schedule", fifo._REAL_SCHEDULE)
    monkeypatch.setenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", "false")
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda: {"agent": {"image_input_mode": "native"}})
    monkeypatch.setattr(runner, "_effective_busy_input_mode", lambda source: mode)
    monkeypatch.setattr(runner, "_effective_busy_text_mode", lambda source: "interrupt")
    monkeypatch.setattr(runner, "_session_has_compression_in_flight", AsyncMock(return_value=False))
    key = runner._session_key_for_source(source)
    agent = image_fixtures.bare_agent()
    agent._supports_active_turn_redirect = True
    burst = _late_burst(source)
    expected = [_input(item) for item in burst]
    started, release = asyncio.Event(), asyncio.Event()
    executed, buffered, owners = [], [], []
    live = settlement == "live"

    async def turn(event, source, session_key, run_generation):
        captured = execution_result.get()
        if event.message_id != opener.message_id:
            executed.append(_input(event))
            captured["result"] = {"messages": [], "final_response": "answered"}
            return "answered"
        owners.append((event._admission_id, event._adapter_drains_after))
        runner._session_state(session_key).turn.agent = agent
        runner._agent_cache[session_key] = (agent, "sig")
        started.set()
        await release.wait()
        if live:
            buffered.append(agent._drain_leftover_steer())
            captured["result"] = {"messages": [], "final_response": "done"}
            return "done"
        entry = runner.session_store.lookup_by_session_key(session_key)
        sid = entry.session_id
        result = {"messages": [], "failed": True, "final_response": "failed"}
        if settlement == "exhausted":
            result["compression_exhausted"] = True
        else:
            result["failure_reason"] = "content_policy_blocked"
        if settlement != "evicted":  # otherwise even the last agent drain missed the burst
            result["pending_steer"] = agent._drain_leftover_steer()
        captured["result"] = result
        await runner._run_agent_drain_pending(result, adapter, source, session_key, run_generation=run_generation)
        if settlement == "exhausted":
            await runner._hmwa_compression_exhaustion_reset(result, "failed", entry, session_key, source, event=event)
        else:
            seed_messages(authority.persistence, sid, {"role": "user", "content": event.text})
            await runner._hmwa_retain_content_policy_refused_turn(sid, session_key, source=source, event=event)
        return "failed"

    monkeypatch.setattr(runner, "_handle_message_with_agent", turn)
    tasks = []
    if live:
        with native_callback(runner, opener, get_hermes_home()):
            tasks.append(asyncio.create_task(admit_message(authority, opener)))
    else:
        assert await recover_profile_native_sessions(runner, authority) == {receipt.ref.session_id: "ready"}
    try:
        await asyncio.wait_for(started.wait(), 5)
        assert owners == [(receipt.admission_id, live)]
        assert not executing_admission.get()
        for item in burst:
            # Wait for FIFO admission OR a redirect, never for the opening turn to finish.
            accepted = asyncio.get_running_loop().create_future()
            token = busy_acceptance.set(accepted)
            try:
                with native_callback(runner, item, get_hermes_home()):
                    task = asyncio.create_task(runner._hm_authority_admission(item, source, key, False))
            finally:
                busy_acceptance.reset(token)
            tasks.append(task)
            done, _ = await asyncio.wait({task, accepted}, timeout=5, return_when=asyncio.FIRST_COMPLETED)
            assert done
            if task.done():
                assert task.result() == (True, None)
    finally:
        release.set()
        await asyncio.wait_for(asyncio.gather(*tasks), 10)
    await asyncio.gather(*(state.task for state in authority.sessions.values() if state.task))
    saved = admission_result(authority.persistence, receipt.admission_id)["result"]
    assert not adapter._pending_messages and not runner._session_state(key).conversation.queued_events
    assert not saved.get("pending_steer")
    assert agent._drain_leftover_steer() is None
    if live:
        assert not executed
        assert image_fixtures.pixel_colors(buffered[0].content()) == [(255, 0, 0), (0, 0, 255)]
    else:
        assert key not in runner._agent_cache
        assert executed == expected
        sid = runner.session_store.lookup_by_session_key(key).session_id
        assert (sid != receipt.ref.session_id) == (settlement == "exhausted")
        rows = authority.persistence.admissions.list(session_id=sid, pending_only=False)
        assert [(row.request_id, row.status, row.outcome) for row in rows if row.admission_id != receipt.admission_id] == [
            (item.message_id, "terminal", "completed") for item in burst
        ]


@pytest.mark.asyncio
async def test_image_decode_cannot_transfer_to_another_admission_on_the_same_agent(setup_images, monkeypatch):
    from gateway import busy_images

    runner, agent, event, _ = setup_images
    turn = runner._session_state("key").turn
    turn.event = replace(event, message_id="opening")
    turn.event._admission_id = "live"
    turn.event._adapter_drains_after = True
    prepared, release = asyncio.Event(), asyncio.Event()
    prepare = busy_images.prepare_image_steer
    loop = asyncio.get_running_loop()

    def hold(*args):
        payload = prepare(*args)
        loop.call_soon_threadsafe(prepared.set)
        asyncio.run_coroutine_threadsafe(release.wait(), loop).result(timeout=5)
        return payload

    monkeypatch.setattr(busy_images, "prepare_image_steer", hold)
    task = asyncio.create_task(runner._resolve_busy_steer_or_redirect(event, "key", "interrupt", agent))
    try:
        await asyncio.wait_for(prepared.wait(), 5)
        turn.event = replace(event, message_id="next")
        turn.event._admission_id = "recovered"
    finally:
        release.set()
    outcome = await task
    assert outcome.effective_mode == "queue" and not outcome.redirected
    assert agent._drain_leftover_steer() is None
