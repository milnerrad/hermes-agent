"""Offline application-level coverage of in-place Telegram delivery-ledger recovery."""

import asyncio
import threading
import time
from unittest.mock import AsyncMock

import pytest

from gateway import delivery_ledger as dl
from gateway.config import Platform
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from plugins.platforms.telegram.adapter import TelegramAdapter


@pytest.fixture
def recovery(tmp_path, monkeypatch):
    from gateway.run import GatewayRunner

    monkeypatch.setattr(dl, "_db_path", lambda: tmp_path / "state.db")
    adapter = TelegramAdapter.__new__(TelegramAdapter)
    adapter.platform = Platform.TELEGRAM
    adapter._owner_profile = "default"
    adapter._running = True
    adapter._polling_teardown_started = False
    adapter._polling_progress_accepting = True
    adapter._polling_generation = 1
    adapter._polling_progress_event = asyncio.Event()
    adapter._polling_network_error_count = 2
    adapter._polling_conflict_count = 0
    adapter._polling_conflict_recovery_generation = None
    adapter._send_path_degraded = True
    adapter._fatal_error_code = adapter._fatal_error_message = None
    adapter._fatal_error_retryable = True
    adapter._write_runtime_status_safe = lambda *a, **kw: None
    adapter.send = AsyncMock(return_value=SendResult(success=True, message_id="synthetic-ack"))
    runner = object.__new__(GatewayRunner)
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._profile_adapters = {}
    runner._active_profile_name = lambda: "default"
    runner._background_tasks = set()
    runner.session_store = None
    runner._async_session_store = type("Store", (), {
        "clear_resume_pending": AsyncMock(), "_store": None,
    })()
    adapter.gateway_runner = runner
    return adapter, runner


def record(oid="reply", *, platform="telegram", profile="default", error: str | None = "send_path_degraded"):
    dl.record_obligation(
        obligation_id=oid, session_key=f"agent:{profile}:{platform}:dm:synthetic",
        platform=platform, chat_id="synthetic", thread_id=None,
        content="synthetic final reply", adapter_profile=profile,
    )
    dl.mark_attempting(oid)
    if error is not None:
        dl.mark_failed(oid, error)


def row(oid="reply"):
    with dl._connect() as conn:
        return conn.execute(
            "SELECT state, attempts FROM delivery_obligations WHERE obligation_id=?", (oid,),
        ).fetchone()


def event(platform=Platform.TELEGRAM):
    return MessageEvent(text="synthetic", message_id="synthetic-input", source=SessionSource(
        platform=platform, chat_id="synthetic", chat_type="dm", user_id="synthetic-user",
    ))


async def drain(runner):
    while runner._background_tasks:
        await asyncio.wait_for(asyncio.gather(*list(runner._background_tasks)), 5)
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_health_edge_replays_real_failed_reply_once(recovery):
    adapter, runner = recovery
    record()
    assert adapter._record_polling_progress(1)
    # Ownership must exist before the scheduled coroutine gets its first turn.
    assert runner._background_tasks
    await drain(runner)
    assert row() == ("delivered", 1)
    assert adapter.send.await_count == 1
    assert adapter.send.call_args.kwargs["content"] == dl.RECONNECTED_MARKER + "synthetic final reply"
    runner._async_session_store.clear_resume_pending.assert_awaited_once()
    for _ in range(4):
        assert adapter._record_polling_progress(1)
    assert await runner._redeliver_failed_obligations_for_platform(Platform.TELEGRAM) == 0
    await drain(runner)
    assert adapter.send.await_count == 1


@pytest.mark.asyncio
async def test_late_mark_failed_after_empty_health_sweep_is_not_stranded(recovery, monkeypatch):
    adapter, runner = recovery
    record(error=None)
    entered, release = threading.Event(), threading.Event()
    original = dl.mark_failed

    def delayed(*args, **kwargs):
        entered.set()
        assert release.wait(5), "failed-write barrier not released"
        return original(*args, **kwargs)

    monkeypatch.setattr(dl, "mark_failed", delayed)
    finalize = asyncio.create_task(adapter._finalize_delivery_obligation(
        "reply", SendResult(success=False, error="send_path_degraded"), event(), adapter,
    ))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        assert adapter._record_polling_progress(1)
        await drain(runner)
        assert await runner._redeliver_failed_obligations_for_platform(Platform.TELEGRAM) == 0
        assert row() == ("attempting", 0)
        release.set()
        await asyncio.wait_for(finalize, 5)
        assert row() == ("delivered", 1)
        assert adapter.send.await_count == 1
        assert await runner._redeliver_failed_obligations_for_platform(Platform.TELEGRAM) == 0
        assert adapter.send.await_count == 1
    finally:
        release.set()
        await asyncio.gather(finalize, return_exceptions=True)
        await drain(runner)


@pytest.mark.asyncio
@pytest.mark.parametrize("fence", ["generation", "teardown", "degraded", "fatal", "stopped", "replaced", "cancelled"])
async def test_queued_health_replay_is_owned_and_fenced(recovery, fence):
    adapter, runner = recovery
    record()
    assert adapter._record_polling_progress(1)
    tasks = list(runner._background_tasks)
    assert tasks
    if fence == "generation":
        adapter._begin_polling_generation()
    elif fence == "teardown":
        adapter._polling_teardown_started = True
    elif fence == "degraded":
        adapter._send_path_degraded = True
    elif fence == "fatal":
        adapter._fatal_error_message = "synthetic-fatal"
    elif fence == "stopped":
        adapter._running = False
    elif fence == "replaced":
        runner.adapters = {}
    else:
        for task in tasks:
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    await asyncio.sleep(0)
    assert not runner._background_tasks
    assert row() == ("failed", 0)
    adapter.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_no_task_is_created_without_gateway_owner(recovery):
    adapter, runner = recovery
    record()
    runner._retain_background_task = None
    before = asyncio.all_tasks()
    assert adapter._record_polling_progress(1)
    assert asyncio.all_tasks() == before
    assert row() == ("failed", 0)


@pytest.mark.asyncio
async def test_concurrent_health_edges_reuse_atomic_claims(recovery):
    adapter, runner = recovery
    record()
    for _ in range(8):
        adapter._send_path_degraded = True
        assert adapter._record_polling_progress(1)
    await drain(runner)
    assert row() == ("delivered", 1)
    assert adapter.send.await_count == 1


@pytest.mark.asyncio
async def test_health_replay_preserves_ledger_isolation_and_bounds(recovery):
    adapter, runner = recovery
    record()
    record("other-profile", profile="other")
    record("other-platform", platform="slack")
    record("pid-reused")
    record("other-process")
    record("permanent", error="Forbidden: bot was blocked by the user")
    record("attempt-cap")
    record("stale")
    with dl._connect() as conn:
        conn.execute("UPDATE delivery_obligations SET owner_started_at=-123 WHERE obligation_id='pid-reused'")
        conn.execute("UPDATE delivery_obligations SET owner_pid=-123 WHERE obligation_id='other-process'")
        conn.execute("UPDATE delivery_obligations SET attempts=? WHERE obligation_id='attempt-cap'", (dl.MAX_ATTEMPTS,))
        conn.execute("UPDATE delivery_obligations SET created_at=? WHERE obligation_id='stale'", (time.time() - dl.STALE_AFTER_SECONDS - 1,))
    assert adapter._record_polling_progress(1)
    await drain(runner)
    assert row() == ("delivered", 1)
    assert adapter.send.await_count == 1
    for oid in ["other-profile", "other-platform", "pid-reused", "other-process", "permanent"]:
        assert row(oid) == ("failed", 0), oid
    assert row("attempt-cap") == ("abandoned", dl.MAX_ATTEMPTS)
    assert row("stale") == ("abandoned", 0)


@pytest.mark.asyncio
async def test_resume_clear_failure_keeps_reply_retryable(recovery):
    adapter, runner = recovery
    record()
    runner._async_session_store.clear_resume_pending.side_effect = RuntimeError("synthetic-store-unavailable")
    assert adapter._record_polling_progress(1)
    await drain(runner)
    adapter.send.assert_not_awaited()
    assert row() == ("failed", 0)
    runner._async_session_store.clear_resume_pending.side_effect = None
    adapter._send_path_degraded = True
    assert adapter._record_polling_progress(1)
    await drain(runner)
    assert row() == ("delivered", 1)


@pytest.mark.asyncio
async def test_health_replay_reports_failure_without_leaking_message(recovery, caplog):
    adapter, runner = recovery
    record()
    runner._redeliver_failed_obligations_for_platform = AsyncMock(side_effect=RuntimeError("DO-NOT-LOG-REPLY-OR-TOKEN"))
    assert adapter._record_polling_progress(1)
    await asyncio.gather(*list(runner._background_tasks), return_exceptions=True)
    await asyncio.sleep(0)
    assert not runner._background_tasks
    assert "delivery replay after polling recovery failed" in caplog.text
    assert "DO-NOT-LOG-REPLY-OR-TOKEN" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("unhealthy", ["no-progress", "degraded", "teardown", "not-accepting", "stopped", "fatal", "other-platform"])
async def test_late_failure_does_not_infer_health_from_default_false(recovery, unhealthy):
    adapter, runner = recovery
    record(error=None)
    adapter._send_path_degraded = False
    adapter._polling_progress_event.set()
    if unhealthy == "no-progress":
        adapter._polling_progress_event.clear()
    elif unhealthy == "degraded":
        adapter._send_path_degraded = True
    elif unhealthy == "teardown":
        adapter._polling_teardown_started = True
    elif unhealthy == "not-accepting":
        adapter._polling_progress_accepting = False
    elif unhealthy == "stopped":
        adapter._running = False
    elif unhealthy == "fatal":
        adapter._fatal_error_message = "synthetic-fatal"
    else:
        adapter.platform = Platform.DISCORD
        runner.adapters = {Platform.DISCORD: adapter}
    await adapter._finalize_delivery_obligation(
        "reply", SendResult(success=False, error="send_path_degraded"), event(adapter.platform), adapter,
    )
    adapter.send.assert_not_awaited()
    assert row() == ("failed", 0)


@pytest.mark.asyncio
async def test_served_nondefault_profile_health_replays_only_its_own_ledger_rows(recovery):
    adapter, runner = recovery
    adapter._owner_profile = "synthetic-specialist"
    runner.adapters = {}
    runner._profile_adapters = {"synthetic-specialist": {Platform.TELEGRAM: adapter}}
    record("specialist-reply", profile="synthetic-specialist")
    record("default-reply")
    assert adapter._record_polling_progress(1)
    await drain(runner)
    assert row("specialist-reply") == ("delivered", 1)
    assert row("default-reply") == ("failed", 0)
    assert adapter.send.await_count == 1
