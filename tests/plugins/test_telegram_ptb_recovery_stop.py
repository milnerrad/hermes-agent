"""Exercise installed PTB Updater start/stop with a synthetic Bot, never a transport."""

import asyncio
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("telegram")
from telegram.ext import ExtBot, Updater

from gateway.config import Platform
from plugins.platforms.telegram import adapter as mod


def adapter():
    a = mod.TelegramAdapter.__new__(mod.TelegramAdapter)
    a.platform = Platform.TELEGRAM
    a._fatal_error_code = a._fatal_error_message = None
    a._fatal_error_retryable = True
    a._notify_fatal_error = AsyncMock()
    a._go_fatal_network = AsyncMock()
    return a


async def start_updater(*, cleanup_hangs=False, polling_hangs=False):
    first_poll = asyncio.Event()
    cleanup_entered = asyncio.Event()
    release = asyncio.Event()
    calls = []
    bot = MagicMock(spec=ExtBot)
    bot.initialize = AsyncMock()
    bot.shutdown = AsyncMock()
    bot.delete_webhook = AsyncMock()
    sent_update = False

    async def get_updates(**kwargs):
        nonlocal sent_update
        calls.append(kwargs)
        if kwargs.get("timeout") == timedelta(0):
            cleanup_entered.set()
            if cleanup_hangs:
                await release.wait()
        else:
            first_poll.set()
            await asyncio.sleep(0.01)
            if not sent_update:
                sent_update = True
                return [SimpleNamespace(update_id=4242)]
        return []

    bot.get_updates = AsyncMock(side_effect=get_updates)
    updater = Updater(bot, asyncio.Queue())
    await updater.initialize()
    # A long real polling-loop interval models the first stop await not quiescing;
    # unlike a hanging get_updates action, PTB does not detach this await on stop_event.
    await updater.start_polling(timeout=10, poll_interval=60 if polling_hangs else 0, bootstrap_retries=0)
    await asyncio.wait_for(first_poll.wait(), 2)
    update = await asyncio.wait_for(updater.update_queue.get(), 2)
    assert isinstance(update, SimpleNamespace)
    assert update.update_id == 4242
    assert updater._last_update_id == 4243
    if polling_hangs:
        await asyncio.sleep(0.03)
    return updater, calls, cleanup_entered, release


async def settle(updater, release):
    release.set()
    if updater.running:
        await updater.stop()
    poll = getattr(updater, "_Updater__polling_task", None)
    if poll is not None:
        await asyncio.wait_for(asyncio.gather(poll, return_exceptions=True), 2)
    # Let the deadline-abandoned stop coroutine finish and release PTB's lock.
    await asyncio.sleep(0.03)
    await updater.shutdown()


@pytest.mark.asyncio
async def test_network_recovery_skips_actual_ptb_hung_receipt_not_polling(monkeypatch):
    a = adapter()
    updater, calls, entered, release = await start_updater(cleanup_hangs=True)
    original = updater._Updater__polling_cleanup_cb
    assert original.__name__ == "_get_updates_cleanup"
    assert original.__module__ == "telegram.ext._updater"
    monkeypatch.setattr(mod, "_UPDATER_STOP_TIMEOUT", 0.06)
    try:
        assert await a._stop_updater_or_go_fatal(SimpleNamespace(updater=updater), "network-recovery")
        a._go_fatal_network.assert_not_awaited()
        assert not entered.is_set()
        assert all(c["timeout"] != timedelta(0) for c in calls)
        assert updater._Updater__polling_cleanup_cb is None
        assert not updater.running
        # The same Updater resumes its offset, and a NEW PTB cleanup callback is installed.
        assert updater._last_update_id == 4243
        await updater.start_polling(timeout=10, bootstrap_retries=0, drop_pending_updates=False)
        await asyncio.sleep(0.02)
        assert any(c["offset"] == 4243 for c in calls)
        assert updater._Updater__polling_cleanup_cb is not original
    finally:
        await settle(updater, release)


@pytest.mark.asyncio
async def test_hung_poll_still_hits_stop_deadline(monkeypatch):
    a = adapter()
    updater, _, entered, release = await start_updater(polling_hangs=True)
    monkeypatch.setattr(mod, "_UPDATER_STOP_TIMEOUT", 0.06)
    try:
        assert not await a._stop_updater_or_go_fatal(SimpleNamespace(updater=updater), "network-recovery")
        a._go_fatal_network.assert_awaited_once()
        assert not entered.is_set(), "poll wait and receipt wait must be distinguished"
    finally:
        await settle(updater, release)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["conflict-retry", "ordinary-stop"])
async def test_conflict_and_ordinary_teardown_keep_actual_receipt(mode):
    a = adapter()
    updater, calls, entered, release = await start_updater()
    try:
        if mode == "ordinary-stop":
            await updater.stop()
        else:
            assert await a._stop_updater_or_go_fatal(SimpleNamespace(updater=updater), mode)
        assert entered.is_set()
        assert any(c["timeout"] == timedelta(0) for c in calls)
    finally:
        await settle(updater, release)


@pytest.mark.asyncio
async def test_hung_conflict_receipt_retains_bounded_fatal_behavior(monkeypatch):
    a = adapter()
    updater, _, entered, release = await start_updater(cleanup_hangs=True)
    monkeypatch.setattr(mod, "_UPDATER_STOP_TIMEOUT", 0.06)
    try:
        assert not await a._stop_updater_or_go_fatal(SimpleNamespace(updater=updater), "conflict-retry")
        assert entered.is_set()
        a._go_fatal_network.assert_awaited_once()
    finally:
        await settle(updater, release)


@pytest.mark.asyncio
@pytest.mark.parametrize("callback_state", ["absent", "changed"])
async def test_private_callback_drift_falls_back_without_erasing_new_behavior(monkeypatch, callback_state):
    a = adapter()
    updater, _, _, release = await start_updater()
    callback = AsyncMock()
    updater._Updater__polling_cleanup_cb = callback if callback_state == "changed" else None
    try:
        assert await a._stop_updater_or_go_fatal(SimpleNamespace(updater=updater), "network-recovery")
        if callback_state == "changed":
            callback.assert_awaited_once()
    finally:
        await settle(updater, release)


@pytest.mark.asyncio
@pytest.mark.parametrize("replace_callback", [False, True])
async def test_cancelled_stop_restores_only_its_own_callback(monkeypatch, replace_callback):
    a = adapter()
    updater, _, _, release = await start_updater()
    original = updater._Updater__polling_cleanup_cb
    waiting = asyncio.Event()
    forever = asyncio.Event()
    successor = AsyncMock()

    async def blocked_httpd_stop():
        waiting.set()
        await forever.wait()

    monkeypatch.setattr(Updater, "_stop_httpd", lambda self: blocked_httpd_stop())
    monkeypatch.setattr(mod, "_UPDATER_STOP_TIMEOUT", 1)
    pending_before = asyncio.all_tasks()
    task = asyncio.create_task(a._stop_updater_or_go_fatal(SimpleNamespace(updater=updater), "network-recovery"))
    try:
        await asyncio.wait_for(waiting.wait(), 2)
        assert updater._Updater__polling_cleanup_cb is not original
        if replace_callback:
            updater._Updater__polling_cleanup_cb = successor
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.sleep(0.02)
        assert updater._Updater__polling_cleanup_cb is (successor if replace_callback else original)
        assert not [t for t in asyncio.all_tasks() - pending_before if not t.done()]
    finally:
        forever.set()
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        # stop() already set running=False before its HTTPD step; finish the real poll explicitly.
        updater._Updater__polling_task_stop_event.set()
        await settle(updater, release)
