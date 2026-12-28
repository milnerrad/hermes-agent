"""Exhaustion must retain the owner while background obligations remain.

Offline contracts over real GatewayRunner/SessionAuthority/SQLite and adapter admission.
Only the model turn and transport send are substituted. No proposed handoff API is mocked.
"""
import asyncio

import pytest

from agent.subagents import background as delegation
from gateway.platforms.event import MessageEvent
from gateway.session_authority import admission_row
from gateway.session_contract import SessionRef
from persistence.conversation.sessions import SessionLineageKind
from persistence.core.errors import AuthorityRefusal
from persistence.workers.executions import WorkerKind, WorkerStatus
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.test_native_fifo_context_exhaustion import _admit, native  # noqa: F401


async def _owner(native):
    _, receipt = await _admit(native, "Review both artifacts; SAVE only, do not activate.")
    db = native.authority.persistence
    claimed = admission_row(db.admissions.claim(epoch=native.authority.epoch, session_id=receipt.ref.session_id))
    assert isinstance(claimed, dict)
    assert claimed["admission_id"] == receipt.admission_id
    db.admissions.settle(epoch=native.authority.epoch, admission_id=receipt.admission_id,
                         generation=claimed["generation"], outcome="completed")
    route = native.runner.session_store._generate_session_key(native.source)
    return receipt.ref.session_id, route


async def _reset(native, route, runner=None):
    runner = runner or native.runner
    entry = runner.session_store.lookup_by_session_key(route)
    return await runner._hmwa_compression_exhaustion_reset(
        {"compression_exhausted": True}, "context exhausted", entry, route, native.source)


def _observe_owners(native, monkeypatch):
    # A generic fail-closed veto must not masquerade as a successful ownership walk.
    lookup = native.runner._lookup_completion_owner
    proofs = []

    async def observe(pin, current, route):
        result = await lookup(pin, current, route)
        verdict, owner, _ = result
        proofs.append((pin, current, verdict, owner))
        return result

    monkeypatch.setattr(native.runner, "_lookup_completion_owner", observe)
    return proofs


def _worker(native, owner):
    worker = owner + "-reviewer"
    seed_session(native.authority.persistence, worker, "subagent", parent_session_id=owner,
                 lineage_kind=SessionLineageKind.DELEGATE)
    return worker


def _result(route, owner, name, *, dispatched=False):
    # Persist the original owner on dispatch, not just on the delivery-time dictionary.
    evt = {"type": "async_delegation", "session_key": route, "delegation_id": name,
           "parent_session_id": owner, "summary": "Review evidence: " + name,
           "status": "completed", "dispatched_at": 1.0}
    if not dispatched:
        delegation._persist_dispatch(evt)
    delivery = delegation._persist_completion(evt, {"status": "completed", "summary": evt["summary"],
                                                   "artifact": "reports/" + name + ".md"})
    assert delivery == "pending"
    return evt


def _saved_owner(authority, name):
    record = authority.persistence.coordination.get_delegation_route(delegation_id=name)
    assert record is not None
    return record.parent_session_id


@pytest.mark.asyncio
async def test_active_delegation_prevents_automatic_exhaustion_reset(native):
    old, route = await _owner(native)
    delegation._persist_dispatch({"delegation_id": "active", "session_key": route,
                                  "parent_session_id": old, "dispatched_at": 1.0})
    response, kept = await _reset(native, route)
    assert kept.session_id == old, "active review would lose its original owner"
    assert native.runner.session_store.peek_session_id(route) == old
    assert "automatically reset" not in response.lower()
    assert "handoff" in response.lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("pin_child", [False, True])
@pytest.mark.parametrize("claimed", [False, True])
async def test_completed_result_retains_owner_until_processed(native, pin_child, claimed):
    old, route = await _owner(native)
    pin = _worker(native, old) if pin_child else old
    _result(route, pin, "completed")
    if claimed:
        delegation.claim_completion_delivery("completed", "delivery-claim")
    response, kept = await _reset(native, route)
    assert kept.session_id == old
    assert _saved_owner(native.authority, "completed") == pin
    row = delegation.get_durable_delegation("completed")
    assert row is not None
    assert row["result"] and row["delivery_state"] == "pending"
    assert row["delivery_attempts"] == int(claimed)


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["queued", "processing"])
async def test_admitted_result_is_protected_queued_and_while_current_then_releases(native, monkeypatch, phase):
    from gateway.session_results import execution_result
    old, route = await _owner(native)
    evt = _result(route, old, "admitted")
    assert await native.runner._deliver_async_delegation_group([evt]) is True
    assert delegation.get_durable_delegation("admitted")["delivery_state"] == "delivered"
    queued = [admission_row(r) for r in native.authority.persistence.admissions.list(session_id=old)]
    assert len(queued) == 1
    if phase == "queued":
        assert (await _reset(native, route))[1].session_id == old
    seen = []

    async def processing(event, source, session_key, run_generation):
        assert event.internal
        response, kept = await _reset(native, route)
        seen.append(kept.session_id)
        execution_result.get()["result"] = {"final_response": "review processed", "messages": []}
        return "review processed"

    monkeypatch.setattr(native.runner, "_handle_message_with_agent", processing)
    await native.authority._drain(SessionRef(native.authority.profile_id, old))
    assert seen == [old]
    row = admission_row(native.authority.persistence.admissions.get(admission_id=queued[0]["admission_id"]))
    assert row is not None
    assert (row["status"], row["outcome"]) == ("terminal", "completed")
    assert (await _reset(native, route))[1].session_id != old


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["running", "finished", "queued", "held", "checkpoint", "receipt"])
async def test_background_process_work_prevents_rotation(native, monkeypatch, phase):
    import json
    from hermes_constants import get_hermes_home
    from terminal_backends import process_registry as processes
    from agent.completion_notices.awaiting import take_ready, release
    from gateway.session_exhaustion import _process_pins
    old, route = await _owner(native)
    registry = processes.ProcessRegistry()
    monkeypatch.setattr(processes, "process_registry", registry)
    job = processes.ProcessSession(id="proc_review", command="offline fixture", owner_task_id=old,
                                   session_key=route, parent_session_id=old, notify_on_complete=True)
    held = []
    if phase == "running":
        registry._running[job.id] = job
    elif phase == "finished":
        job.exited = True
        job.exit_code = 0
        registry._finished[job.id] = job
    elif phase in ("queued", "held"):
        registry.completion_queue.put({"type": "completion", "owner_task_id": old,
                                       "parent_session_id": old, "session_key": route})
        if phase == "held":
            held = take_ready(registry.completion_queue, 0)
    elif phase == "checkpoint":
        (get_hermes_home() / "processes.json").write_text(json.dumps([
            {"parent_session_id": old, "owner_task_id": old, "session_id": "proc_review"}]))
    else:
        from terminal_backends.process_registry_results import save_completed_result
        job.exited = True
        job.exit_code = 0
        save_completed_result(job)
    try:
        assert old in _process_pins()
        proofs = _observe_owners(native, monkeypatch)
        assert (await _reset(native, route))[1].session_id == old
        assert (old, old, "deliver", old) in proofs
        assert native.runner.session_store.peek_session_id(route) == old
    finally:
        release(held)


@pytest.mark.asyncio
async def test_failed_result_processing_remains_unprocessed(native):
    old, route = await _owner(native)
    evt = _result(route, old, "failed-processing")
    await native.runner._deliver_async_delegation_group([evt])
    row = admission_row(native.authority.persistence.admissions.claim(epoch=native.authority.epoch, session_id=old))
    assert isinstance(row, dict)
    native.authority.persistence.admissions.settle(epoch=native.authority.epoch,
                         admission_id=row["admission_id"], generation=row["generation"], outcome="failed")
    assert (await _reset(native, route))[1].session_id == old


@pytest.mark.asyncio
async def test_owned_child_execution_is_protected_without_a_live_delegation_roster(native, monkeypatch):
    old, route = await _owner(native)
    child = _worker(native, old)
    workers = native.authority.persistence.worker_executions
    execution = dict(epoch=native.authority.epoch, execution_id="child-run", session_id=child,
                     generation=0, adoption_secret="fixture")
    workers.register(kind=WorkerKind.CHILD, **execution)
    running = workers.adopt(**execution)
    assert running.status == WorkerStatus.RUNNING
    proofs = _observe_owners(native, monkeypatch)
    assert (await _reset(native, route))[1].session_id == old
    assert (child, old, "deliver", old) in proofs
    assert native.runner.session_store.peek_session_id(route) == old


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["query_failure", "missing_parent", "cycle", "corrupt_checkpoint"])
async def test_unknown_ownership_conservatively_retains_session(native, monkeypatch, kind):
    old, route = await _owner(native)
    if kind == "query_failure":
        attempted = False
        holder = raw_holder(native.authority.persistence)
        read_all = holder._read_all

        def fail(sql, params=()):
            nonlocal attempted
            if "async_delegations" in sql:
                attempted = True
                raise OSError("injected read failure")
            return read_all(sql, params)

        monkeypatch.setattr(holder, "_read_all", fail)
    elif kind == "corrupt_checkpoint":
        from hermes_constants import get_hermes_home
        (get_hermes_home() / "processes.json").write_text("not JSON")
    else:
        pin = "missing-parent" if kind == "missing_parent" else _worker(native, old)
        if kind == "cycle":
            native.authority.persistence.sessions.patch_model_config(pin, {"_delegate_from": pin})
        _result(route, pin, "uncertain")
    assert (await _reset(native, route))[1].session_id == old
    if kind == "query_failure":
        assert attempted, "the authority's actual ownership query must run"


@pytest.mark.asyncio
async def test_unrelated_owner_and_foreign_profile_process_do_not_pin_this_session(native, monkeypatch):
    from terminal_backends import process_registry as processes
    old, route = await _owner(native)
    other = "other-owner"
    seed_session(native.authority.persistence, other, "discord")
    _result("other-route", _worker(native, other), "other-result")
    registry = processes.ProcessRegistry()
    monkeypatch.setattr(processes, "process_registry", registry)
    registry._running["foreign"] = processes.ProcessSession(
        id="foreign", command="fixture", parent_session_id="not-in-this-profile", owner_task_id="foreign")
    assert (await _reset(native, route))[1].session_id != old


@pytest.mark.asyncio
async def test_original_instructions_and_late_child_result_survive_restart(native):
    from gateway.config import GatewayConfig, Platform
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_runtime_workers import mutation_tasks
    old, route = await _owner(native)
    db = native.authority.persistence
    messages = [
        {"role": "user", "content": "Review both artifacts; SAVE only, do not activate."},
        {"role": "assistant", "content": "Evidence reports/first.md saved; second pending."},
    ]
    seed_messages(db, old, *messages)
    original = transcript_rows(db, old)
    assert [(row["role"], row["content"]) for row in original] == [
        (message["role"], message["content"]) for message in messages]
    pin = _worker(native, old)
    evt = {"delegation_id": "restart", "session_key": route,
           "parent_session_id": pin, "dispatched_at": 1.0}
    delegation._persist_dispatch(evt)
    assert (await _reset(native, route))[1].session_id == old
    assert transcript_rows(db, old) == original
    await asyncio.gather(*mutation_tasks(native.authority))
    restarted = GatewayRunner(GatewayConfig())
    restarted.adapters = {Platform.DISCORD: native.adapter}
    authority = await initialize_session_authority(restarted, profile_id="default", instance_id="restart")
    restarted._wire_adapter_handlers(native.adapter)
    try:
        assert (await _reset(native, route, restarted))[1].session_id == old
        evt = _result(route, pin, "restart", dispatched=True)
        assert await restarted._deliver_async_delegation_group([evt]) is True
        assert (await _reset(native, route, restarted))[1].session_id == old
        rows = [admission_row(r) for r in authority.persistence.admissions.list(session_id=old)]
        assert len(rows) == 1 and "restart" in rows[0]["payload"]["text"]
        assert transcript_rows(authority.persistence, old) == original
        assert _saved_owner(authority, "restart") == pin
    finally:
        await asyncio.gather(*mutation_tasks(authority))
        authority.persistence.close()


@pytest.mark.asyncio
async def test_manual_reset_remains_a_hard_boundary(native):
    old, route = await _owner(native)
    evt = _result(route, old, "manual-reset-review")
    new = native.runner.session_store.reset_session(route)
    assert (await native.runner._classify_completion_owner(old, route))[0] == "terminal"
    event = MessageEvent(text="old result", source=native.source, internal=True,
                         metadata={"gateway_session_key": route, "gateway_session_id": old})
    with pytest.raises(AuthorityRefusal, match="admission_conflict"):
        await native.authority.admit_automation(native.adapter, event, "stale-result")
    assert await native.runner._deliver_async_delegation_group([evt]) is None
    dropped = delegation.get_durable_delegation("manual-reset-review")
    assert dropped is not None and dropped["delivery_state"] == "dropped"
    rows = native.authority.persistence.admissions.list(session_id=new.session_id, pending_only=False)
    assert [admission_row(r) for r in rows] == []


@pytest.mark.asyncio
async def test_completion_during_exhaustion_check_keeps_owner_and_delivery_unspent(native, monkeypatch):
    old, route = await _owner(native)
    pin = _worker(native, old)
    delegation._persist_dispatch({"delegation_id": "during", "session_key": route,
                                  "parent_session_id": pin, "dispatched_at": 1.0})
    entered, release = asyncio.Event(), asyncio.Event()
    lookup = native.runner._lookup_completion_owner

    async def held_lookup(*args):
        entered.set()
        await release.wait()
        return await lookup(*args)

    monkeypatch.setattr(native.runner, "_lookup_completion_owner", held_lookup)
    resetting = asyncio.create_task(_reset(native, route))
    await asyncio.wait_for(entered.wait(), 5)
    _result(route, pin, "during", dispatched=True)
    release.set()
    assert (await resetting)[1].session_id == old
    row = delegation.get_durable_delegation("during")
    assert row is not None
    assert (row["delivery_state"], row["delivery_attempts"]) == ("pending", 0)


@pytest.mark.asyncio
async def test_malformed_checkpoint_without_owner_is_unknown_not_empty(native):
    from hermes_constants import get_hermes_home
    old, route = await _owner(native)
    (get_hermes_home() / "processes.json").write_text('[{"session_id":"proc_unknown"}]')
    assert (await _reset(native, route))[1].session_id == old


@pytest.mark.asyncio
async def test_manual_boundary_old_pending_result_does_not_pin_fresh_conversation(native, monkeypatch):
    old, route = await _owner(native)
    _result(route, old, "old-before-new")
    fresh = native.runner.session_store.reset_session(route)
    assert fresh.session_id != old
    _, receipt = await _admit(native, "fresh work")
    assert receipt.ref.session_id == fresh.session_id
    admissions = native.authority.persistence.admissions
    row = admission_row(admissions.claim(epoch=native.authority.epoch, session_id=fresh.session_id))
    assert isinstance(row, dict)
    assert row["admission_id"] == receipt.admission_id
    admissions.settle(epoch=native.authority.epoch, admission_id=receipt.admission_id,
                      generation=row["generation"], outcome="completed")
    proofs = _observe_owners(native, monkeypatch)
    assert (await _reset(native, route))[1].session_id != fresh.session_id
    assert (old, fresh.session_id, "terminal", old) in proofs
    assert native.runner.session_store.peek_session_id(route) not in (None, old, fresh.session_id)


@pytest.mark.asyncio
async def test_ownership_query_budget_exhaustion_keeps_original_session(native, monkeypatch):
    from gateway import session_exhaustion
    old, route = await _owner(native)
    _result(route, old, "slow-proof")
    monkeypatch.setattr(session_exhaustion, "_LOOKUP_BUDGET_SECONDS", 0.01)

    async def blocked(*args):
        await asyncio.Event().wait()

    monkeypatch.setattr(native.runner, "_lookup_completion_owner", blocked)
    response, kept = await asyncio.wait_for(_reset(native, route), 0.5)
    assert kept.session_id == old
    assert "handoff" in response


@pytest.mark.asyncio
async def test_manual_new_during_owned_work_read_is_not_reset_again(native, monkeypatch):
    from gateway import session_exhaustion
    old, route = await _owner(native)
    entered, release = asyncio.Event(), asyncio.Event()

    async def no_work_after_wait(*args):
        entered.set()
        await release.wait()
        return False

    monkeypatch.setattr(session_exhaustion, "has_owned_work", no_work_after_wait)
    checking = asyncio.create_task(_reset(native, route))
    await asyncio.wait_for(entered.wait(), 5)
    fresh = native.runner.session_store.reset_session(route)
    native.runner._clear_conversation_scope(route, reason="fixture_manual_new")
    release.set()
    response, _ = await checking
    assert fresh.session_id != old
    assert native.runner.session_store.peek_session_id(route) == fresh.session_id
    assert "automatically reset" not in response.lower()


@pytest.mark.asyncio
async def test_closed_child_without_provenance_is_unknown_not_a_human_boundary(native):
    old, route = await _owner(native)
    child = "unproven-child"
    seed_session(native.authority.persistence, child, "subagent", end_reason="completed")
    _result(route, child, "unproven-result")
    assert (await _reset(native, route))[1].session_id == old


@pytest.mark.asyncio
@pytest.mark.parametrize("filename", ["processes.json", "logs/process-results/proc_fifo.json"])
@pytest.mark.parametrize("symlink", [False, True])
async def test_fifo_ownership_file_retains_session_without_stranding_scan(native, monkeypatch, filename, symlink):
    import os
    import threading
    from gateway import session_exhaustion
    from hermes_constants import get_hermes_home

    old, route = await _owner(native)
    path = get_hermes_home() / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    fifo = path.with_suffix(".fifo") if symlink else path
    os.mkfifo(fifo)
    if symlink:
        path.symlink_to(fifo)
    entered, done = threading.Event(), threading.Event()
    scan = session_exhaustion._process_pins

    def observed_scan():
        entered.set()
        try:
            return scan()
        finally:
            done.set()

    monkeypatch.setattr(session_exhaustion, "_process_pins", observed_scan)
    monkeypatch.setattr(session_exhaustion, "_LOOKUP_BUDGET_SECONDS", 0.1)
    try:
        response, kept = await asyncio.wait_for(_reset(native, route), 1)
        assert kept.session_id == old
        assert "handoff" in response
        assert entered.is_set(), "the actual ownership scan must run"
        assert done.is_set(), "the scan worker must finish without an external FIFO writer"
    finally:
        # RED cleanup only: do not leave the old blocking loader's executor stranded.
        if entered.is_set() and not done.is_set():
            fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
            with os.fdopen(fd, "w") as writer:
                writer.write("[]" if filename == "processes.json" else "{}")
            assert await asyncio.to_thread(done.wait, 2), "failed to join RED scan"
        path.unlink()
        if symlink:
            fifo.unlink()


@pytest.mark.asyncio
@pytest.mark.parametrize("filename", ["processes.json", "logs/process-results/proc_control.json"])
@pytest.mark.parametrize("kind", ["missing", "empty", "foreign", "corrupt", "oversized", "symlink_regular", "directory"])
async def test_ownership_loader_regular_and_rejected_file_controls(native, filename, kind):
    import json
    from hermes_constants import get_hermes_home

    old, route = await _owner(native)
    path = get_hermes_home() / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = filename == "processes.json"
    empty = "[]" if checkpoint else "{}"
    if kind == "empty":
        path.write_text(empty, encoding="utf-8-sig")
    elif kind == "foreign":
        job = {"parent_session_id": "foreign-profile", "notify_on_complete": True}
        path.write_text(json.dumps([job] if checkpoint else job))
    elif kind == "corrupt":
        path.write_text("not JSON")
    elif kind == "oversized":
        path.write_text(empty + " " * 1_048_576)
    elif kind == "symlink_regular":
        target = path.with_suffix(".target")
        target.write_text(empty)
        path.symlink_to(target)
    elif kind == "directory":
        path.mkdir()
    kept = (await asyncio.wait_for(_reset(native, route), 1))[1]
    assert (kept.session_id == old) == (kind in {"corrupt", "oversized", "symlink_regular", "directory"})


@pytest.mark.asyncio
async def test_ownership_lookup_cancellation_propagates_without_reset(native, monkeypatch):
    old, route = await _owner(native)
    _result(route, old, "cancel-proof")
    entered = asyncio.Event()

    async def blocked(*args):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(native.runner, "_lookup_completion_owner", blocked)
    checking = asyncio.create_task(_reset(native, route))
    await asyncio.wait_for(entered.wait(), 1)
    checking.cancel()
    with pytest.raises(asyncio.CancelledError):
        await checking
    assert native.runner.session_store.peek_session_id(route) == old


@pytest.mark.asyncio
async def test_unreadable_receipt_directory_is_unknown_not_empty(native):
    from hermes_constants import get_hermes_home
    old, route = await _owner(native)
    logs = get_hermes_home() / "logs"
    logs.mkdir(exist_ok=True)
    (logs / "process-results").write_text("not a directory")
    assert (await _reset(native, route))[1].session_id == old


@pytest.mark.asyncio
async def test_receipt_directory_over_scan_bound_is_unknown_even_for_nonmatching_names(native):
    from hermes_constants import get_hermes_home
    old, route = await _owner(native)
    directory = get_hermes_home() / "logs" / "process-results"
    directory.mkdir(parents=True, exist_ok=True)
    for i in range(65):
        (directory / f"unknown-{i}").touch()
    assert (await _reset(native, route))[1].session_id == old
