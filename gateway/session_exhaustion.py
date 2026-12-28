"""Narrow, conservative veto of destructive automatic context-exhaustion resets."""
import asyncio
import json
import logging
import os
import stat

from gateway.session_authorities import active_authority

logger = logging.getLogger(__name__)
_LOOKUP_BUDGET_SECONDS = 2.0


def _process_pins():
    """Snapshot only ownership, never output/PIDs. Bounded and nonmutating, including restart files.

    Process result receipts have no durable processing ACK. Retaining one conservatively vetoes
    reset rather than guessing that an in-memory consumed flag survived restart.
    """
    from itertools import islice
    from hermes_constants import get_hermes_home
    from terminal_backends.process_registry import process_registry as registry
    from agent.completion_notices.awaiting import _in_flight, _in_flight_lock

    pins = set()
    with registry._lock:
        jobs = list(islice(registry._running.values(), 257)) + list(islice(registry._finished.values(), 257))
        if len(jobs) > 256:
            raise ValueError("process ownership snapshot exceeded bound")
        for job in jobs:
            if not job.exited or job.notify_on_complete:
                pins.add(job.parent_session_id or job.owner_task_id)
    with registry.completion_queue.mutex:
        events = list(islice(registry.completion_queue.queue, 257))
        with _in_flight_lock:
            held = list(islice(_in_flight, 257))
    if len(events) > 256 or len(held) > 256:
        raise ValueError("process notification snapshot exceeded bound")
    pins.update(held)
    for event in events:
        if isinstance(event, dict):
            pins.add(event.get("parent_session_id") or event.get("owner_task_id"))

    def load(path):
        try:
            # O_NONBLOCK prevents FIFO open from stranding the executor; O_NOFOLLOW
            # prevents redirecting the final component to a FIFO or another owner file.
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
            with os.fdopen(fd, "r", encoding="utf-8-sig") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise ValueError("process ownership file is not regular")
                raw = stream.read(1_048_577)
        except FileNotFoundError:
            return None
        if len(raw) > 1_048_576:
            raise ValueError("process ownership file exceeded bound")
        return json.loads(raw)

    home = get_hermes_home()
    checkpoint = load(home / "processes.json")
    if checkpoint is not None:
        if not isinstance(checkpoint, list) or len(checkpoint) > 256:
            raise ValueError("invalid process checkpoint")
        for job in checkpoint:
            pins.add(job.get("parent_session_id") or job.get("owner_task_id"))
    directory = home / "logs" / "process-results"
    try:
        # Path.glob suppresses permission/I/O errors as an empty match set; that is not proof.
        with os.scandir(directory) as entries:
            scanned = list(islice(entries, 65))
        if len(scanned) > 64:
            raise ValueError("process receipt directory scan exceeded bound")
        paths = [directory / entry.name for entry in scanned
                 if entry.name.startswith("proc_") and entry.name.endswith(".json")]
    except FileNotFoundError:
        paths = []
    if len(paths) > 64:
        raise ValueError("process receipt snapshot exceeded bound")
    for path in paths:
        job = load(path)
        if job is not None and job.get("notify_on_complete"):
            pins.add(job.get("parent_session_id") or job.get("owner_task_id"))
    if any(not isinstance(pin, str) or not pin.strip() for pin in pins):
        raise ValueError("process ownership is unknown")
    return pins


async def has_owned_work(runner, session_id):
    """A bounded, read-only proof. Timeout/uncertainty vetoes; caller cancellation still wins."""
    try:
        return await asyncio.wait_for(_has_owned_work(runner, session_id), _LOOKUP_BUDGET_SECONDS)
    except TimeoutError:
        logger.warning("Withholding exhaustion reset: owned-work proof exceeded its budget")
        return True


async def _has_owned_work(runner, session_id):
    """Unknown durable state is not permission to abandon an owner. No routing changes."""
    authority = active_authority(runner)
    if authority is None:
        return True
    try:
        from gateway.session_persistence import authority_persistence
        store = authority_persistence(authority)
        # The current public repositories cannot enumerate all pending deliveries and
        # nonterminal worker owners. Only this profile's bounded read-only probes;
        # unsupported backends fail closed, never open another database.
        # Persistence forwards repositories, not holder(). Resolve its own bound
        # store off-loop, retaining the handle's open check and profile scope.
        def ownership_holder():
            from persistence_assembly import Persistence
            backend = store._bound_store() if isinstance(store, Persistence) else store
            return backend.holder()

        holder = await asyncio.to_thread(ownership_holder)
        owner = await asyncio.to_thread(authority.logical_owner, session_id)
        live = authority.sessions.get(owner)
        route = live.route if live is not None else ""
        pending = await asyncio.to_thread(
            holder._read_one,
            "SELECT 1 FROM session_admissions WHERE target_session_id=? "
            "AND (status!='terminal' OR COALESCE(outcome,'') NOT IN ('completed','cancelled')) "
            "AND (principal_id LIKE 'automation:%' OR json_type(payload_json,'$.local_automation_v1') IS NOT NULL "
            "OR json_type(payload_json,'$.native_text_v1.automation') IS NOT NULL) LIMIT 1", (owner,))
        if pending is not None:
            return True
        rows = await asyncio.to_thread(
            holder._read_all,
            "SELECT DISTINCT parent_session_id FROM async_delegations "
            "WHERE state IN ('running','stalling','finalizing') OR delivery_state='pending' LIMIT 257")
        if len(rows) > 256:
            return True  # bounded proof; truncated is unknown, not empty
        pins = {row[0] for row in rows}
        workers = await asyncio.to_thread(
            holder._read_all,
            "SELECT DISTINCT session_id FROM worker_executions WHERE status!='terminal' "
            "AND session_id NOT IN (?,?) LIMIT 257", (session_id, owner))
        if len(workers) > 256:
            return True
        pins.update(row[0] for row in workers)
        process_pins = await asyncio.to_thread(_process_pins)
        # Registry/checkpoints are shared by multiplexed profiles. A process pin absent from
        # this authority's DB is foreign, not permission to traverse another profile's store.
        for pin in process_pins:
            if pin and await store.aio.sessions.get(pin) is not None:
                pins.add(pin)
        from gateway.run import _USER_BOUNDARY_END_REASONS
        for pin in pins:
            if not pin:
                return True
            verdict, owner, record = await runner._lookup_completion_owner(pin, session_id, route)
            if (verdict == "terminal" and record is not None and record.ended_at
                    and record.end_reason in _USER_BOUNDARY_END_REASONS):
                # A proven human boundary belongs to the old conversation, never its replacement.
                continue
            if verdict != "deliver" or record is None:
                return True
            if owner == session_id:
                return True
            if record.end_reason == "compression":
                if await store.aio.lineage.tip(owner) == session_id:
                    return True
        return False
    except Exception:
        logger.warning("Withholding exhaustion reset: owned-work lookup failed", exc_info=True)
        return True
