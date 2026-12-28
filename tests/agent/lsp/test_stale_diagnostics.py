"""Regression tests for the "ghost diagnostics" staleness bug.

Scenario: the agent edits a TypeScript file, tsserver takes a long
time to re-check it, and the old diagnostics (for the PRE-edit
content) were reported as if they were current — the agent then
chases errors it already fixed.

The contract under test:

- ``wait_for_diagnostics`` must NOT be satisfied by diagnostics left
  over from a previous edit cycle; it returns True only when fresh
  (post-didChange) data arrived, False on timeout.
- ``diagnostics_for(fresh_only=True)`` must exclude stale stores.
- An edit check (``LSPService.start_edit_check``) must report no verdict
  rather than the stale diagnostics when the server never re-checks
  within the wait budget, and must NOT mark the server broken.
- A slow-but-eventually-correct server ("slow_push") is waited on,
  honouring the configured ``lsp.wait_timeout``.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from agent.lsp.client import LSPClient
from agent.lsp.manager import LSPService
from tests.agent.lsp.test_service import check_edit


MOCK_SERVER = str(Path(__file__).parent / "_mock_lsp_server.py")


def _client(workspace: Path, script: str, **env_extra: str) -> LSPClient:
    env = {
        "MOCK_LSP_SCRIPT": script,
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
        **env_extra,
    }
    return LSPClient(
        server_id=f"mock-{script}",
        workspace_root=str(workspace),
        command=[sys.executable, MOCK_SERVER],
        env=env,
        cwd=str(workspace),
    )






@pytest.mark.asyncio
async def test_slow_push_is_waited_for(tmp_path: Path):
    """A server that re-checks slowly (but within budget) gets waited on,
    and the fresh (clean) result replaces the old error."""
    f = tmp_path / "x.py"
    f.write_text("bad code\n")

    client = _client(tmp_path, "slow_push", MOCK_LSP_PUSH_DELAY="0.8")
    await client.start()
    try:
        v0 = await client.open_file(str(f), language_id="python")
        assert await client.wait_for_diagnostics(str(f), v0, mode="document", timeout=2.0)
        assert len(client.diagnostics_for(str(f), fresh_only=True)) == 1

        f.write_text("good code\n")
        v1 = await client.open_file(str(f), language_id="python")
        fresh = await client.wait_for_diagnostics(str(f), v1, mode="document", timeout=5.0)
        assert fresh is True, "slow push within budget must satisfy the wait"
        assert client.diagnostics_for(str(f), fresh_only=True) == []
    finally:
        await client.shutdown()






# ---------------------------------------------------------------------------
# Service-level: stale data must surface as "no data", never as errors
# ---------------------------------------------------------------------------


def _install_mock_server(script: str, server_id: str = "pyright"):
    """Replace one registered server with a wrapper spawning the mock.

    Mirrors the helper in test_service.py — reuse pyright so .py files
    route to the mock without a real toolchain.
    """
    from agent.lsp.servers import SERVERS, ServerContext, ServerDef, SpawnSpec

    target_index = next(i for i, s in enumerate(SERVERS) if s.server_id == server_id)
    original = SERVERS[target_index]

    def _spawn(root: str, ctx: ServerContext) -> SpawnSpec:
        return SpawnSpec(
            command=[sys.executable, MOCK_SERVER],
            workspace_root=root,
            cwd=root,
            env={"MOCK_LSP_SCRIPT": script},
            initialization_options={},
        )

    SERVERS[target_index] = ServerDef(
        server_id=server_id,
        extensions=original.extensions,
        resolve_root=lambda fp, ws: ws,
        build_spawn=_spawn,
        seed_first_push=False,
        description="mock " + server_id,
    )
    return target_index, original


@pytest.fixture
def stale_repo(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    (repo / "pyproject.toml").write_text("")
    monkeypatch.chdir(str(repo))
    idx, original = _install_mock_server("stale")
    yield repo
    from agent.lsp.servers import SERVERS

    SERVERS[idx] = original


def test_service_reports_no_data_not_stale_errors(stale_repo):
    """When the server never re-checks the edited content in budget,
    the edit check reports no verdict and keeps the server usable."""

    f = stale_repo / "x.py"
    f.write_text("bad code\n")

    svc = LSPService(
        enabled=True,
        wait_mode="document",
        wait_timeout=1.0,
        install_strategy="manual",
    )
    try:
        # First contact: didOpen gets the (real) pre-edit error push.
        first = check_edit(svc, f).diagnostics
        assert len(first) == 1

        # Edit the file — mock never re-publishes (slow tsserver model).
        f.write_text("good code\n")
        ghost = check_edit(svc, f, pre_text="bad code\n").diagnostics
        assert ghost is None, "stale pre-edit error must not be reported as current"

        # Not marked broken: slow is not dead.
        assert svc.resolve_server(str(f)).runnable
        status = svc.get_status()
        assert status["broken"] == []
    finally:
        svc.shutdown()


def test_diagnostics_timeout_skips_later_edit_waits(stale_repo, caplog):
    """One fresh-diagnostics timeout degrades only waiting; later edit hooks must stay non-blocking."""

    f = stale_repo / "x.py"
    f.write_text("bad code\n")
    svc = LSPService(
        enabled=True,
        wait_mode="document",
        wait_timeout=0.1,
        install_strategy="manual",
        trusted_workspaces=[str(stale_repo.parent / "other-repo")],
    )
    try:
        assert len(check_edit(svc, f).diagnostics) == 1

        f.write_text("first fix\n")
        assert check_edit(svc, f, pre_text="bad code\n").diagnostics is None
        assert set(svc._diagnostics_degraded_until) == {("pyright", str(stale_repo))}

        # The cooldown is scoped to this server/workspace, not every pyright client.
        other_repo = stale_repo.parent / "other-repo"
        other_repo.mkdir()
        (other_repo / ".git").mkdir()
        (other_repo / "pyproject.toml").write_text("")
        other = other_repo / "x.py"
        other.write_text("bad code\n")
        assert len(check_edit(svc, other).diagnostics) == 1

        client = svc._clients[("pyright", str(stale_repo))]
        doc = client._docs[os.path.abspath(f)]
        timed_out_version = doc.version
        wait_calls = 0

        async def count_waits(*args, **kwargs):
            nonlocal wait_calls
            wait_calls += 1
            version = args[1]
            doc.push = []
            doc.push_version = version
            return True

        client.wait_for_diagnostics = count_waits
        caplog.set_level(logging.DEBUG, logger="hermes.lint.lsp")
        caplog.clear()
        f.write_text("second fix\n")
        skipped = check_edit(svc, f, pre_text="first fix\n")
        assert skipped.diagnostics is None and skipped.baseline_text == "first fix\n"

        assert wait_calls == 0
        assert doc.version == timed_out_version
        messages = [record.getMessage() for record in caplog.records]
        assert any("skipped diagnostics wait during timeout cooldown" in message for message in messages)
        assert not any(" clean (" in message for message in messages)
        assert svc.resolve_server(str(f)).runnable
        assert svc.get_status()["broken"] == []

        # Expiring the bounded cooldown permits one normal probe; a fresh verdict recovers the pair.
        _expire(svc, f)
        assert check_edit(svc, f, pre_text="first fix\n").diagnostics == []
        assert wait_calls == 1
        assert doc.version == timed_out_version + 1
        assert svc._diagnostics_degraded_until == {}
    finally:
        svc.shutdown()


def test_expired_cooldown_allows_exactly_one_concurrent_probe(stale_repo):
    """The half-open transition is atomic: peers keep skipping while one caller probes."""

    f = stale_repo / "x.py"
    f.write_text("good code\n")
    svc = LSPService(
        enabled=True,
        wait_mode="document",
        wait_timeout=0.1,
        install_strategy="manual",
    )
    try:
        svc._degrade_diagnostics(str(f))
        with svc._state_lock:
            key = next(iter(svc._diagnostics_degraded_until))
            svc._diagnostics_degraded_until[key] = 0.0

        server = svc.resolve_server(str(f)).server
        barrier = threading.Barrier(8)
        skipped = []

        def attempt_probe():
            barrier.wait()
            skipped.append(svc._begin_edit_diagnostics(str(f), server) is None)

        threads = [threading.Thread(target=attempt_probe) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert skipped.count(False) == 1
        assert skipped.count(True) == 7
        assert svc._diagnostics_probe_inflight == {key}

        svc._loop.run(svc._mark_broken_for_file_async(str(f), RuntimeError("transport failed"), server),
                      timeout=5.0)
        assert key in svc._broken
        assert key not in svc._diagnostics_degraded_until
        assert key not in svc._diagnostics_probe_inflight
    finally:
        svc.shutdown()


def _expire(svc, path):
    key = ("pyright", str(path.parent))
    with svc._state_lock:
        assert svc._diagnostics_degraded_until[key] > 0
        assert not svc._diagnostics_probe_inflight
        svc._diagnostics_degraded_until[key] = 0.0


@pytest.mark.parametrize("delta", [True, False])
def test_recovery_probe_after_skipped_baseline_preserves_mode(stale_repo, monkeypatch, delta):
    """An existing file gets a snapshot delta; a new file gets the full verdict."""
    f = stale_repo / "x.py"
    before = "bad code\n" if delta else None
    after = "bad code\n# edit\n"
    f.write_text(after)
    existing = {
        "range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 3}},
        "severity": 1,
        "message": "pre-existing error",
    }
    synced = []

    async def fresh_verdict(svc, client, path, *args):
        synced.append(client.document_text(path))
        return [existing]

    monkeypatch.setattr("agent.lsp.edit_check._verdict", fresh_verdict)
    svc = LSPService(enabled=True, wait_mode="document", wait_timeout=0.1, install_strategy="manual")
    try:
        svc._degrade_diagnostics(str(f))
        skipped = check_edit(svc, f, pre_text=before)
        assert skipped.diagnostics is None and skipped.baseline_text == before
        assert not synced and not svc._clients
        assert svc._edit_checks.recall(str(f), "pyright", after) is None
        _expire(svc, f)
        observed = check_edit(svc, f, pre_text=before)
        assert observed.diagnostics == ([] if delta else [existing])
        assert synced == ([after, before] if delta else [after])
        assert svc._edit_checks.recall(str(f), "pyright", after) == [existing]
        assert svc._diagnostics_degraded_until == {}
        assert svc._diagnostics_probe_inflight == set()
    finally:
        svc.shutdown()


def test_skipped_baseline_survives_skips_and_retimeouts_until_fresh_verdict(stale_repo, monkeypatch):
    """Carry the original baseline, not an intermediate error, through two cooldowns."""
    from agent.lsp import deferred
    from agent.lsp.check import _queue_late_verdict

    path = str(stale_repo / "x.py")
    owner = "retry-owner"
    original = "bad code\n"
    existing = {
        "range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 3}},
        "severity": 1,
        "message": "pre-existing error",
    }
    introduced = dict(existing, message="new error")
    verdict = AsyncMock(side_effect=[None, [existing, introduced], [existing]])
    monkeypatch.setattr("agent.lsp.edit_check._verdict", verdict)
    svc = LSPService(enabled=True, wait_mode="document", wait_timeout=0.1, install_strategy="manual")

    def attempt(before, after):
        Path(path).write_text(after)
        older = deferred.take(owner, path)
        carry = (older,) if older else ()
        future = svc.start_edit_check(path, pre_text=before, post_text=after, owner=owner, carry=carry)
        result = future.result(timeout=5)
        _queue_late_verdict(owner, path, future, carry, before)
        assert result.baseline_text == original
        return result.diagnostics

    try:
        svc._degrade_diagnostics(path)
        assert attempt(original, original + "bad A") is None
        assert verdict.await_count == 0
        _expire(svc, Path(path))
        assert attempt(original + "bad A", original + "bad B") is None
        assert verdict.await_count == 1
        assert attempt(original + "bad B", original + "bad C") is None
        assert verdict.await_count == 1
        assert not svc._edit_checks.verdicts
        _expire(svc, Path(path))
        assert attempt(original + "bad C", original + "bad D") == [introduced]
        assert verdict.await_count == 3
        assert svc._edit_checks.recall(path, "pyright", original + "bad D") == [existing, introduced]
        note = deferred.take(owner, path)
        assert note.baseline_text == original and "new error" in note.text
        assert "pre-existing error" not in note.text and "NOT verified clean" not in note.text
        assert not svc._diagnostics_degraded_until and not svc._diagnostics_probe_inflight
    finally:
        deferred.take(owner, path)
        svc.shutdown()


def test_unavailable_client_does_not_open_timeout_cooldown(stale_repo, caplog, monkeypatch):
    """No client is unavailable, not a live-server freshness timeout."""
    f = stale_repo / "x.py"
    f.write_text("good code\n")
    svc = LSPService(enabled=True, wait_mode="document", wait_timeout=0.1, install_strategy="manual")
    try:
        unavailable = AsyncMock(return_value=(None, None))
        monkeypatch.setattr(svc, "_client_for", unavailable)
        caplog.set_level(logging.DEBUG, logger="hermes.lint.lsp")
        assert check_edit(svc, f).diagnostics is None
        unavailable.assert_awaited_once()
        assert svc._diagnostics_degraded_until == {}
        assert not any("timed out" in record.getMessage() for record in caplog.records)
    finally:
        svc.shutdown()
