"""Ticketed native text redirects when no adapter will drain the opener's leftovers."""
import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from gateway.run_compression_hold import compression_active_for_decision
from gateway.session_queued_controls import transfer_to_running
from hermes_cli.observability.shared_metrics_busy import note_busy_outcome
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)


def target_for(runner, event, key):
    """Only a normal human correction. All other inputs keep their existing busy policy."""
    state = runner._peek_session_state(key)
    opener = getattr(state.turn, 'event', None) if state else None
    if not runner._busy_steer_needs_fifo(opener):
        return None
    source, agent = event.source, state.turn.agent
    if (runner._draining or event.internal or source.is_bot or event.get_command()
            or not runner._hm_text_only(event) or not (event.text or '').strip()
            or not event.message_id or event.prompt_response or event.media_text_inlined or event.media_filenames
            or runner._effective_busy_input_mode(source) != 'interrupt'
            or runner._effective_busy_text_mode(source) == 'queue'
            or runner._clarify_takeover(event, key) or runner._hm_in_telegram_grace(event, source, key)
            or getattr(agent, '_supports_active_turn_redirect', False) is not True
            or not callable(getattr(agent, 'withdraw_steer', None))):
        return None
    adapter = runner._delivery_adapter_for(source)
    if adapter is None:
        return None
    return ContinuationRedirect(runner, key, state, opener, agent, event, adapter, runner._route_stop_epoch(key))


@dataclass
class ContinuationRedirect:
    runner: Any
    key: str
    state: Any
    opener: Any
    agent: Any
    event: Any
    adapter: Any
    epoch: int
    offered: bool = False
    redirected: bool = False

    def current(self):
        state = self.runner._peek_session_state(self.key)
        return (state is self.state and state.turn.event is self.opener and state.turn.agent is self.agent
                and not self.runner._draining and self.runner._route_stop_epoch(self.key) == self.epoch)

    async def offer(self, authority, receipt):
        """The row is already durable. Never skip a queued photo or transfer a retry."""
        self.offered = True
        try:
            rows = await asyncio.to_thread(authority._pending_rows, receipt.ref)
            first = next((r for r in rows if r['status'] == 'queued'), None)
            owner = next((r for r in rows if r['status'] == 'started'
                          and r['admission_id'] == self.opener._admission_id), None)
            if (not self.current() or not owner or not first or first['admission_id'] != receipt.admission_id
                    or self.runner._agent_has_active_subagents(self.agent)):
                return
            # Keep a known compression hold out of the transfer window entirely. Recheck
            # after the storage write, before reaching the agent.
            if not await self.ready():
                return
            body = self.runner._prepend_inbound_reply_context(self.event, self.event.source, self.event.text.strip())
            text = self.runner._steer_text_with_origin(body, self.event)
            await transfer_to_running(authority, receipt.ref, receipt.admission_id, text,
                                      generation=owner['generation'], continuation=self)
        except AuthorityRefusal:
            # The owner finished or refused. Normal FIFO processing owns the original event.
            return
        except Exception:
            # A write may already have committed. Only settlement may replay this ticket.
            logger.exception('Continuation redirect failed; retaining native admission %s', receipt.admission_id)

    async def ready(self):
        return self.current() and await compression_active_for_decision(self.runner, self.key) is False

    def deliver(self, agent, text, ticket):
        if agent is not self.agent or not self.current() or self.runner._agent_has_active_subagents(agent):
            return False
        self.redirected = bool(agent.redirect(text, ticket=ticket))
        return self.redirected

    def anchor(self):
        self.runner._anchor_redirect(self.agent, self.key, self.event)

    async def acknowledge(self):
        if self.offered and self.current():
            outcome = self.runner._BusySteerOutcome('interrupt' if self.redirected else 'queue',
                                                   False, False, False, self.redirected)
            note_busy_outcome(self.event, outcome)
            await self.runner._busy_interrupt_and_ack(self.event, self.key, self.adapter, self.state,
                                                      self.agent, outcome)
