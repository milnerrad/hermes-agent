"""Typed, scoped ledger handoff for settled canonical replies with no transport.

No new store or retry policy: content is a domain-bound delivery record in the
existing ledger. Ordinary text rows (even lookalike JSON) keep their old meaning.
"""
import asyncio
from dataclasses import asdict
import json

from gateway.delivery_ledger import compute_obligation_id

_KIND = 'hermes_deferred_reply_v1'


def _identity(session_key, admission_id, content):
    return compute_obligation_id(session_key, 'deferred-admission:' + admission_id, content)


async def record_deferred_reply(authority, admission_id, adapter, event, route, response):
    from gateway import delivery_ledger as ledger
    text, ttl = adapter._unwrap_ephemeral(response)
    if not text or ttl or not await asyncio.to_thread(ledger.ledger_enabled):
        return
    extracted = await adapter._extract_response_content(text, event, route, is_ephemeral_response=False)
    if not (extracted.text_content or extracted.images or extracted.media_files or extracted.local_files):
        return
    parts = asdict(extracted)
    parts['pre_extract'] = ''  # never retain an unfiltered failed-turn attachment as a fallback
    content = json.dumps({_KIND: {'admission_id': admission_id, 'profile_id': authority.profile_id,
                                 'parts': parts}}, sort_keys=True, separators=(',', ':'))
    oid = _identity(route, admission_id, content)
    await asyncio.to_thread(ledger.record_obligation, obligation_id=oid, session_key=route,
                           platform=event.source.platform.value, chat_id=event.source.chat_id,
                           thread_id=event.source.thread_id, content=content,
                           adapter_profile=getattr(adapter, '_owner_profile', None))
    await asyncio.to_thread(ledger.mark_failed, oid, 'send_path_degraded')
    # Reconnect may have swept while extraction/the SQLite worker was still publishing.
    # A late record must hand off to the same scoped CAS, not await another external edge.
    current = authority.runner._adapter_for_source(event.source)
    if current is not None and not current.send_path_degraded:
        await authority.runner._redeliver_failed_obligations_for_platform(
            event.source.platform, profile=getattr(adapter, '_owner_profile', None))


def deferred_payload(row):
    """A text lookalike is NOT executable delivery metadata: require its domain-bound id."""
    try:
        value = json.loads(row['content'])
        payload = value[_KIND]
        admission_id = payload['admission_id']
        if (set(value) == {_KIND} and isinstance(admission_id, str)
                and row['obligation_id'] == _identity(row['session_key'], admission_id, row['content'])):
            return payload
    except (ValueError, TypeError, KeyError):
        pass
    return None


def deferred_target_session_id(runner, row, payload):
    """Fence the strict resume write itself, not just the later transport send."""
    from gateway.session_authorities import serving_authorities
    from gateway.session_contract import SessionRef
    from gateway.session_persistence import authority_persistence
    from gateway.session_authority import admission_row
    authority = next((a for a in serving_authorities(runner) if a.profile_id == payload['profile_id']), None)
    if authority is None:
        return None
    admission = admission_row(authority_persistence(authority).admissions.get(admission_id=payload['admission_id']))
    if admission is None or admission['status'] != 'terminal':
        return None
    entry = runner.session_store.lookup_by_session_key(row['session_key'])
    current = (entry is not None and not entry.suspended and entry.origin is not None
            and entry.session_id == authority.physical_target(SessionRef(authority.profile_id, admission['target_session_id']))
            and runner.session_store._generate_session_key(entry.origin) == row['session_key'])
    return entry.session_id if current and entry is not None else None


async def send_deferred_reply(runner, row, payload, adapter):
    """Reuse the claimed ledger row, never create a second text obligation or run inference."""
    from gateway.platforms.base import SendResult, _ExtractedResponse, _thread_metadata_for_event, _mark_notify_metadata
    from gateway.session_authorities import serving_authorities, owner_scope
    from gateway.session_contract import SessionRef
    from gateway.session_envelope import check_native_route, restore_native
    from persistence.core.errors import AuthorityRefusal
    from gateway.session_persistence import authority_persistence
    from gateway.session_authority import admission_row
    try:
        authority = next(a for a in serving_authorities(runner) if a.profile_id == payload['profile_id'])
        with owner_scope(authority):
            admission = admission_row(await authority_persistence(authority).aio.admissions.get(
                admission_id=payload['admission_id']))
            if admission is None or admission['status'] != 'terminal':
                raise AuthorityRefusal('unknown_execution')
            ref = SessionRef(authority.profile_id, admission['target_session_id'])
            entry = runner.session_store.lookup_by_session_key(row['session_key'])
            target = await asyncio.to_thread(authority.physical_target, ref)
            if entry is None or entry.suspended or entry.session_id != target:
                raise AuthorityRefusal('not_found')
            # Input media may have been collected after settlement. It is not outbound media,
            # and is not needed to reauthorize the committed sender and current route.
            native = admission['payload']['native_text_v1']
            route_payload = {**admission['payload'], 'native_text_v1': {**native, 'media': []}}
            source, route = await check_native_route(runner, route_payload, target,
                                                     entry.origin, adapter)
            if (route != row['session_key'] or source.chat_id != row['chat_id']
                    or source.thread_id != row['thread_id'] or source.platform.value != row['platform']
                    or (getattr(adapter, '_owner_profile', None) or 'default') != (row.get('profile') or 'default')):
                raise AuthorityRefusal('admission_conflict')
            event = restore_native(route_payload, runner)
            parts = payload['parts']
            if (not isinstance(parts, dict) or not isinstance(parts.get('text_content'), str)
                    or not all(isinstance(parts.get(k), list) for k in ('images', 'media_files', 'local_files'))
                    or not isinstance(parts.get('force_document_attachments'), bool)
                    or parts.get('pre_extract') != ''):
                raise AuthorityRefusal('invalid_params')
            extracted = _ExtractedResponse(**parts)
            # Revalidate local paths at replay as well as at capture. Do not reinterpret raw
            # final_response: it may contain failed-turn media the handler intentionally removed.
            with adapter._media_delivery_scope(source):
                extracted.media_files = adapter.filter_media_delivery_paths(extracted.media_files, session_key=route)
                extracted.local_files = adapter.filter_local_delivery_paths(extracted.local_files, session_key=route)
            metadata = _mark_notify_metadata(_thread_metadata_for_event(event))
            results = []
            if extracted.text_content:
                content = (row.get('marker', '') if row.get('needs_marker') else '') + extracted.text_content
                results.append(await adapter.send(chat_id=source.chat_id, content=content, metadata=metadata))
            await adapter._deliver_attachments(event, extracted, metadata, anything_sent=bool(results),
                                               record_delivery=results.append)
            return SendResult(success=bool(results) and all(getattr(r, 'success', False) for r in results),
                              error=next((str(getattr(r, 'error', '') or 'send failed') for r in results
                                          if not getattr(r, 'success', False)), ''))
    except (AuthorityRefusal, StopIteration, KeyError, TypeError) as exc:
        import logging
        logging.getLogger(__name__).warning('Deferred reply %s route refused: %s', row['obligation_id'], exc)
        # Policy refusal is not a generic timed retry or permission to send the JSON as text.
        return SendResult(success=False, error='send_path_degraded')
