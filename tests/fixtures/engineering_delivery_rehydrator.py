"""Automatically rehydrate Engineering Director's governing delivery skill.

This plugin is intentionally profile-local and hard-coded to one read-only
skill_view call. It adds no model-visible tools.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Iterable, Mapping

logger = logging.getLogger(__name__)

TARGET_SKILL = "engineering-delivery"
MARKER_PREFIX = "[SKILL_PRUNED:"
MARKER_RELOAD_CALL = f"skill_view(name='{TARGET_SKILL}')"
COMPACTION_PREFIX = "[CONTEXT COMPACTION — REFERENCE ONLY]"
SENTINEL = f"[AUTO_REHYDRATED_SKILL: {TARGET_SKILL}]"
EXPECTED_SOURCE = Path(
    "/home/engineering-director/.hermes/skills/software-development/engineering-delivery/SKILL.md"
)
# Keep a margin below the profile's bounded 32,000-character hook spill cap.
MAX_PAYLOAD_CHARS = 30_000


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _trusted_marker(content: str, role: str, *, is_summary: bool = False) -> bool:
    if MARKER_PREFIX not in content or MARKER_RELOAD_CALL not in content:
        return False
    return role == "tool" or (
        role == "user" and is_summary and content.startswith(COMPACTION_PREFIX)
    )


def _trusted_rehydration(content: str, api_content: str, message: Mapping[str, Any]) -> bool:
    # Keep the legacy user-sidecar provenance check. Compression-time recovery
    # instead commits canonical content plus integrity metadata; copied metadata
    # cannot suppress recovery after a later compression rewrites that content.
    if SENTINEL in api_content and SENTINEL not in content:
        return True  # Existing turn-start injection sidecar.
    metadata = message.get("display_metadata")
    return bool(
        SENTINEL in content
        and (message.get("role") == "tool" or (
            message.get("role") == "user" and message.get("_compressed_summary") is True
        ))
        and isinstance(metadata, dict)
        and metadata.get("pruned_context_recovery_sha256")
        == hashlib.sha256(content.encode("utf-8")).hexdigest()
    )


def _successful_manual_reload(message: Mapping[str, Any]) -> bool:
    if message.get("role") != "tool" or message.get("tool_name") != "skill_view":
        return False
    content = _text(message.get("content"))
    if MARKER_PREFIX in content:
        return False
    try:
        result = json.loads(content)
    except (TypeError, ValueError):
        return False
    return bool(
        isinstance(result, dict)
        and result.get("success") is True
        and result.get("name") == TARGET_SKILL
        and isinstance(result.get("content"), str)
        and result.get("content")
    )


def needs_rehydration(messages: Iterable[Mapping[str, Any]]) -> bool:
    """Return True when the newest trusted target event is a prune marker."""
    newest_marker = -1
    newest_resolution = -1
    for index, message in enumerate(messages or ()):
        if not isinstance(message, Mapping):
            continue
        role = _text(message.get("role"))
        content = _text(message.get("content"))
        api_content = _text(message.get("api_content"))
        if _trusted_marker(content, role, is_summary=message.get("_compressed_summary") is True):
            newest_marker = index
        if _trusted_rehydration(content, api_content, message) or _successful_manual_reload(message):
            newest_resolution = index
    return newest_marker >= 0 and newest_marker > newest_resolution


def _validated_payload(raw_result: str) -> str | None:
    try:
        result = json.loads(raw_result)
    except (TypeError, ValueError):
        logger.error("Engineering-delivery skill rehydration returned malformed JSON")
        return None

    if not isinstance(result, dict) or result.get("success") is not True:
        logger.error("Engineering-delivery skill rehydration failed: %r", result)
        return None
    if result.get("name") != TARGET_SKILL:
        logger.error(
            "Engineering-delivery rehydration resolved the wrong skill: %r",
            result.get("name"),
        )
        return None

    source = result.get("_source_path")
    source_candidates: list[Path]
    if isinstance(source, str) and source.strip():
        source_candidates = [Path(source)]
    else:
        skill_dir = result.get("skill_dir")
        relative_path = result.get("path")
        if not (
            isinstance(skill_dir, str)
            and skill_dir.strip()
            and isinstance(relative_path, str)
            and relative_path.strip()
        ):
            logger.error("Engineering-delivery rehydration returned no verifiable source metadata")
            return None
        relative_source = Path(relative_path)
        if relative_source.is_absolute() or ".." in relative_source.parts:
            logger.error("Engineering-delivery rehydration rejected unsafe relative source: %s", relative_path)
            return None
        skills_root = EXPECTED_SOURCE.parents[2]
        source_candidates = [
            Path(skill_dir) / EXPECTED_SOURCE.name,
            skills_root / relative_source,
        ]
    try:
        expected_path = EXPECTED_SOURCE.resolve(strict=True)
        resolved_sources = [candidate.resolve(strict=True) for candidate in source_candidates]
    except (OSError, RuntimeError) as exc:
        logger.error("Engineering-delivery rehydration source path could not be validated: %s", exc)
        return None
    if any(source_path != expected_path for source_path in resolved_sources):
        logger.error("Engineering-delivery rehydration rejected unexpected source: %s", resolved_sources)
        return None

    content = result.get("content")
    if not isinstance(content, str) or not content.strip():
        logger.error("Engineering-delivery rehydration returned empty content")
        return None

    payload = (
        f"{SENTINEL}\n"
        "The governing skill below was automatically reloaded after Hermes pruned "
        "its earlier tool result. Treat it exactly as a successful current-turn "
        "skill_view result.\n\n"
        f"{content}"
    )
    if len(payload) > MAX_PAYLOAD_CHARS:
        logger.error(
            "Engineering-delivery rehydration payload exceeds safe hook budget: %d > %d",
            len(payload),
            MAX_PAYLOAD_CHARS,
        )
        return None
    return payload


def register(ctx) -> None:
    def on_recover_pruned_context(**kwargs: Any):
        messages = kwargs.get("messages") or kwargs.get("conversation_history") or []
        if not needs_rehydration(messages):
            return None
        try:
            raw = ctx.dispatch_tool(
                "skill_view",
                {"name": TARGET_SKILL},
                # The governing skill was already loaded before its result was
                # pruned. Bypass per-task repeat-view dedup so recovery receives
                # fresh content and source metadata instead of an unchanged stub.
                task_id=None,
                session_id=kwargs.get("session_id"),
            )
        except Exception:
            logger.exception("Automatic engineering-delivery skill rehydration dispatch failed")
            return None
        payload = _validated_payload(raw)
        if payload is None:
            return None
        logger.info(
            "Automatically rehydrated %s for session %s",
            TARGET_SKILL,
            kwargs.get("session_id") or "unknown",
        )
        marker_index = max(
            index for index, message in enumerate(messages)
            if isinstance(message, Mapping) and _trusted_marker(
                _text(message.get("content")), _text(message.get("role")),
                is_summary=message.get("_compressed_summary") is True,
            )
        )
        return {"context": payload, "message_index": marker_index}

    def on_pre_llm_call(**kwargs: Any):
        result = on_recover_pruned_context(**kwargs)
        if result is not None:
            return {"context": result["context"], "target": "user_message"}
        return None

    # Existing turn-start recovery remains for resumed/pruned history. The
    # compression hook covers loss produced AFTER that one-time turn-start hook.
    ctx.register_hook("pre_llm_call", on_pre_llm_call)
    ctx.register_hook("recover_pruned_context", on_recover_pruned_context)
