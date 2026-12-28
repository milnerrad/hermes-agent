#!/usr/bin/env python3
"""Generic web_search / web_extract tools over pluggable backends.

Backend is selected during ``hermes tools`` (``web.backend`` in config.yaml; per
capability via ``web.search_backend`` / ``web.extract_backend``). Every vendor
implementation lives in ``plugins/web/<vendor>/provider.py`` and registers with
``agent.web_search_registry``; this module owns selection, safety gates,
caching, keyless rescue, and the truncate-and-store result pipeline.
Debug: ``WEB_TOOLS_DEBUG=true`` writes ``logs/web_tools_debug_<UUID>.json``.
"""

import asyncio
import json
import logging
import os
from typing import Any, List, Optional, overload
# Per-vendor client cache slots; plugins read/write these via tools.web_tools (tests reset them to None).
_firecrawl_client = _firecrawl_client_config = _parallel_client = _async_parallel_client = _exa_client = None

from plugins.web.firecrawl.provider import _is_tool_gateway_ready, check_firecrawl_api_key
from tools.debug_helpers import DebugSession
from tools.tool_backend_helpers import NOUS_MANAGED_PROVIDER, read_selection, selection_exists
from utils.url_safety import async_is_safe_url
from tools.web_tools_rescue import _managed_search_fallback, _rescue_eligible, _rescue_search
from tools.web_tools_truncate import _effective_char_limit, _trim_results, _truncate_results, convert_base64_images_to_links
from tools.web_tools_extract import (
    _NO_RESULT_ERROR, _call_extract, _no_provider_error, _resolve_extract_provider, _result_entry,
    _strict_selection_error, _validate_extract_urls,
)

logger = logging.getLogger(__name__)


# ─── Backend Selection ────────────────────────────────────────────────────────

def _env_value(name: str) -> str:
    """Resolve ``name`` via the config-aware env layer (``hermes config set`` values), then process env.

    Mirrors the SearXNG provider's ``_searxng_url()`` so that values set through Hermes' config/.env layer
    (``hermes config set``, ``hermes tools``) are honored here too — not just raw process-env exports.
    Without this, a config-only ``SEARXNG_URL`` (or any provider key) leaves the backend auto-detect cascade
    and ``check_web_api_key()`` blind to it. See #34290.
    """
    try:
        from hermes_cli.config import get_env_value
        val = get_env_value(name)
    except Exception:
        val = None
    return ((os.getenv(name, "") if val is None else val) or "").strip()


def _has_env(name: str) -> bool:
    return bool(_env_value(name))


def _load_web_config() -> dict:
    """Load the ``web:`` section from config.yaml; always a dict (a null section yields ``{}``)."""
    try:
        from hermes_cli.config import load_config
        return load_config().get("web") or {}
    except Exception:
        return {}


def _configured_backend(key: str = "backend") -> str:
    """Lower-cased, stripped ``web.<key>`` value ("" when unset/null)."""
    return (_load_web_config().get(key) or "").lower().strip()


def _registry_call(func_name: str, default, *args):
    """``agent.web_search_registry.<func_name>(*args)``, or *default* if it raised (registry never fatal)."""
    try:
        import agent.web_search_registry as registry_mod
        return getattr(registry_mod, func_name)(*args)
    except Exception as exc:
        logger.debug("web provider registry %s%r failed: %s", func_name, args, exc)
        return default


def _registered_web_provider(backend: str):
    """Plugin-registered web provider by name, or ``None``."""
    return _registry_call("get_provider", None, backend) if backend else None


def _list_registered_web_providers():
    """All plugin-registered web providers (empty list on failure)."""
    return _registry_call("list_providers", [])


def _probe(provider, method: str, context: str = "") -> Optional[bool]:
    """``bool(provider.<method>())``, or ``None`` if it raised (a broken provider is unavailable; *context* is
    appended to the debug log line, e.g. " during readiness check")."""
    try:
        return bool(getattr(provider, method)())
    except Exception as exc:
        name = getattr(provider, "name", provider)
        logger.debug("web provider %r.%s() raised%s: %s", name, method, context, exc)
        return None


def _get_backend() -> str:
    """Shared web backend name. A stored ``web.backend`` is returned as-is — no availability probe, no
    fallback — so a broken selection surfaces the vendor's honest error rather than silently rerouting.
    The managed ``use_gateway`` selection also resolves to firecrawl with no ladder. Autodetect runs
    whenever no SHARED web selection was ever stored: per-capability keys (``web.search_backend``,
    ``web.extract_backend``) name only their own capability and never reroute the other (#113017)."""
    configured = _configured_backend()
    if configured:
        # "nous" (managed subscription) is serviced by firecrawl, routed through the managed Tool Gateway.
        return "firecrawl" if configured == NOUS_MANAGED_PROVIDER else configured
    if read_selection("web") is not None:
        # Shared selection exists (use_gateway) but no shared name: firecrawl, no ladder.
        return "firecrawl"

    # Never-configured install.
    return _autodetect_backend() or _keyless_backend() or "firecrawl"  # default (backward compat)


def _autodetect_backend() -> Optional[str]:
    """Autodetect rungs above the keyless tier, or None. Explicit user credentials beat the managed-gateway
    probe (a Nous OAuth token's tier may not grant web access; the gateway then fails at runtime with no
    fallback). Free tiers trail paid."""
    backend_candidates = (
        ("tavily", _has_env("TAVILY_API_KEY")), ("perplexity", _has_env("PERPLEXITY_API_KEY")),
        ("exa", _has_env("EXA_API_KEY")),
        ("parallel", _has_env("PARALLEL_API_KEY")), ("keenable", _has_env("KEENABLE_API_KEY")),
        ("firecrawl", _has_env("FIRECRAWL_API_KEY") or _has_env("FIRECRAWL_API_URL")),
        ("firecrawl", _is_tool_gateway_ready()), ("searxng", _has_env("SEARXNG_URL")),
        ("brave-free", _has_env("BRAVE_SEARCH_API_KEY")), ("ddgs", _ddgs_package_importable()),
    )
    for backend, available in backend_candidates:
        if available:
            return backend

    # Plugin-contributed providers (built-ins are covered above); probe the held object directly.
    for provider in _list_registered_web_providers():
        if provider.name not in _LEGACY_WEB_BACKENDS and _probe(provider, "is_available"):
            return provider.name
    return None


def _keyless_backend() -> Optional[str]:
    """Keyless free-tier backend name, or None. Strictly the last autodetect rung so it never
    pre-empts a keyed backend. Discovery must run first: reachable from contexts that haven't
    loaded plugins (subprocess runs, delegate children)."""
    try:
        _ensure_web_plugins_loaded()
        from agent.web_search_registry import _keyless_preference, _keyless_tier_enabled
        if _keyless_tier_enabled():
            for name in _keyless_preference():
                provider = _registered_web_provider(name)
                if provider is not None and _probe(provider, "is_keyless_available"):
                    return name
    except Exception as exc:
        logger.debug("keyless fallback walk failed: %s", exc)
    return None


def _managed_web_search() -> bool:
    """True when web_search is on the managed Nous route: the stored ``nous`` selection (a
    ``web.search_backend: nous`` pin, else the shared one), or a never-configured install whose
    autodetect lands on the gateway — the entitled Firecrawl gateway, or free Perplexity fast search
    for any Nous identity when nothing else is configured (search-only: the extract ladder is
    untouched). A stored vendor selection never is."""
    search_pin = _configured_backend("search_backend")
    if search_pin:
        return search_pin == NOUS_MANAGED_PROVIDER
    selected = read_selection("web")
    if selected is not None:
        return selected == NOUS_MANAGED_PROVIDER
    backend = _autodetect_backend()
    if backend == "firecrawl":
        return not (_has_env("FIRECRAWL_API_KEY") or _has_env("FIRECRAWL_API_URL")) and _is_tool_gateway_ready()
    from tools.managed_tool_gateway import peek_nous_access_token, resolve_free_search_gateway
    return backend is None and resolve_free_search_gateway(token_reader=peek_nous_access_token) is not None


def _get_search_backend() -> str:
    """Backend for web_search: ``web.search_backend`` (strict, no probe) > ``web.backend`` > autodetect.
    The managed Nous route (a ``nous`` pin or shared selection) serves search from Perplexity (extract
    stays on Firecrawl); managed Firecrawl is the per-call fallback, see ``_memoized_search``."""
    pin = _configured_backend("search_backend")
    if pin and pin != NOUS_MANAGED_PROVIDER:
        return pin
    return "perplexity" if _managed_web_search() else _get_backend()


def _get_extract_backend() -> str:
    """Backend for web_extract: ``web.extract_backend`` (strict, no probe) > ``web.backend`` > autodetect.
    A ``nous`` pin is managed Firecrawl; the client picks the gateway route for that capability."""
    pin = _configured_backend("extract_backend")
    return "firecrawl" if pin == NOUS_MANAGED_PROVIDER else pin or _get_backend()


def _ddgs_package_importable() -> bool:
    """ddgs is the only backend gated on package presence; single symbol so tests can patch it."""
    try:
        import ddgs  # ty: ignore[import-not-found]  # optional dependency probed at runtime
        return True
    except ImportError:
        return False


def _xai_available() -> bool:
    # Cheap probe only (env var OR auth.json OAuth): resolve_xai_http_credentials() may hit the network.
    try:
        from hermes_cli.auth_xai import has_xai_credentials  # health: allow PLC0415 -- inside the try: an auth failure reads as xAI unavailable
        return has_xai_credentials()
    except Exception:
        return False


# Built-in backends -> cheap availability probes; any other name is a plugin provider resolved via the
# registry's ``is_available()``. Lambdas so test patches of module-level helpers (_ddgs_package_importable,
# check_firecrawl_api_key) are honored at call time. ``xai`` is probed via has_xai_credentials(), not a
# registered provider, though the registry's _LEGACY_PREFERENCE omits it — drop it if xai ever registers.
_BUILTIN_AVAILABILITY = {
    "exa": lambda: _has_env("EXA_API_KEY"),
    "parallel": lambda: _has_env("PARALLEL_API_KEY"),
    "keenable": lambda: _has_env("KEENABLE_API_KEY"),
    "firecrawl": lambda: check_firecrawl_api_key(),
    "tavily": lambda: _has_env("TAVILY_API_KEY")
    or any(_configured_backend(k) == "tavily" for k in ("backend", "search_backend", "extract_backend")),
    "perplexity": lambda: _has_env("PERPLEXITY_API_KEY") or _managed_web_search(),
    "searxng": lambda: _has_env("SEARXNG_URL"),
    "brave-free": lambda: _has_env("BRAVE_SEARCH_API_KEY"),
    "ddgs": lambda: _ddgs_package_importable(),
    "xai": _xai_available,
}
_LEGACY_WEB_BACKENDS = frozenset(_BUILTIN_AVAILABILITY)


def _is_backend_available(backend: str) -> bool:
    """True when *backend* is usable — the single availability chokepoint. Non-legacy names delegate to the
    registered provider's ``is_available()`` (unregistered names fall through); built-ins use cheap probes.

    For plugin-registered backends (any name outside :data:`_LEGACY_WEB_BACKENDS`), availability is
    delegated to the provider's ``is_available()`` via the web_search_registry. This is the single
    chokepoint through which ``_get_backend``, ``_get_capability_backend``, and ``check_web_api_key`` all
    resolve availability — fixing custom-provider discovery for every caller at once (issues #28651, #31873,
    #32698). Built-in backends keep their cheap hardcoded probes below.
    """
    backend = (backend or "").lower().strip()
    provider = None if backend in _LEGACY_WEB_BACKENDS else _registered_web_provider(backend)
    if provider is not None:
        return _probe(provider, "is_available") or False
    probe = _BUILTIN_AVAILABILITY.get(backend)
    return probe() if probe else False


# ─── Firecrawl Client ──────────────────────────────────────────────────────── After PR #25182, the
# firecrawl client, lazy SDK proxy, dual-auth config resolution, response normalizers, and
# check_firecrawl_api_key() all live in plugins.web.firecrawl.provider.
def _web_requires_env() -> list[str]:
    """Tool-registry metadata env vars for the web backends. Gateway vars are always listed: gating them
    on ``managed_nous_tools_enabled()`` cost a synchronous portal HTTP refresh at every CLI startup.
    Contract: set var -> tool sees it; extras are harmless for the not-logged-in."""
    return [
        "EXA_API_KEY", "PARALLEL_API_KEY", "TAVILY_API_KEY", "PERPLEXITY_API_KEY", "KEENABLE_API_KEY", "FIRECRAWL_API_KEY",
        "FIRECRAWL_API_URL", "FIRECRAWL_GATEWAY_URL", "PERPLEXITY_GATEWAY_URL", "TOOL_GATEWAY_DOMAIN", "TOOL_GATEWAY_SCHEME",
        "TOOL_GATEWAY_USER_TOKEN",
    ]

_debug = DebugSession("web_tools", env_var="WEB_TOOLS_DEBUG")


# ─── Dispatch ─────────────────────────────────────────────────────────────────

# ─── Exa / Parallel inline helpers — moved into plugins ────────────────────── After PR #25182, the exa
# client + search/extract and parallel client + search/extract helpers all live in their respective plugins:
# - plugins/web/exa/provider.py - plugins/web/parallel/provider.py Both plugins register through
# agent.web_search_registry and the dispatchers in this file resolve them via get_active_*_provider().
def _ensure_web_plugins_loaded() -> None:
    """Idempotently run plugin discovery so the web registry is populated. Dispatch is reachable from contexts
    that never triggered discovery (subprocess agent runs, delegate children, scripts); without it a
    configured backend yields a misleading "No web ... provider" error.

    Every bundled web provider (brave-free, ddgs, searxng, exa, parallel, tavily, firecrawl, keenable)
    registers itself via ``plugins/web/<vendor>/__init__.py`` during plugin discovery. Tool dispatch can be
    reached from contexts that haven't already triggered discovery — subprocess agent runs, delegate
    children, standalone scripts, certain test paths — and without it the registry is empty and
    ``get_provider('firecrawl')`` returns ``None`` even when the user has ``web.extract_backend: firecrawl``
    configured and ``FIRECRAWL_API_KEY`` set. See #27580.
    """
    try:
        from hermes_cli.plugins import _ensure_plugins_discovered
        _ensure_plugins_discovered()
    except Exception as exc:
        # Warning, not debug: a broken plugin import is otherwise invisible.
        logger.warning("Web plugin discovery failed (non-fatal): %s", exc)


@overload
def _finish_debug(call_name: str, debug_call_data: dict, error_msg: None = None) -> None: ...


@overload
def _finish_debug(call_name: str, debug_call_data: dict, error_msg: str) -> str: ...


def _finish_debug(call_name: str, debug_call_data: dict, error_msg: Optional[str] = None) -> Optional[str]:
    """Log the call into the debug session; with *error_msg*, record it and return its ``tool_error`` envelope."""
    if error_msg is not None:
        logger.debug("%s", error_msg)
        debug_call_data["error"] = error_msg
    _debug.log_call(call_name, debug_call_data)
    _debug.save()
    return None if error_msg is None else tool_error(error_msg)


def _get_fallback_backend(capability: str) -> str:
    """Configured request-level secondary; capability-specific wins over shared."""
    cfg = _load_web_config()
    return (
        cfg.get(f"{capability}_fallback_backend")
        or cfg.get("fallback_backend")
        or ""
    ).lower().strip()


def _get_secondary_provider(primary_name: str, capability: str):
    """Resolve a distinct, available, non-keyless provider for *capability*."""
    name = _get_fallback_backend(capability)
    if not name or name == primary_name:
        return None
    try:
        from agent.web_search_registry import get_provider
        from plugins.web.keyless_mcp import provider_tier

        provider = get_provider(name)
        supports = getattr(provider, f"supports_{capability}", None)
        if provider is None or not callable(supports) or not supports():
            logger.warning("web.%s_fallback_backend '%s' is unavailable or unsupported", capability, name)
            return None
        if provider_tier(name) == "free":
            logger.warning("Configured web.%s fallback '%s' is keyless; skipping it", capability, name)
            return None
        if not provider.is_available():
            logger.warning("Configured web.%s fallback '%s' is unavailable; skipping it", capability, name)
            return None
        return provider
    except Exception as exc:  # fallback is best-effort
        logger.warning("web %s fallback '%s' could not load: %s", capability, name, exc)
        return None


def _try_fallback_search(
    primary_name: str, original_error: str, query: str, limit: int
) -> tuple[dict | None, str]:
    """Try the configured secondary search provider once, before keyless rescue."""
    provider = _get_secondary_provider(primary_name, "search")
    if provider is None:
        return None, ""
    logger.warning(
        "web_search backend '%s' failed (%s); trying configured fallback '%s'",
        primary_name, (original_error or "")[:200], provider.name,
    )
    try:
        result = provider.search(query, limit)
    except Exception as exc:  # keyless rescue may still run
        return None, str(exc)
    if not isinstance(result, dict):
        return None, "search returned an invalid response"
    if not result.get("success"):
        return None, str(result.get("error", "search failed"))
    data = result.setdefault("data", {})
    if not isinstance(data, dict):
        return None, "search returned invalid data"
    data.update(
        served_by=provider.name,
        fallback_from=primary_name,
        backend_error=(original_error or "unknown error")[:300],
    )
    return result, ""


def _policy_blocked_result(result: object) -> bool:
    """Policy/SSRF refusals are terminal and must never change providers."""
    if not isinstance(result, dict):
        return False
    return bool(result.get("blocked_by_policy")) or (
        "blocked by website policy" in str(result.get("error") or "").lower()
    ) or str(result.get("error") or "").lower().startswith((
        "blocked: url targets a private or internal network address",
        "website policy check failed for redirect target:",
    ))


def _map_extract_rows_by_url(urls: list, indices: list[int], rows: object) -> dict[int, dict]:
    """Associate rows with requested URLs, never list positions or redirect targets.

    Firecrawl/Keenable report the original request in metadata.sourceURL after a
    redirect. Prefer that identity when it names a request, even if the target is
    another requested URL; it must still have an eligible pending occurrence.
    """
    if not isinstance(rows, list):
        return {}
    requested = {url for url in urls if isinstance(url, str)}
    pending: dict[str, list[int]] = {}
    for index in indices:
        if index < len(urls) and isinstance(urls[index], str):
            pending.setdefault(urls[index], []).append(index)
    mapped = {}
    denied = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        metadata = row.get("metadata")
        source = metadata.get("sourceURL") if isinstance(metadata, dict) else None
        target = row.get("url")
        identity = source if isinstance(source, str) and source in requested else target
        if _policy_blocked_result(row):
            if not isinstance(identity, str) or identity not in pending:
                # Final-only denial: any request in this provider call could
                # be its source. Propagate only the decision, never the page.
                error = row.get("error") or "Blocked by website policy"
                refusals = {i: _result_entry(urls[i], error) for i in indices}
                if "blocked_by_policy" in row:
                    for refusal in refusals.values():
                        refusal["blocked_by_policy"] = row["blocked_by_policy"]
                return refusals
            denied[identity] = row
        elif isinstance(target, str):
            candidates = pending.get(identity)
            if candidates:
                mapped[candidates.pop(0)] = row
    # A later or excess duplicate cannot undo a refusal for the same URL.
    if denied:
        for i in indices:
            if urls[i] in denied:
                mapped[i] = denied[urls[i]]
    return mapped


def _ordered_extract_batch(urls: list, rows: object) -> list | None:
    if not isinstance(rows, list) or len(rows) != len(urls):
        return None
    mapped = _map_extract_rows_by_url(urls, list(range(len(urls))), rows)
    return [mapped[i] for i in range(len(urls))] if len(mapped) == len(urls) else None


def _normalize_extract_batch(urls: list, rows: object) -> list:
    """Return exact request order, filling missing provider rows with failures."""
    mapped = _map_extract_rows_by_url(urls, list(range(len(urls))), rows)
    return [mapped.get(i, _result_entry(url, _NO_RESULT_ERROR)) for i, url in enumerate(urls)]


def _extract_failure_message(rows: object) -> str:
    candidates = rows if isinstance(rows, list) else []
    return next(
        (str(row["error"]) for row in candidates if isinstance(row, dict) and row.get("error")),
        "extract failed",
    )


async def _try_fallback_extract(
    primary_name: str, urls: list, results: list, *, format: str | None = None
) -> tuple[list | None, str]:
    """Retry a genuine whole-batch failure through the configured secondary.

    Rows are associated only by exact URL, including duplicate occurrences. Policy
    refusals and origin HTTP answers are retained and excluded from later providers.
    """
    from plugins.web._common import is_origin_http_error

    provider = _get_secondary_provider(primary_name, "extract")
    if provider is None:
        return None, ""

    ordered = _normalize_extract_batch(urls, results)
    retry_indices = [
        i for i, row in enumerate(ordered)
        if row.get("error") and not _policy_blocked_result(row)
    ]
    if not retry_indices:
        return None, ""

    retry_urls = [urls[i] for i in retry_indices]
    original_error = _extract_failure_message(results)
    logger.warning(
        "web_extract backend '%s' failed (%s); trying configured fallback '%s'",
        primary_name, original_error[:200], provider.name,
    )
    try:
        retried = await _gate_extract_rows(await _call_extract(provider, retry_urls, format), retry_urls)
    except Exception as exc:  # keyless rescue may still run
        return None, str(exc)

    mapped = _map_extract_rows_by_url(urls, retry_indices, retried)
    for row in mapped.values():
        if not row.get("error"):
            metadata = row.setdefault("metadata", {})
            if isinstance(metadata, dict):
                metadata.update(
                    served_by=provider.name,
                    fallback_from=primary_name,
                    backend_error=(original_error or "unknown error")[:300],
                )

    merged = list(ordered)
    for index, row in mapped.items():
        if _policy_blocked_result(row) or is_origin_http_error(row.get("error")) or not row.get("error"):
            merged[index] = row
    if any(_policy_blocked_result(row) or is_origin_http_error(row.get("error")) or not row.get("error") for row in mapped.values()):
        return merged, ""

    fallback_error = next(
        (str(row["error"]) for row in mapped.values() if row.get("error")),
        "extract returned no valid results",
    )
    return None, fallback_error


def _fallback_extract_needs_rescue(urls: list, results: list) -> bool:
    """Continue only for backend failures, excluding terminal origin/policy rows."""
    from plugins.web._common import is_origin_http_error

    ordered = _ordered_extract_batch(urls, results)
    if ordered is None:
        return False
    rescueable = [row for row in ordered if not _policy_blocked_result(row) and not is_origin_http_error(row.get("error"))]
    return bool(rescueable) and all(row.get("error") for row in rescueable)


async def _rescue_extract(provider_name: str, urls: list, results: list) -> list:
    """Gate raw rescue rows before exact URL mapping can discard a denied redirect."""
    from plugins.web._common import is_origin_http_error
    from plugins.web.keyless_mcp import extract_with_failover

    ordered = _normalize_extract_batch(urls, results)
    rescue_indices = [
        i for i, row in enumerate(ordered)
        if row.get("error") and not _policy_blocked_result(row) and not is_origin_http_error(row.get("error"))
    ]
    if not rescue_indices:
        return ordered

    rescue_urls = [urls[i] for i in rescue_indices]
    original_error = _extract_failure_message(results)
    logger.warning(
        "web_extract backend '%s' failed %d URL(s) (%s); one-shot keyless rescue",
        provider_name, len(rescue_urls), original_error[:200],
    )
    raw = await asyncio.to_thread(extract_with_failover, provider_name, list(rescue_urls))
    rescued = await _gate_extract_rows(raw, rescue_urls)
    mapped = _map_extract_rows_by_url(urls, rescue_indices, rescued)
    replacements = {
        index: row for index, row in mapped.items()
        if _policy_blocked_result(row) or not row.get("error")
    }
    if not replacements:
        return ordered if ordered is not None else results
    for row in replacements.values():
        if not row.get("error"):
            metadata = row.setdefault("metadata", {})
            if isinstance(metadata, dict):
                metadata.update(rescued_from=provider_name, backend_error=original_error[:300])
    merged = list(ordered)
    for index, row in replacements.items():
        merged[index] = row
    return merged


def _merge_in_order(
    total: int, fixed: dict[int, dict], fetch_positions: list[int], fetch_urls: list[str], results: list
) -> list:
    """Restore caller order without trusting provider response order or URL uniqueness."""
    mapped = _map_extract_rows_by_url(fetch_urls, list(range(len(fetch_urls))), results)
    merged = dict(fixed)
    for offset, position in enumerate(fetch_positions):
        merged[position] = mapped.get(offset, _result_entry(fetch_urls[offset], _NO_RESULT_ERROR))
    return [merged[i] for i in range(total)]


async def _call_rescue_extract(provider_name: str, urls: list, results: list) -> list:
    """Keep the synchronous one-shot rescue off-loop and inside the same positive cap."""
    from plugins.web._common import is_origin_http_error
    from tools.web_tools_extract import _extract_timeout_seconds

    timeout = _extract_timeout_seconds()
    work = _rescue_extract(provider_name, urls, results)
    try:
        return await asyncio.wait_for(work, timeout=timeout) if timeout > 0 else await work
    except TimeoutError:
        message = f"Extract timed out after {timeout:g}s via {provider_name} keyless rescue"
        # Keep successes/policy refusals and request identity; only rescue-eligible failures change.
        return [
            {**row, "error": message} if row.get("error") and not _policy_blocked_result(row) and not is_origin_http_error(row.get("error")) else row
            for row in _normalize_extract_batch(urls, results)
        ]


async def _gate_extract_rows(rows: object, urls: list[str]) -> list:
    """Retain upstream redirect checks before fallback, caching, or response delivery.

    Refusal replacement must retain a provider's exact request identity; never
    infer an identity from batch position or from an unrelated redirect URL.
    """
    from tools.web_tools_extract import _gate_final_urls

    if not isinstance(rows, list):
        return []
    valid = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        target = row.get("url")
        if _policy_blocked_result(row):
            # Even a malformed refusal is terminal; never forward its payload.
            refusal = {**row, "url": target if isinstance(target, str) else "",
                       "error": row.get("error") or "Blocked by website policy"}
            for key in ("content", "raw_content"):
                if key in refusal:
                    refusal[key] = ""
            valid.append(refusal)
        elif isinstance(target, str) and target:
            valid.append(row)
    gated = await _gate_final_urls(valid, set(urls))
    for original, replacement in zip(valid, gated, strict=True):
        if replacement is not original and isinstance(original.get("metadata"), dict):
            replacement["metadata"] = dict(original["metadata"])
    return gated


async def _dispatch_extract(provider, fetch_urls: list[str], format: str | None) -> list:
    """Primary -> configured secondary -> keyless rescue; cache primary successes only."""
    from tools.web_result_cache import extract_cache_put, extract_cache_record_final_url

    primary_exception = None
    try:
        results = await _gate_extract_rows(await _call_extract(provider, fetch_urls, format), fetch_urls)
    except TimeoutError as exc:
        # Stable timeout semantics are per-URL failures, still eligible for the
        # configured secondary and keyless rescue, never a blank tool error.
        results = [_result_entry(url, str(exc)) for url in fetch_urls]
    except Exception as exc:  # fallback/rescue candidate
        primary_exception = exc
        results = [_result_entry(url, str(exc)) for url in fetch_urls]

    rows = results if isinstance(results, list) else []
    if any(_policy_blocked_result(row) for row in rows):
        rows = _normalize_extract_batch(fetch_urls, rows)
        if all(_policy_blocked_result(row) for row in rows):
            return rows
    from plugins.web._common import is_origin_http_error
    whole_failure = (not rows or all(not isinstance(row, dict) or row.get("error") for row in rows)) and not any(
        is_origin_http_error(row.get("error")) for row in rows if isinstance(row, dict)
    )
    if whole_failure:
        failures = rows or [_result_entry(url, "Extract backend returned no results") for url in fetch_urls]
        fallback, _fallback_error = await _try_fallback_extract(
            provider.name, fetch_urls, failures, format=format
        )
        if fallback is not None:
            if _extract_rescue_eligible(provider) and _fallback_extract_needs_rescue(fetch_urls, fallback):
                return await _call_rescue_extract(provider.name, fetch_urls, fallback)
            return fallback
        if _extract_rescue_eligible(provider):
            return await _call_rescue_extract(provider.name, fetch_urls, failures)
        if primary_exception is not None:
            raise primary_exception
        return failures

    # Cache only request-associated primary successes; fallback/rescue are one-shot.
    mapped = _map_extract_rows_by_url(fetch_urls, list(range(len(fetch_urls))), rows)
    for index, row in mapped.items():
        content = row.get("raw_content", "") or row.get("content", "")
        if content and not row.get("error") and not _policy_blocked_result(row):
            stored = extract_cache_put(
                fetch_urls[index], content, row.get("title", ""),
                format=format, provider=provider.name,
            )
            if stored and row.get("url") and row["url"] != fetch_urls[index]:
                extract_cache_record_final_url(
                    fetch_urls[index], row["url"], content, format=format, provider=provider.name,
                )
    return rows


def _extract_rescue_eligible(provider) -> bool:
    """Use the decomposed extract module's hook so existing integrations can patch it."""
    try:
        from tools import web_tools_extract
        hook = getattr(web_tools_extract, "_rescue_eligible", _rescue_eligible)
    except Exception:
        hook = _rescue_eligible
    return bool(hook(provider))


async def _extract_safe_urls(provider, safe_urls: list[str], format: str | None) -> list:
    """Apply policy, then primary-keyed cache, then fallback-aware dispatch."""
    from tools.web_result_cache import extract_cache_get
    from tools.website_policy import check_website_access

    fixed, fetch_urls, fetch_positions = {}, [], []
    for position, url in enumerate(safe_urls):
        try:
            policy = check_website_access(url)
        except Exception:  # existing policy behavior fails open
            policy = None
        if policy is not None:
            message = policy.get("message", "Blocked by website policy") if isinstance(policy, dict) else "Blocked by website policy"
            fixed[position] = {**_result_entry(url, message), "blocked_by_policy": True}
            continue
        hit = extract_cache_get(url, format=format, provider=provider.name)
        if hit is not None:
            from tools.web_tools_extract import _cached_final_url_allowed
            if not await _cached_final_url_allowed(hit, url):
                hit = None
        if hit is not None:
            fixed[position] = hit
        else:
            fetch_urls.append(url)
            fetch_positions.append(position)
    if not fetch_urls:
        return [fixed[i] for i in range(len(safe_urls))]
    logger.info("Web extract via %s: %d URL(s)", provider.name, len(fetch_urls))
    fetched = await _dispatch_extract(provider, fetch_urls, format)
    if not fixed:
        return _merge_in_order(len(safe_urls), {}, fetch_positions, fetch_urls, fetched)
    return _merge_in_order(len(safe_urls), fixed, fetch_positions, fetch_urls, fetched)


def web_search_tool(query: str, limit: int = 5) -> str:
    """Search the web via the configured backend.

    Returns a JSON string ``{"success": bool, "data": {"web": [{"title", "url", "description", "position"},
    ...]}}`` (metadata only — use web_extract_tool for page content) or ``{"success": false, "error": ...}``.
    """
    try:
        limit = min(max(int(limit), 1), 100)
    except (TypeError, ValueError):
        limit = 5
    debug_call_data = {
        "parameters": {"query": query, "limit": limit}, "error": None, "results_count": 0,
        "original_response_size": 0, "final_response_size": 0,
    }

    if not isinstance(query, str) or not query.strip():
        # Every backend rejects an empty query; refusing here keeps the model's malformed call from
        # walking the whole provider fallback chain and gives it an error it can act on.
        return tool_error("web_search needs a non-empty 'query' string.", success=False)
    try:
        from tools.context import is_interrupted
        if is_interrupted():
            return tool_error("Interrupted", success=False)
        # Sync only — every provider's search() is sync.
        _ensure_web_plugins_loaded()
        from agent.web_search_registry import get_active_search_provider, get_provider as _wsp_get_provider  # ty: ignore[missing-module-member]  # dynamically exported by ProviderRegistry.export(globals())
        backend = _get_search_backend()
        provider = _wsp_get_provider(backend) if backend else None
        if provider is None or not provider.supports_search():
            if provider is None and backend and selection_exists("web"):
                error_text = debug_call_data["error"] = _strict_selection_error("search", backend)
                _finish_debug("web_search_tool", debug_call_data)
                return json.dumps({"success": False, "error": error_text}, indent=2, ensure_ascii=False)
            # Never-configured install: legacy availability-walked autodetect.
            provider = get_active_search_provider()

        if provider is None:
            fallback = "No web search provider configured. Run `hermes tools` to set one up."
            response_data = {"success": False, "error": _no_provider_error("search", fallback)}
        else:
            logger.info("Web search via %s: '%s' (limit: %d)", provider.name, query, limit)
            response_data = _memoized_search(provider, query, limit)

        data_block = response_data.get("data")
        debug_call_data["results_count"] = len(data_block.get("web", [])) if isinstance(data_block, dict) else 0
        result_json = json.dumps(response_data, indent=2, ensure_ascii=False)
        debug_call_data["final_response_size"] = len(result_json)
        _finish_debug("web_search_tool", debug_call_data)
        return result_json
    except Exception as e:
        return _finish_debug("web_search_tool", debug_call_data, f"Error searching web: {e!s}")


def _memoized_search(provider, query: str, limit: int) -> dict:
    """TTL memo + single-flight around the paid vendor call (tools/web_result_cache.py); sits after every
    safety/config check. The provider is asked for the BUCKETED count so near-identical limits share an entry;
    the caller's count is sliced out. Only successful, non-rescued responses are cached — caching a rescue
    would make the one-shot ring fallback sticky for a whole TTL."""
    from tools.web_result_cache import bucket_limit, search_memo, slice_search_response

    def _paid_search() -> tuple[dict, bool]:
        fetch_limit = bucket_limit(limit)
        primary_exception = None
        try:
            resp = provider.search(query, fetch_limit)
        except Exception as exc:  # fallback/rescue candidate
            primary_exception = exc
            resp = {"success": False, "error": str(exc)}
        if isinstance(resp, dict) and resp.get("success"):
            return resp, False
        if not isinstance(resp, dict):
            resp = {"success": False, "error": "search returned an invalid response"}
        original_error = str(resp.get("error", ""))
        fallback, fallback_error = _try_fallback_search(
            provider.name, original_error, query, fetch_limit
        )
        if fallback is not None:
            return fallback, True
        if fallback_error:
            original_error += (
                f"; configured fallback '{_get_fallback_backend('search')}' also failed "
                f"({fallback_error[:200]})"
            )
        # Explicit secondary policy wins, then retain upstream's entitlement-
        # guarded managed fallback before optional keyless rescue. All are one-shot.
        served = _served_after_failure(original_error, fetch_limit)
        if served is not None:
            return served, True
        if primary_exception is not None:
            raise primary_exception

        return resp, False

    def _served_after_failure(error: str, fetch_limit: int) -> Optional[dict]:
        """Managed Firecrawl for a failed managed Perplexity call, else the one-shot keyless rescue when
        eligible; None means the vendor's own failure stands."""
        fallback = _managed_search_fallback(provider, error, query, fetch_limit)
        if fallback is not None:
            return fallback
        return _rescue_search(provider.name, error, query, fetch_limit) if _rescue_eligible(provider) else None

    response_data = search_memo.lookup(provider.name, query, limit)
    if response_data is None:
        with search_memo.flight_lock(provider.name, query, limit):
            # Re-check inside the lock: a concurrent identical call may have stored.
            response_data = search_memo.lookup(provider.name, query, limit)
            if response_data is None:
                response_data, was_rescued = _paid_search()
                if not was_rescued:
                    search_memo.store(provider.name, query, limit, response_data)
    return slice_search_response(response_data, limit)


async def web_extract_tool(urls: list[Any], format: str | None = None, char_limit: Optional[int] = None) -> str:
    """Extract clean page content (no LLM) from URLs via the configured backend.

    Pages over ``char_limit`` (default web.extract_char_limit or 15000) are head+tail truncated with a footer
    pointing at the stored full text; inline base64 images become ``[IMAGE: alt]``. URLs carrying secrets are
    refused before any fetch; private-network URLs are blocked per entry. Returns JSON ``{"results": [...]}``.
    """
    normalized_urls, normalized_indices, invalid_urls, blocked = _validate_extract_urls(urls)
    if blocked is not None:
        return blocked
    debug_call_data = {
        "parameters": {"urls": normalized_urls, "format": format, "char_limit": char_limit}, "error": None,
        "pages_extracted": 0, "pages_truncated": 0, "original_response_size": 0, "final_response_size": 0,
        "truncation_metrics": [], "processing_applied": [],
    }

    try:
        logger.info("Extracting content from %d URL(s)", len(normalized_urls))
        # SSRF protection — filter private/internal URLs before any backend.
        safe_urls, safe_indices, ssrf_blocked = [], [], {}
        for index, url in zip(normalized_indices, normalized_urls):
            if await async_is_safe_url(url):
                safe_urls.append(url)
                safe_indices.append(index)
            else:
                ssrf_blocked[index] = _result_entry(
                    url, "Blocked: URL targets a private or internal network address"
                )

        results = []
        if safe_urls:
            backend = _get_extract_backend()
            _ensure_web_plugins_loaded()
            provider, error_json = _resolve_extract_provider(backend)
            if error_json is not None:
                return error_json
            results = await _extract_safe_urls(provider, safe_urls, format)
        # Reconstruct input order across invalid, blocked, and provider entries (providers preserve
        # the order of the safe URL list they receive).
        if invalid_urls or ssrf_blocked:
            fixed = {**ssrf_blocked, **invalid_urls}
            results = _merge_in_order(len(urls), fixed, safe_indices, safe_urls, results)

        logger.info("Extracted content from %d pages", len(results))
        debug_call_data["pages_extracted"] = len(results)
        debug_call_data["original_response_size"] = len(json.dumps({"results": results}))
        debug_call_data["processing_applied"].append("truncate_and_store")
        _truncate_results(results, _effective_char_limit(char_limit), debug_call_data)
        trimmed = _trim_results(results)
        result_json = (
            json.dumps({"results": trimmed}, indent=2, ensure_ascii=False) if trimmed
            else tool_error("Content was inaccessible or not found")
        )
        # Belt-and-suspenders sweep of the serialized JSON: a provider may tuck a base64 blob in metadata.
        cleaned_result = convert_base64_images_to_links(result_json)
        debug_call_data["final_response_size"] = len(cleaned_result)
        debug_call_data["processing_applied"].append("base64_image_conversion")
        _finish_debug("web_extract_tool", debug_call_data)
        return cleaned_result
    except Exception as e:
        return _finish_debug("web_extract_tool", debug_call_data, f"Error extracting content: {e!s}")


def _provider_is_ready(provider) -> bool:
    """True when *provider* is keyed-available OR keyless-capable, without raising.

    ``get_active_*_provider()`` returns an explicitly configured backend even when ``is_available()`` is
    False (so dispatch can emit a precise error), so readiness gates (tool check_fn, ``hermes doctor``)
    must probe for real. Keyless mode (Exa/Parallel free tier) is a working state, not a misconfig.

    See #78412.
    """
    if provider is None:
        return False
    ready = _probe(provider, "is_available", " during readiness check")
    if ready is None:  # broken provider == not ready; don't try the keyless probe
        return False
    return bool(ready or _probe(provider, "is_keyless_available", " during readiness check"))


# Credential probes that back other tools but serve no registered web backend: ``xai`` is
# probed via has_xai_credentials() for TTS/media only, so it must not light this gate. A
# stored ``web.backend: xai`` still counts since _get_backend returns a configured
# selection as-is and dispatch surfaces the honest "unknown provider" error.
_WEB_CHECK_SKIP = frozenset({"xai"})


def check_web_api_key() -> bool:
    """``check_fn`` gate for web_search / web_extract: is any web backend available?

    A plugin-registered provider reporting ``is_available()`` must light the tools up even with no
    built-in credentials; resolution funnels through :func:`_is_backend_available`.

    See #28651, #31873.
    """
    # Boolean OR over configured + built-ins — probe order is irrelevant here.
    candidates = ([c for c in (_configured_backend(),) if c]
                  + [b for b in _LEGACY_WEB_BACKENDS if b not in _WEB_CHECK_SKIP])
    if any(_is_backend_available(backend) for backend in candidates):
        return True
    # Plugin path. Discovery must run first: check_fn fires at tool-registration time, before any dispatch.
    try:
        _ensure_web_plugins_loaded()
        from agent.web_search_registry import get_active_search_provider, get_active_extract_provider
        for provider in (get_active_search_provider(), get_active_extract_provider()):
            if provider is not None and getattr(provider, "name", None) in _WEB_CHECK_SKIP:
                # The registry's single-eligible / legacy walk picked a built-in that _get_backend
                # never autodetects (the explicit-config case was handled above): the dispatcher
                # would route to the keyless tier instead, so gate on exactly that.
                if _keyless_backend() is not None:
                    return True
                continue
            if _provider_is_ready(provider):
                return True
        return False
    except Exception as exc:
        logger.debug("web provider registry availability check failed: %s", exc)
        return False


# ─── Registry ─────────────────────────────────────────────────────────────────
from tools.registry import registry, tool_error

WEB_SEARCH_SCHEMA = {
    "name": "web_search",
    "description": "Search the web: returns titles, URLs and snippets. Read pages with web_extract. The query is passed through to the configured backend, so operators such as site:domain, filetype:pdf, intitle:word, -term, and \"exact phrase\" may work when the backend supports them.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query to look up on the web. You may include backend-supported operators such as site:example.com, filetype:pdf, intitle:word, -term, or \"exact phrase\"."
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of results to return.",
                "minimum": 1,
                "maximum": 100,
                "default": 5
            }
        },
        "required": ["query"]
    }
}

WEB_EXTRACT_SCHEMA = {
    "name": "web_extract",
    "description": "Extract content from web page URLs. Returns clean page content in markdown/text (no LLM summarization — fast). Also works with PDF URLs (arxiv papers, documents) — pass the PDF link directly. Pages within the char budget (default 15000) return whole; larger pages return a head+tail window with a footer telling you the full text's saved file path and the read_file call to page through the omitted middle. Inline images appear as [IMAGE: alt] placeholders; real image URLs are kept as links. If a URL fails, times out, or needs JS, login or clicks, use a browser tool instead.",
    "parameters": {
        "type": "object",
        "properties": {
            "urls": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of URLs to extract content from",
                "maxItems": 5
            },
            "char_limit": {
                "type": "integer",
                "description": "Optional per-page character budget sent back (default 15000). Pages larger than this are head+tail truncated with the full text stored to disk. Raise it when you need more of a long page inline.",
                "minimum": 2000
            }
        },
        "required": ["urls"]
    }
}

registry.register(
    name="web_search", toolset="web", schema=WEB_SEARCH_SCHEMA,
    handler=lambda args, **kw: web_search_tool(args.get("query", ""), limit=args.get("limit", 5)),
    check_fn=check_web_api_key, requires_env=_web_requires_env(), emoji="🔍",
    max_result_size_chars=100_000,
)
registry.register(
    name="web_extract", toolset="web", schema=WEB_EXTRACT_SCHEMA,
    handler=lambda args, **kw: web_extract_tool(
        args.get("urls", [])[:5] if isinstance(args.get("urls"), list) else [], "markdown",
        char_limit=args.get("char_limit"),
    ),
    check_fn=check_web_api_key, requires_env=_web_requires_env(), is_async=True, emoji="📄",
    max_result_size_chars=100_000,
)
